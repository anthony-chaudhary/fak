package model

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"time"
)

// StepRound executes one speculative draft-verify-rollback cycle or serial step.
// Given committed token sequence and current boundary logits:
//  1. Verifies logit finiteness and temperature-zero tripwire.
//  2. If in fallback mode or drafter absent: performs serial autoregressive Step.
//  3. Otherwise:
//     a. Generates K draft tokens from resident MTP head (K=2..4).
//     b. Validates vocabulary bounds of draft tokens.
//     c. Records draft in Context-MMU with speculative page tracking.
//     d. Evaluates draft tokens via wide-M verification dispatch in 1 pass.
//     e. Evaluates greedy acceptance against target argmax up to first divergence.
//     f. Atomically commits accepted token pages and immediately frees rejected pages in Context-MMU.
//     g. Rolls back unaccepted KV cache positions in target session.
//     h. Advances target session with the bonus token.
//     i. Records rolling acceptance rate (falling back to serial if < 50%).
func (c *MetalMTPCoordinator) StepRound(ctx context.Context, committed []int, boundaryLogits []float32) (accepted []int, bonus int, nextLogits []float32, err error) {
	return c.stepRoundImpl(ctx, committed, boundaryLogits, -1, -1)
}

// mtpEOSStop is the bonus sentinel returned by a bounded round when EOS was hit:
// the round committed only the admitted prefix and generation must stop.
const mtpEOSStop = -2

// admitRoundPrefix trims a verified round to the tokens a caller may actually
// commit. budget is the remaining output budget (maxNew minus already-emitted);
// budget < 0 means unbounded. Accepted tokens and the bonus are admitted only
// while they stay within budget, and eos is never admitted (eos < 0 disables
// the EOS exclusion). When a token equal to eos is reached the returned bonus is
// mtpEOSStop so the caller terminates instead of re-proposing the same boundary.
func admitRoundPrefix(accepted []int, bonus, budget, eos int) ([]int, int) {
	if budget < 0 {
		return accepted, bonus
	}
	n := 0
	for n < len(accepted) && n < budget {
		if eos >= 0 && accepted[n] == eos {
			return accepted[:n], mtpEOSStop
		}
		n++
	}
	accepted = accepted[:n]
	if n >= budget {
		return accepted, -1
	}
	if bonus >= 0 {
		if eos >= 0 && bonus == eos {
			return accepted, mtpEOSStop
		}
		return accepted, bonus
	}
	return accepted, bonus
}

// stepRoundImpl executes one StepRound with an optional admission budget. When
// budget >= 0 the round commits at most `budget` accepted tokens and never
// commits a token equal to eos, so a caller applying maxNew/EOS truncation can
// keep target and Context-MMU state in lockstep with the output it returns
// (issue #12344). budget < 0 preserves the unbounded public StepRound contract.
func (c *MetalMTPCoordinator) stepRoundImpl(ctx context.Context, committed []int, boundaryLogits []float32, budget, eos int) (accepted []int, bonus int, nextLogits []float32, err error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.lastTargetVerification = MetalMTPTargetVerificationReceipt{}
	c.hasTargetVerification = false

	if c.closed {
		return nil, -1, nil, ErrMetalMTPClosed
	}
	if c.target == nil {
		return nil, -1, nil, ErrMetalMTPNilTarget
	}
	if err := ctx.Err(); err != nil {
		return nil, -1, nil, err
	}

	// 1. Temperature-zero logit validity tripwire
	if c.cfg.EnforceGreedyTripwire {
		for _, l := range boundaryLogits {
			if math.IsNaN(float64(l)) || math.IsInf(float64(l), 0) {
				c.tripwireTripped = true
				c.tripwireReason = "non-finite logits in boundary"
				return nil, -1, nil, ErrMetalMTPNonFiniteLogits
			}
		}
	}

	target0 := argmaxF32(boundaryLogits)

	activeDepth := c.cfg.DraftDepth
	if c.governor != nil {
		activeDepth = c.governor.CurrentDepth()
	}
	if c.draftDepthCtrl != nil {
		if limit := c.draftDepthCtrl.Limit(); limit > 0 && limit < activeDepth {
			activeDepth = limit
		}
	}
	if c.sdSchedule != nil {
		activeDepth = c.sdSchedule.EffectiveK(1, activeDepth, activeDepth)
	}
	if os.Getenv("FAK_MODEL_SPECULATION_BACKOFF") == "1" && !c.specBackoff.Speculate() {
		activeDepth = 0
	}
	if c.draftModules != nil && activeDepth > 0 {
		if _, ok := c.draftModules.Lookup("mtp", activeDepth); !ok {
			_ = c.draftModules.Compile("mtp", activeDepth, "resident")
		}
	}

	// Ensure resident drafter is initialized
	c.ensureDrafterLocked()

	// 2. Fallback or target-only mode: smoothly execute single serial step
	if (c.governor != nil && activeDepth == 0) || c.inFallback || c.drafter == nil || activeDepth < 1 {
		start := time.Now()
		nextLogits = c.target.Step(target0)
		elapsed := time.Since(start)
		c.totalGenerated++
		if c.governor != nil {
			obs := Qwen38AdaptiveStepObservation{
				ProposedTokens: 0,
				AcceptedTokens: 0,
				StepLatency:    elapsed,
				TargetLatency:  c.targetLatency,
			}
			if c.stepCostFn != nil {
				obs = c.stepCostFn(0, 0, obs)
			}
			_, _, _ = c.governor.ObserveStep(obs)
		}
		return []int{target0}, -1, nextLogits, nil
	}

	// 3. Propose K draft tokens from resident MTP head (zero host memory copies)
	start := time.Now()
	prop, pErr := c.drafter.Propose(ctx, committed, activeDepth)
	// Cancellation is an atomic no-op at the speculative boundary: return the
	// same error with no target Step and no counter/state mutation. Check
	// ctx.Err() first so a drafter that ignores ctx and returns a non-cancel
	// error while the context is canceled is still treated as a cancellation.
	if cerr := ctx.Err(); cerr != nil {
		return nil, -1, nil, cerr
	}
	if pErr != nil && (errors.Is(pErr, context.Canceled) || errors.Is(pErr, context.DeadlineExceeded)) {
		return nil, -1, nil, pErr
	}
	if pErr != nil || (len(prop.Tokens) < 1 && (prop.Tree == nil || len(prop.Tree.Nodes) < 1)) {
		nextLogits = c.target.Step(target0)
		elapsed := time.Since(start)
		c.totalGenerated++
		if c.governor != nil {
			obs := Qwen38AdaptiveStepObservation{
				ProposedTokens: 0,
				AcceptedTokens: 0,
				StepLatency:    elapsed,
				TargetLatency:  c.targetLatency,
			}
			if c.stepCostFn != nil {
				obs = c.stepCostFn(0, 0, obs)
			}
			_, _, _ = c.governor.ObserveStep(obs)
		}
		return []int{target0}, -1, nextLogits, nil
	}

	// Candidate tree verification path: evaluate M=16..24 tree in one forward pass
	if prop.Tree != nil && len(prop.Tree.Nodes) > 0 {
		return c.stepRoundTreeLocked(start, target0, boundaryLogits, prop.Tree, budget, eos)
	}

	drafts := prop.Tokens
	if len(drafts) > activeDepth {
		drafts = drafts[:activeDepth]
	}

	draftTokens32 := make([]int32, len(drafts))
	for i, t := range drafts {
		draftTokens32[i] = int32(t)
	}

	// Vocabulary sanity check: reject out-of-vocab candidates
	vocabSize := c.target.M.Cfg.VocabSize
	for _, tok := range drafts {
		if tok < 0 || (vocabSize > 0 && tok >= vocabSize) {
			c.recordObservedAcceptanceLocked(len(drafts), 0, 0, false)
			c.draftState.RecordDraft(draftTokens32)
			_, _, _ = c.draftState.CommitDraft(0)
			if c.checkpointMgr != nil && c.sessionID != "" {
				_ = c.checkpointMgr.RecordMTPDraft(c.sessionID, draftTokens32)
				_, _, _ = c.checkpointMgr.CommitMTPDraft(c.sessionID, 0)
			}
			nextLogits = c.target.Step(target0)
			elapsed := time.Since(start)
			c.totalGenerated++
			if c.governor != nil {
				obs := Qwen38AdaptiveStepObservation{
					ProposedTokens: len(drafts),
					AcceptedTokens: 0,
					StepLatency:    elapsed,
					TargetLatency:  c.targetLatency,
				}
				if c.stepCostFn != nil {
					obs = c.stepCostFn(len(drafts), 0, obs)
				}
				_, _, _ = c.governor.ObserveStep(obs)
			}
			return nil, target0, nextLogits, nil
		}
	}

	// The production Qwen3.8 Metal target panel is an exact P=4 operation. Give
	// its transaction seam first refusal before the quantized target can reach
	// the ordinary K-step verifier fallback. The transaction owns the live GDN
	// checkpoint and PrefixSnapshot needed to adopt a full panel or restore and
	// replay a partial accepted prefix.
	if activeDepth == 4 && len(drafts) == 4 && (c.target.M.Cfg.IsQwen35Hybrid() || c.target.M.Cfg.isQwen35TextFamily()) {
		return c.stepRoundQwen35P4Locked(start, target0, boundaryLogits, drafts, draftTokens32, budget, eos)
	}

	// 4. Capture pre-round verified snapshot for exact rollback
	snap, snapErr := c.target.PrefixSnapshot()
	if snapErr != nil {
		nextLogits = c.target.Step(target0)
		elapsed := time.Since(start)
		c.totalGenerated++
		if c.governor != nil {
			obs := Qwen38AdaptiveStepObservation{
				ProposedTokens: 0,
				AcceptedTokens: 0,
				StepLatency:    elapsed,
				TargetLatency:  c.targetLatency,
			}
			if c.stepCostFn != nil {
				obs = c.stepCostFn(0, 0, obs)
			}
			_, _, _ = c.governor.ObserveStep(obs)
		}
		return []int{target0}, -1, nextLogits, nil
	}
	defer snap.Close()

	// Record draft in Context-MMU with speculative page tracking
	c.draftState.RecordDraft(draftTokens32)
	if c.checkpointMgr != nil && c.sessionID != "" {
		_ = c.checkpointMgr.RecordMTPDraft(c.sessionID, draftTokens32)
	}

	// 5. Wide-M Metal verification dispatch (evaluates K candidate tokens in 1 weight-streaming pass)
	baseLen := c.target.Cache.Len()
	_ = baseLen
	var rows [][]float32
	isBatched := false
	if verifyForwardBatchedOK(c.target) {
		rawRows := c.target.VerifyForward(drafts, nil, nil)
		if len(rawRows) == len(drafts) {
			rows = make([][]float32, len(rawRows))
			for i, r := range rawRows {
				rows[i] = append([]float32(nil), r...)
			}
			isBatched = true
		}
	}
	if !isBatched {
		rows = make([][]float32, len(drafts))
		for i, tok := range drafts {
			stepLogits := c.target.Step(tok)
			rows[i] = append([]float32(nil), stepLogits...)
		}
	}

	if len(rows) != len(drafts) {
		// Verification returned mismatched rows: fail closed and rollback
		_, _ = c.draftState.RollbackDraft()
		if c.checkpointMgr != nil && c.sessionID != "" {
			_, _ = c.checkpointMgr.RollbackMTPDraft(c.sessionID)
		}
		_ = snap.Restore(c.target)
		nextLogits = c.target.Step(target0)
		elapsed := time.Since(start)
		c.totalGenerated++
		if c.governor != nil {
			obs := Qwen38AdaptiveStepObservation{
				ProposedTokens: len(drafts),
				AcceptedTokens: 0,
				StepLatency:    elapsed,
				TargetLatency:  c.targetLatency,
			}
			if c.stepCostFn != nil {
				obs = c.stepCostFn(len(drafts), 0, obs)
			}
			_, _, _ = c.governor.ObserveStep(obs)
		}
		return []int{target0}, -1, nextLogits, nil
	}

	// 6. Greedy temperature-zero verification tripwire
	if c.cfg.EnforceGreedyTripwire {
		for _, row := range rows {
			for _, l := range row {
				if math.IsNaN(float64(l)) || math.IsInf(float64(l), 0) {
					c.tripwireTripped = true
					c.tripwireReason = "non-finite logits in verification rows"
					_, _ = c.draftState.RollbackDraft()
					if c.checkpointMgr != nil && c.sessionID != "" {
						_, _ = c.checkpointMgr.RollbackMTPDraft(c.sessionID)
					}
					_ = snap.Restore(c.target)
					return nil, -1, nil, ErrMetalMTPNonFiniteLogits
				}
			}
		}
	}

	// Construct target argmax sequence: targetArgmax[i+1] is argmax of rows[i]
	targetArgmax := make([]int, len(drafts)+1)
	targetArgmax[0] = target0
	for i, r := range rows {
		targetArgmax[i+1] = argmaxF32(r)
	}

	forceGreedy := os.Getenv("FAK_MODEL_NGRAM_FORCE_GREEDY") == "1"
	ngramAccepted := AdaptiveNgramVerifyAccepted(forceGreedy, drafts, targetArgmax, targetArgmax)
	if c.replayRing != nil {
		replayKey := fmt.Sprintf("%v|%v", drafts, targetArgmax[:len(drafts)])
		ngramAccepted, _ = c.replayRing.Verify(replayKey, func() int {
			return ngramAccepted
		})
	}
	_ = ngramAccepted

	// 7. Verify acceptance against target argmax
	accTokens, bonusTok, tripErr := TripwireVerify(drafts, targetArgmax, boundaryLogits, rows)
	if tripErr != nil {
		c.tripwireTripped = true
		c.tripwireReason = tripErr.Error()
		_, _ = c.draftState.RollbackDraft()
		if c.checkpointMgr != nil && c.sessionID != "" {
			_, _ = c.checkpointMgr.RollbackMTPDraft(c.sessionID)
		}
		_ = snap.Restore(c.target)
		c.lastTargetVerification = MetalMTPTargetVerificationReceipt{
			TargetVerificationReceipt: TargetVerificationReceipt{
				Schema:                       targetVerificationReceiptSchema,
				Engine:                       targetVerificationEngine,
				Path:                         targetVerificationDecodePath,
				OneOperation:                 false,
				TargetVerificationOperations: 0,
				TargetDecodeSteps:            len(drafts),
				DraftTokens:                  len(drafts),
				AcceptedTokens:               0,
				RejectedTokens:               len(drafts),
				DowngradeReason:              c.tripwireReason,
			},
		}
		c.hasTargetVerification = true
		return nil, -1, nil, tripErr
	}

	// Bound the committed round to the caller's admission budget so target and
	// Context-MMU state never include a token discarded by maxNew/EOS (#12344).
	verifiedAccepted := len(accTokens)
	accTokens, bonusTok = admitRoundPrefix(accTokens, bonusTok, budget, eos)
	numAccepted := len(accTokens)

	// 8. Atomic Context-MMU page commit & rollback:
	// Commits accepted token pages and immediately frees rejected pages without memory leaks
	_, _, _ = c.draftState.CommitDraft(numAccepted)
	if c.checkpointMgr != nil && c.sessionID != "" {
		_, _, _ = c.checkpointMgr.CommitMTPDraft(c.sessionID, numAccepted)
	}

	// Roll back unaccepted KV cache positions and recurrent state in the target session
	if numAccepted < len(drafts) {
		clone, cErr := snap.Clone()
		if cErr == nil {
			_ = clone.Restore(c.target)
		} else {
			_ = snap.Restore(c.target)
		}
		for _, tok := range accTokens {
			c.target.Step(tok)
		}
	}

	// 9. Advance target session with the bonus token. When the bonus was not
	// admitted there is no bonus position to commit; the target already holds
	// exactly prompt+accepted, so leave it there.
	if bonusTok < 0 {
		elapsed := time.Since(start)
		c.totalGenerated += numAccepted
		c.recordObservedAcceptanceLocked(len(drafts), numAccepted, verifiedAccepted, verifiedAccepted < len(drafts))
		if c.governor != nil {
			obs := Qwen38AdaptiveStepObservation{
				ProposedTokens: len(drafts),
				AcceptedTokens: numAccepted,
				StepLatency:    elapsed,
				TargetLatency:  c.targetLatency,
			}
			if c.stepCostFn != nil {
				obs = c.stepCostFn(len(drafts), numAccepted, obs)
			}
			_, _, _ = c.governor.ObserveStep(obs)
		}
		// Boundary logits for the next round: after the last accepted token, or
		// the pre-round boundary when nothing was accepted.
		nextLogits = boundaryLogits
		if numAccepted > 0 {
			nextLogits = rows[numAccepted-1]
		}
		return accTokens, bonusTok, nextLogits, nil
	}
	nextLogits = c.target.Step(bonusTok)
	elapsed := time.Since(start)
	c.totalGenerated += numAccepted + 1

	// 10. Update rolling acceptance monitoring
	c.recordObservedAcceptanceLocked(len(drafts), numAccepted, verifiedAccepted, verifiedAccepted < len(drafts))

	// 11. Update adaptive depth governor if connected
	if c.governor != nil {
		obs := Qwen38AdaptiveStepObservation{
			ProposedTokens: len(drafts),
			AcceptedTokens: numAccepted,
			StepLatency:    elapsed,
			TargetLatency:  c.targetLatency,
		}
		if c.stepCostFn != nil {
			obs = c.stepCostFn(len(drafts), numAccepted, obs)
		}
		_, _, _ = c.governor.ObserveStep(obs)
	}
	if c.draftDepthCtrl != nil {
		_, _ = c.draftDepthCtrl.Observe(AdaptiveDraftSample{Proposed: len(drafts), Accepted: numAccepted})
	}
	if os.Getenv("FAK_MODEL_SPECULATION_BACKOFF") == "1" {
		speedup := 0.0
		if len(drafts) > 0 {
			speedup = float64(numAccepted+1) / float64(len(drafts))
		}
		c.specBackoff.Observe(speedup)
	}

	path := targetVerificationDecodePath
	targetOps := 0
	targetSteps := len(drafts)
	downgradeReason := ""
	if isBatched {
		path = targetVerificationBatchedPath
		targetOps = 1
		targetSteps = 0
	} else {
		downgradeReason = "unsupported wide-M target shape; fell back to serial decode"
	}
	c.lastTargetVerification = MetalMTPTargetVerificationReceipt{
		TargetVerificationReceipt: TargetVerificationReceipt{
			Schema:                       targetVerificationReceiptSchema,
			Engine:                       targetVerificationEngine,
			Path:                         path,
			OneOperation:                 isBatched,
			TargetVerificationOperations: targetOps,
			TargetDecodeSteps:            targetSteps,
			DraftTokens:                  len(drafts),
			AcceptedTokens:               numAccepted,
			RejectedTokens:               len(drafts) - numAccepted,
			DowngradeReason:              downgradeReason,
			Accounting: SpeculativeCostAccounting{
				Setup:              SpeculativeCostComponent{Nanoseconds: time.Since(start).Nanoseconds(), Measured: true},
				TargetVerification: SpeculativeCostComponent{Nanoseconds: time.Since(start).Nanoseconds(), Measured: true},
				KnownMemoryBytes:   snap.ResidentBytes(),
				MemoryMeasured:     true,
			},
		},
	}
	c.hasTargetVerification = true

	return accTokens, bonusTok, nextLogits, nil
}

func (c *MetalMTPCoordinator) stepRoundQwen35P4Locked(start time.Time, target0 int, boundaryLogits []float32, drafts []int, draftTokens32 []int32, budget, eos int) ([]int, int, []float32, error) {
	tx, txErr := beginQwen35MTPTargetTransaction(c.target, boundaryLogits)
	if txErr != nil {
		nextLogits := c.target.Step(target0)
		elapsed := time.Since(start)
		c.totalGenerated++
		if c.governor != nil {
			obs := Qwen38AdaptiveStepObservation{
				ProposedTokens: 0,
				AcceptedTokens: 0,
				StepLatency:    elapsed,
				TargetLatency:  c.targetLatency,
			}
			if c.stepCostFn != nil {
				obs = c.stepCostFn(0, 0, obs)
			}
			_, _, _ = c.governor.ObserveStep(obs)
		}
		return []int{target0}, -1, nextLogits, nil
	}

	c.draftState.RecordDraft(draftTokens32)
	if c.checkpointMgr != nil && c.sessionID != "" {
		if recordErr := c.checkpointMgr.RecordMTPDraft(c.sessionID, draftTokens32); recordErr != nil {
			rollbackErr := func() error {
				_, localErr := c.draftState.RollbackDraft()
				_, mmuErr := c.checkpointMgr.RollbackMTPDraft(c.sessionID)
				return errors.Join(localErr, mmuErr)
			}()
			abortErr := tx.Abort()
			tx.receipt.AcceptedTokens = 0
			tx.receipt.RejectedTokens = len(drafts)
			c.recordTargetVerificationLocked(tx)
			observeErr := c.observeObservedSpeculativeRoundLocked(start, len(drafts), 0, 0, false)
			return nil, -1, nil, errors.Join(fmt.Errorf("model: record Context-MMU MTP draft: %w", recordErr), rollbackErr, abortErr, observeErr)
		}
	}
	rollbackDraft := func() error {
		_, localErr := c.draftState.RollbackDraft()
		var mmuErr error
		if c.checkpointMgr != nil && c.sessionID != "" {
			_, mmuErr = c.checkpointMgr.RollbackMTPDraft(c.sessionID)
		}
		return errors.Join(localErr, mmuErr)
	}
	abort := func(cause error) ([]int, int, []float32, error) {
		rollbackErr := rollbackDraft()
		abortErr := tx.Abort()
		c.recordTargetVerificationLocked(tx)
		observeErr := c.observeObservedSpeculativeRoundLocked(start, len(drafts), 0, 0, false)
		return nil, -1, nil, errors.Join(cause, rollbackErr, abortErr, observeErr)
	}

	rows, verifyErr := tx.Verify(drafts)
	if verifyErr != nil {
		tx.receipt.AcceptedTokens = 0
		tx.receipt.RejectedTokens = len(drafts)
		return abort(verifyErr)
	}
	if len(rows) != len(drafts) {
		tx.receipt.AcceptedTokens = 0
		tx.receipt.RejectedTokens = len(drafts)
		return abort(fmt.Errorf("model: Qwen3.8 P4 target verification returned %d rows for %d draft tokens", len(rows), len(drafts)))
	}
	for _, row := range rows {
		if len(row) != c.target.M.Cfg.VocabSize {
			tx.receipt.AcceptedTokens = 0
			tx.receipt.RejectedTokens = len(drafts)
			return abort(fmt.Errorf("model: Qwen3.8 P4 target verification returned malformed logits"))
		}
		if c.cfg.EnforceGreedyTripwire {
			for _, l := range row {
				if math.IsNaN(float64(l)) || math.IsInf(float64(l), 0) {
					c.tripwireTripped = true
					c.tripwireReason = "non-finite logits in verification rows"
					tx.receipt.AcceptedTokens = 0
					tx.receipt.RejectedTokens = len(drafts)
					return abort(ErrMetalMTPNonFiniteLogits)
				}
			}
		}
	}

	targetArgmax := make([]int, len(drafts)+1)
	targetArgmax[0] = target0
	for i, row := range rows {
		targetArgmax[i+1] = argmaxF32(row)
	}
	accTokens, bonusTok, tripErr := TripwireVerify(drafts, targetArgmax, boundaryLogits, rows)
	if tripErr != nil {
		c.tripwireTripped = true
		c.tripwireReason = tripErr.Error()
		tx.receipt.AcceptedTokens = 0
		tx.receipt.RejectedTokens = len(drafts)
		return abort(tripErr)
	}

	// Bound the committed round to the caller's admission budget so target and
	// Context-MMU state never include a token discarded by maxNew/EOS (#12344).
	verifiedAccepted := len(accTokens)
	accTokens, bonusTok = admitRoundPrefix(accTokens, bonusTok, budget, eos)
	numAccepted := len(accTokens)
	// Commit the external Context-MMU while the target transaction still owns
	// its pre-panel rollback state. A failed external commit cannot expose the
	// verified live target or any accepted output.
	if c.checkpointMgr != nil && c.sessionID != "" {
		if _, _, commitErr := c.checkpointMgr.CommitMTPDraft(c.sessionID, numAccepted); commitErr != nil {
			return abort(fmt.Errorf("model: commit Context-MMU MTP draft: %w", commitErr))
		}
	}
	if _, commitErr := tx.Commit(numAccepted); commitErr != nil {
		return abort(commitErr)
	}
	c.recordTargetVerificationLocked(tx)
	if _, _, commitErr := c.draftState.CommitDraft(numAccepted); commitErr != nil {
		return nil, -1, nil, fmt.Errorf("model: commit local MTP draft accounting: %w", commitErr)
	}

	if bonusTok < 0 {
		nextLogits := boundaryLogits
		if len(rows) > 0 && numAccepted > 0 {
			nextLogits = rows[numAccepted-1]
		}
		c.totalGenerated += numAccepted
		if observeErr := c.observeObservedSpeculativeRoundLocked(start, len(drafts), numAccepted, verifiedAccepted, verifiedAccepted < len(drafts)); observeErr != nil {
			return nil, -1, nil, observeErr
		}
		return accTokens, bonusTok, nextLogits, nil
	}
	nextLogits := c.target.Step(bonusTok)
	c.totalGenerated += numAccepted + 1
	if observeErr := c.observeObservedSpeculativeRoundLocked(start, len(drafts), numAccepted, verifiedAccepted, verifiedAccepted < len(drafts)); observeErr != nil {
		return nil, -1, nil, observeErr
	}
	return accTokens, bonusTok, nextLogits, nil
}

// Generate drives the complete in-kernel speculative generation loop from prompt to maxNew tokens.
// Output token sequence identity is 100% bit-exact with non-speculative autoregressive decode at temperature zero.
func (c *MetalMTPCoordinator) Generate(ctx context.Context, prompt []int, maxNew int) ([]int, error) {
	if c == nil {
		return nil, ErrMetalMTPNilTarget
	}
	c.generationMu.Lock()
	defer c.generationMu.Unlock()
	c.mu.Lock()
	if c.closed {
		c.mu.Unlock()
		return nil, ErrMetalMTPClosed
	}
	if c.target == nil {
		c.mu.Unlock()
		return nil, ErrMetalMTPNilTarget
	}
	c.mu.Unlock()

	if len(prompt) == 0 {
		return nil, errors.New("model: empty prompt in MetalMTPCoordinator.Generate")
	}
	if maxNew <= 0 {
		return nil, nil
	}

	boundaryLogits := c.target.Prefill(prompt)
	committed := append([]int(nil), prompt...)
	output := make([]int, 0, maxNew)
	eos := c.target.M.Cfg.EOSTokenID

	for len(output) < maxNew {
		if err := ctx.Err(); err != nil {
			return output, err
		}

		// The serial/fallback and early-return StepRound paths emit the boundary
		// argmax as their single token without consulting the admission budget.
		// Stop before that round when the next greedy token is EOS so no EOS
		// position is committed and no EOS is emitted, preserving the pre-round
		// state == prompt+output invariant on every path.
		if eos >= 0 && argmaxF32(boundaryLogits) == eos {
			break
		}

		// StepRound commits the whole accepted round plus its bonus token to the
		// target and the Context-MMU before returning. The round can overshoot the
		// output boundary chosen here by maxNew truncation or EOS exclusion, so
		// bound the commit to the tokens this call will actually admit: pass the
		// remaining maxNew budget and let StepRound trim accepted tokens at EOS
		// (issue #12344). Reply state then shares one stop boundary with output.
		accTokens, bonusTok, nextLogits, err := c.stepRoundLimited(ctx, committed, boundaryLogits, maxNew-len(output), eos)
		if err != nil {
			return output, err
		}

		for _, tok := range accTokens {
			output = append(output, tok)
			committed = append(committed, tok)
		}
		if len(output) >= maxNew {
			break
		}
		if bonusTok == mtpEOSStop {
			break
		}
		if bonusTok >= 0 {
			output = append(output, bonusTok)
			committed = append(committed, bonusTok)
		}
		if len(output) >= maxNew {
			break
		}

		boundaryLogits = nextLogits
	}

	return output, nil
}

// stepRoundLimited is StepRound with an explicit admission budget: it never
// commits more than `budget` accepted tokens nor any token equal to eos, so the
// target KV/GDN/hidden state and the Context-MMU accepted-page count stay in
// lockstep with the output that Generate returns. budget < 0 means unbounded.
func (c *MetalMTPCoordinator) stepRoundLimited(ctx context.Context, committed []int, boundaryLogits []float32, budget, eos int) (accepted []int, bonus int, nextLogits []float32, err error) {
	return c.stepRoundImpl(ctx, committed, boundaryLogits, budget, eos)
}
