package model

import (
	"context"
	"math"
	"time"
)

// StepRoundTree executes one speculative candidate tree verification cycle.
// Evaluates the full candidate tree (M=16..24 nodes) in one forward pass,
// and extracts the highest-scoring verified token branch via greedy argmax selection.
func (c *MetalMTPCoordinator) StepRoundTree(ctx context.Context, committed []int, boundaryLogits []float32, tree *CandidateTree) (accepted []int, bonus int, nextLogits []float32, err error) {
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

	if tree == nil || len(tree.Nodes) == 0 {
		nextLogits = c.target.Step(target0)
		c.totalGenerated++
		return []int{target0}, -1, nextLogits, nil
	}

	return c.stepRoundTreeLocked(time.Now(), target0, boundaryLogits, tree, -1, -1)
}

// SetAdaptiveDraftDepthController attaches an AdaptiveDraftDepthController to
// bound tree verification depth and observe per-round acceptance.
func (c *MetalMTPCoordinator) SetAdaptiveDraftDepthController(ctrl *AdaptiveDraftDepthController) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.draftDepthCtrl = ctrl
}

// AdaptiveDraftDepthController returns the attached AdaptiveDraftDepthController, if any.
func (c *MetalMTPCoordinator) AdaptiveDraftDepthController() *AdaptiveDraftDepthController {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.draftDepthCtrl
}

// PruneCandidateTreeByDepth returns a copy of tree containing only nodes with
// Depth < maxDepth, with Parent and Children indices remapped cleanly.
// A non-positive maxDepth or nil tree returns tree unchanged.
func PruneCandidateTreeByDepth(tree *CandidateTree, maxDepth int) *CandidateTree {
	if tree == nil || maxDepth <= 0 || len(tree.Nodes) == 0 {
		return tree
	}
	remap := make([]int, len(tree.Nodes))
	for i := range remap {
		remap[i] = -1
	}
	out := &CandidateTree{Nodes: make([]CandidateNode, 0, len(tree.Nodes))}
	for i, n := range tree.Nodes {
		if n.Depth >= maxDepth {
			continue
		}
		parent := -1
		if n.Parent >= 0 && n.Parent < len(remap) {
			parent = remap[n.Parent]
		}
		newIdx := len(out.Nodes)
		remap[i] = newIdx
		out.Nodes = append(out.Nodes, CandidateNode{
			Token:  n.Token,
			Parent: parent,
			Depth:  n.Depth,
		})
		if parent >= 0 {
			out.Nodes[parent].Children = append(out.Nodes[parent].Children, newIdx)
		}
	}
	if len(out.Nodes) == 0 {
		return tree
	}
	return out
}

func (c *MetalMTPCoordinator) observeTreeDepthCtrl(proposed, accepted int, elapsed time.Duration) {
	if c.draftDepthCtrl != nil {
		_, _ = c.draftDepthCtrl.Observe(AdaptiveDraftSample{
			Proposed:            proposed,
			Accepted:            accepted,
			LatencyMilliseconds: float64(elapsed.Microseconds()) / 1000.0,
		})
	}
}

func (c *MetalMTPCoordinator) verifyTreeCandidates(ids, pos []int, allow func(int, int) bool) (rows [][]float32, isBatched bool) {
	N := len(ids)
	if verifyForwardBatchedOK(c.target) {
		rawRows := c.target.VerifyForward(ids, pos, allow)
		if len(rawRows) == N {
			rows = make([][]float32, len(rawRows))
			for i, r := range rawRows {
				rows[i] = append([]float32(nil), r...)
			}
			return rows, true
		}
	}
	rows = make([][]float32, N)
	for i, tok := range ids {
		stepLogits := c.target.Step(tok)
		rows[i] = append([]float32(nil), stepLogits...)
	}
	return rows, false
}

func selectTreeBranch(tree *CandidateTree, target0 int, rows [][]float32) (acceptedIndices []int, bonusTok int, rejected, matched bool) {
	N := len(tree.Nodes)
	matchRoot := -1
	for i, node := range tree.Nodes {
		if node.Parent == -1 && node.Token == target0 {
			matchRoot = i
			break
		}
	}
	if matchRoot == -1 {
		return nil, target0, false, false
	}
	acceptedIndices = []int{matchRoot}
	cur := matchRoot
	pred := argmaxF32(rows[cur])
	for {
		nextChild := -1
		hasCandidate := false
		for _, childIdx := range tree.Nodes[cur].Children {
			if childIdx >= 0 && childIdx < N {
				hasCandidate = true
			}
			if childIdx >= 0 && childIdx < N && tree.Nodes[childIdx].Token == pred {
				nextChild = childIdx
				break
			}
		}
		if nextChild == -1 {
			rejected = hasCandidate
			break
		}
		acceptedIndices = append(acceptedIndices, nextChild)
		cur = nextChild
		pred = argmaxF32(rows[cur])
	}
	return acceptedIndices, pred, rejected, true
}

func (c *MetalMTPCoordinator) stepRoundTreeLocked(start time.Time, target0 int, boundaryLogits []float32, tree *CandidateTree, budget, eos int) ([]int, int, []float32, error) {
	if c.draftDepthCtrl != nil {
		tree = PruneCandidateTreeByDepth(tree, c.draftDepthCtrl.Limit())
	}
	N := len(tree.Nodes)
	ids := tree.Tokens()

	vocabSize := c.target.M.Cfg.VocabSize
	for _, tok := range ids {
		if tok < 0 || (vocabSize > 0 && tok >= vocabSize) {
			nextLogits := c.target.Step(target0)
			c.totalGenerated++
			return nil, target0, nextLogits, nil
		}
	}

	snap, snapErr := c.target.PrefixSnapshot()
	if snapErr != nil {
		nextLogits := c.target.Step(target0)
		c.totalGenerated++
		return []int{target0}, -1, nextLogits, nil
	}
	defer snap.Close()

	draftTokens32 := make([]int32, N)
	for i, t := range ids {
		draftTokens32[i] = int32(t)
	}
	c.draftState.RecordDraft(draftTokens32)
	if c.checkpointMgr != nil && c.sessionID != "" {
		_ = c.checkpointMgr.RecordMTPDraft(c.sessionID, draftTokens32)
	}

	baseLen := c.target.Cache.Len()
	pos := make([]int, N)
	for i, node := range tree.Nodes {
		pos[i] = baseLen + node.Depth
	}

	mask, mErr := tree.DeriveMask()
	if mErr != nil {
		c.rollbackDraftState()
		_ = snap.Restore(c.target)
		nextLogits := c.target.Step(target0)
		c.totalGenerated++
		return []int{target0}, -1, nextLogits, nil
	}

	allow := func(q, k int) bool {
		if q >= 0 && q < len(mask) && k >= 0 && k < len(mask[q]) {
			return mask[q][k]
		}
		return false
	}

	rows, isBatched := c.verifyTreeCandidates(ids, pos, allow)
	if len(rows) != N {
		c.rollbackDraftState()
		_ = snap.Restore(c.target)
		nextLogits := c.target.Step(target0)
		c.totalGenerated++
		return []int{target0}, -1, nextLogits, nil
	}

	if c.cfg.EnforceGreedyTripwire {
		for _, row := range rows {
			for _, l := range row {
				if math.IsNaN(float64(l)) || math.IsInf(float64(l), 0) {
					c.tripwireTripped = true
					c.tripwireReason = "non-finite logits in verification rows"
					c.rollbackDraftState()
					_ = snap.Restore(c.target)
					return nil, -1, nil, ErrMetalMTPNonFiniteLogits
				}
			}
		}
	}

	acceptedIndices, bonusTok, rejected, matched := selectTreeBranch(tree, target0, rows)
	if !matched {
		_, _, _ = c.draftState.CommitDraft(0)
		if c.checkpointMgr != nil && c.sessionID != "" {
			_, _, _ = c.checkpointMgr.CommitMTPDraft(c.sessionID, 0)
		}
		_ = snap.Restore(c.target)
		nextLogits := c.target.Step(target0)
		elapsed := time.Since(start)
		c.totalGenerated++
		c.recordAcceptanceLocked(N, 0)
		c.observeGovernorStep(N, 0, elapsed)
		c.observeTreeDepthCtrl(N, 0, elapsed)
		return nil, target0, nextLogits, nil
	}

	acceptedTokens := make([]int, len(acceptedIndices))
	for i, idx := range acceptedIndices {
		acceptedTokens[i] = tree.Nodes[idx].Token
	}
	acceptedTokens, bonusTok = admitRoundPrefix(acceptedTokens, bonusTok, budget, eos)
	numAccepted := len(acceptedTokens)

	_, _, _ = c.draftState.CommitDraft(numAccepted)
	if c.checkpointMgr != nil && c.sessionID != "" {
		_, _, _ = c.checkpointMgr.CommitMTPDraft(c.sessionID, numAccepted)
	}

	_ = snap.Restore(c.target)
	for _, tok := range acceptedTokens {
		c.target.Step(tok)
	}

	if bonusTok < 0 {
		elapsed := time.Since(start)
		c.totalGenerated += numAccepted
		c.recordObservedAcceptanceLocked(N, numAccepted, len(acceptedIndices), rejected)
		c.observeGovernorStep(N, numAccepted, elapsed)
		c.observeTreeDepthCtrl(N, numAccepted, elapsed)
		return acceptedTokens, bonusTok, boundaryLogits, nil
	}
	nextLogits := c.target.Step(bonusTok)
	elapsed := time.Since(start)
	c.totalGenerated += numAccepted + 1
	c.recordObservedAcceptanceLocked(N, numAccepted, len(acceptedIndices), rejected)
	c.observeGovernorStep(N, numAccepted, elapsed)
	c.observeTreeDepthCtrl(N, numAccepted, elapsed)

	treePath := targetVerificationDecodePath
	treeTargetOps := 0
	treeTargetSteps := N
	treeDowngradeReason := "unsupported wide-M tree target shape; fell back to serial decode"
	if isBatched {
		treePath = targetVerificationBatchedPath
		treeTargetOps = 1
		treeTargetSteps = 0
		treeDowngradeReason = ""
	}
	c.lastTargetVerification = MetalMTPTargetVerificationReceipt{
		TargetVerificationReceipt: TargetVerificationReceipt{
			Schema:                       targetVerificationReceiptSchema,
			Engine:                       targetVerificationEngine,
			Path:                         treePath,
			OneOperation:                 isBatched,
			TargetVerificationOperations: treeTargetOps,
			TargetDecodeSteps:            treeTargetSteps,
			DraftTokens:                  N,
			AcceptedTokens:               numAccepted,
			RejectedTokens:               N - numAccepted,
			DowngradeReason:              treeDowngradeReason,
			Accounting: SpeculativeCostAccounting{
				Setup:              SpeculativeCostComponent{Nanoseconds: time.Since(start).Nanoseconds(), Measured: true},
				TargetVerification: SpeculativeCostComponent{Nanoseconds: time.Since(start).Nanoseconds(), Measured: true},
				KnownMemoryBytes:   snap.ResidentBytes(),
				MemoryMeasured:     true,
			},
		},
	}
	c.hasTargetVerification = true

	return acceptedTokens, bonusTok, nextLogits, nil
}
