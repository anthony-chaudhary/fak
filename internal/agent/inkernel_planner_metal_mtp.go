package agent

import (
	"context"
	"fmt"
	"time"

	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/internal/enginestep"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/nativeperf"
	"github.com/anthony-chaudhary/fak/internal/radixkv"
)

func (p *InKernelPlanner) generateReusedMetalMTP(
	ctx context.Context,
	ids []int,
	maxNew int,
	temp, topP float64,
	topK int,
	logitBias model.LogitBias,
	freqPenalty, presPenalty float64,
	stops map[int]bool,
	emit func(int) bool,
	measurementOpt ...*nativeInferenceMeasurement,
) (res inKernelGenerateResult, err error) {
	promptTok := len(ids)
	if promptTok == 0 {
		return inKernelGenerateResult{}, nil
	}
	if err = ctx.Err(); err != nil {
		return inKernelGenerateResult{}, err
	}
	p.metalMTPMu.Lock()
	defer p.metalMTPMu.Unlock()
	if err = ctx.Err(); err != nil {
		return inKernelGenerateResult{}, err
	}
	nonDecode := nativeperf.BeginNonDecodeWork()
	defer nonDecode.End()

	reuse := p.tree != nil && inKernelPlannerPrefixReuseSupported(p.m, p.backend)
	s, logits, matched, cacheable, sourceTier, prefillS, err := p.prepareMetalMTPPrefixAndPrefill(ctx, ids, maxNew, reuse, measurementOpt...)
	if s != nil {
		defer s.Close()
	}
	if err != nil {
		return inKernelGenerateResult{}, err
	}

	nonDecode.End()
	hostSpan := nativeperf.StartDecodeSpan()
	defer hostSpan.Abandon()
	td := time.Now()
	coord := p.metalMTPCoordinator
	coord.SetTargetSession(s)
	checkpointMgr := ctxmmu.NewCheckpointManager(nil, nil, nil, nil)
	const sessionID = "metal-mtp"
	if _, checkpointErr := checkpointMgr.SaveInPlaceCheckpoint(sessionID); checkpointErr != nil {
		return inKernelGenerateResult{}, fmt.Errorf("agent: initialize Metal MTP checkpoint %q: %w", sessionID, checkpointErr)
	}
	coord.SetMMU(checkpointMgr, sessionID)
	defer coord.SetMMU(nil, "")

	if tripErr := coord.CheckSamplingTripwire(temp, freqPenalty); tripErr != nil {
		if coord.Config().EnforceGreedyTripwire {
			temp = 0.0
			topP = 1.0
			topK = 0
			freqPenalty = 0.0
			presPenalty = 0.0
		}
	}

	gen, stopped, tally, err := runMetalMTPRounds(ctx, coord, ids, logits, maxNew, stops, emit)
	decodeS := time.Since(td).Seconds()
	hostSpan.Finish(ctx, max(gen-1, 0))
	nonDecode = nativeperf.BeginNonDecodeWork()
	enginestep.Default.ObservePhase(enginestep.PhaseDecode, time.Since(td))
	p.recordNativePhase(nativePhaseTraceID(ctx), NativePhaseDecode, td, time.Since(td), err == nil)
	p.recordNativePhase(nativePhaseTraceID(ctx), NativePhaseTerminal, time.Now(), 0, err == nil)
	return inKernelGenerateResult{
		gen:        gen,
		promptTok:  promptTok,
		cacheable:  cacheable,
		matched:    matched,
		sourceTier: sourceTier,
		prefillS:   prefillS,
		decodeS:    decodeS,
		stopped:    stopped,
		spec:       tally,
	}, err
}

func (p *InKernelPlanner) prepareMetalMTPPrefixAndPrefill(
	ctx context.Context,
	ids []int,
	maxNew int,
	reuse bool,
	measurementOpt ...*nativeInferenceMeasurement,
) (s *model.Session, logits []float32, matched, cacheable int, sourceTier radixkv.SnapshotTier, prefillS float64, err error) {
	var cachedLogits []float32
	if reuse {
		p.mu.Lock()
		b, m := p.tree.Lookup(ids)
		cacheable = m
		matched = m
		if k := b.KV(); k != nil {
			s = p.sessionFromPrefixClone(ctx, k)
			if m >= len(ids) {
				cachedLogits = b.Logits()
			}
			sourceTier = radixkv.SnapshotTierDeviceL1
		}
		p.tree.Done(b)
		p.mu.Unlock()

		if s != nil && matched >= len(ids) && cachedLogits == nil {
			if inKernelRefeedLastTokenForExactHit(s, len(ids)) {
				matched = len(ids) - 1
			} else {
				s, matched = nil, 0
				sourceTier = radixkv.SnapshotTierMiss
			}
		}
	}
	if s == nil {
		matched = 0
		s = p.m.NewSession()
	}
	p.configureNativeSession(s)
	applyPromptPanelHeadroom(ctx, s)

	p.recordTurnTax(len(ids), cacheable, matched)
	enginestep.Default.ObservePrefixMatched(matched)

	logits = cachedLogits
	if logits == nil {
		tp := time.Now()
		prefillAt := matched
		if prefillAt < len(ids) {
			rawLogits, perr := p.prefillDivergentSuffix(ctx, s, ids[prefillAt:], measurementOpt...)
			if perr != nil {
				p.recordNativePhase(nativePhaseTraceID(ctx), NativePhasePrefill, tp, time.Since(tp), false)
				return s, nil, matched, cacheable, sourceTier, 0, perr
			}
			logits = append([]float32(nil), rawLogits...)
		}
		prefillS = time.Since(tp).Seconds()
		enginestep.Default.ObservePhase(enginestep.PhasePrefill, time.Since(tp))
		p.recordNativePhase(nativePhaseTraceID(ctx), NativePhasePrefill, tp, time.Since(tp), true)
		p.observeFirstPrefillPlanLedgerDiff(len(ids), maxNew)
	} else {
		logits = append([]float32(nil), cachedLogits...)
	}
	if err = ctx.Err(); err != nil {
		return s, nil, matched, cacheable, sourceTier, prefillS, err
	}
	if reuse {
		p.mu.Lock()
		b, m := p.tree.Lookup(ids)
		leaf := p.tree.InsertCloneWithLogits(b, ids[m:], s.Cache, logits)
		p.tree.Done(leaf)
		p.mu.Unlock()
		p.noteKVPrefixAdmitted()
	}
	return s, logits, matched, cacheable, sourceTier, prefillS, nil
}

func runMetalMTPRounds(
	ctx context.Context,
	coord *model.MetalMTPCoordinator,
	ids []int,
	logits []float32,
	maxNew int,
	stops map[int]bool,
	emit func(int) bool,
) (int, bool, SpeculativeDecodeTally, error) {
	committed := append([]int(nil), ids...)
	gen := 0
	stopped := false
	curLogits := logits
	var round speculativeRoundObservation
	var err error

	for gen < maxNew {
		round.close(gen)
		if err = ctx.Err(); err != nil {
			break
		}
		before := coord.Stats()
		roundStart := time.Now()
		accTokens, bonusTok, nextLogits, stepErr := coord.StepRound(ctx, committed, curLogits)
		if stepErr != nil {
			err = stepErr
			break
		}
		if after := coord.Stats(); after.TotalProposed > before.TotalProposed {
			round.open(roundStart, after.TotalProposed-before.TotalProposed, after.TotalAccepted-before.TotalAccepted, gen)
		} else {
			enginestep.Default.ObserveDecodeStep(enginestep.PathSerial, 1, time.Since(roundStart))
		}
		roundStopped := false
		for _, tok := range accTokens {
			if tok < 0 || stops[tok] {
				roundStopped = true
				stopped = true
				break
			}
			emitStopped := emit != nil && emit(tok)
			gen++
			committed = append(committed, tok)
			if emitStopped || gen == maxNew {
				roundStopped = true
				stopped = emitStopped
				break
			}
		}
		if roundStopped || gen == maxNew {
			break
		}
		if bonusTok >= 0 {
			if stops[bonusTok] {
				stopped = true
				break
			}
			emitStopped := emit != nil && emit(bonusTok)
			gen++
			committed = append(committed, bonusTok)
			if emitStopped || gen == maxNew {
				stopped = emitStopped
				break
			}
		}
		curLogits = nextLogits
	}
	round.close(gen)
	return gen, stopped, round.tally, err
}
