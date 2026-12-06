package agent

import (
	"context"
	"errors"
	"fmt"
	"os"
	"time"

	"github.com/anthony-chaudhary/fak/internal/enginestep"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func (ln *decodeLane) decodeOne(ctx context.Context) (next int, advance bool) {
	if err := ctx.Err(); err != nil {
		ln.err, ln.done = err, true
		return 0, false
	}
	if ln.samplerHook != nil {
		ln.samplerHook()
	}
	sampleStart := time.Now()
	effectiveLogits := ln.logits
	if ln.structured != nil {
		var err error
		effectiveLogits, err = ln.structured.maskLogits(ln.logits, ln.stops)
		if err != nil {
			ln.err, ln.done = err, true
			return 0, false
		}
	}
	measurementLogits := effectiveLogits
	forced := false
	reasoning := ln.structured == nil || ln.structured.reasoningActive()
	inSpan := ln.structured.inReasoningSpan()
	if ln.thinking != nil && ln.thinking.spanByToken {
		var err error
		next, forced, err = ln.thinking.closingTokenInSpan(inSpan, ln.vocabSize())
		if err != nil {
			ln.err, ln.done = err, true
			return 0, false
		}
	} else if ln.thinking != nil && reasoning {
		var err error
		next, forced, err = ln.thinking.closingToken(ln.vocabSize())
		if err != nil {
			ln.err, ln.done = err, true
			return 0, false
		}
	}
	if !forced && ln.greedyReady && ln.structured == nil {
		next = ln.greedyNext
	} else if !forced {
		if ln.sampleKeyed && ln.temp > 0 {
			coin := model.KeyedUniform64(ln.sampleKey, model.DomainTargetSample, ln.sampleBase+ln.gen)
			next = sampleLogitsWithPenaltyCoreWS(effectiveLogits, ln.temp, ln.topP, ln.topK, ln.minP, ln.logitBias, ln.freqPenalty, ln.presPenalty, ln.counts, nil, coin, true, &ln.sampling)
		} else {
			next = sampleLogitsWithPenaltyCoreWS(effectiveLogits, ln.temp, ln.topP, ln.topK, ln.minP, ln.logitBias, ln.freqPenalty, ln.presPenalty, ln.counts, ln.rng, 0, false, &ln.sampling)
		}
		if ln.s != nil {
			observeHostSampledToken(ln.s.Backend)
		}
		if ln.sampling.nonFinite {
			ln.err, ln.done = ErrNonFiniteLogits, true
			return 0, false
		}
		if ln.measurement != nil && ln.measurement.topLogprobsK > 0 {
			measurementLogits = ln.sampling.effectiveLogits(effectiveLogits, ln.logitBias, ln.freqPenalty, ln.presPenalty)
		}
		if ln.compact.ready {
			if next < 0 || next >= ln.compact.packet.Count {
				ln.err, ln.done = fmt.Errorf("native sampler: compact index %d outside candidate row", next), true
				return 0, false
			}
			next = ln.compact.packet.IDs[next]
		}
	}
	enginestep.Default.ObservePhase(enginestep.PhaseSample, time.Since(sampleStart))
	if ln.structured != nil {
		if err := ln.structured.accept(next, effectiveLogits); err != nil {
			ln.err, ln.done = err, true
			return 0, false
		}
	}
	if ln.firstDraw != nil {
		ln.firstDraw(next)
		ln.firstDraw = nil
	}
	if next < 0 || ln.stops[next] {
		ln.stopped, ln.done = true, true
		return 0, false
	}
	if err := ln.measurement.record(measurementLogits, next); err != nil {
		ln.err, ln.done = err, true
		return 0, false
	}
	coverageSource := ln.forwardCoverageSource
	if coverageSource == nil {
		coverageSource = ln.s
	}
	if err := ln.measurement.recordForwardCoverage(coverageSource); err != nil {
		ln.err, ln.done = err, true
		return 0, false
	}
	if ln.thinking != nil && ln.thinking.spanByToken {
		ln.thinking.acceptTokenInSpan(inSpan, next)
	} else if ln.thinking != nil && reasoning {
		if err := ln.thinking.acceptToken(next); err != nil {
			ln.err, ln.done = err, true
			return 0, false
		}
	}
	if ln.counts != nil && next < len(ln.counts) {
		ln.counts[next]++
	}
	if ln.emitHook != nil {
		ln.emitHook()
	}
	emitStopped := ln.emit != nil && ln.emit(next)
	ln.gen++
	ln.pages.grow(ln.gen)
	if err := ln.measurement.recordDecodeTrace(ln.gen, next); err != nil {
		ln.err, ln.done = err, true
		return 0, false
	}
	detectCycle := ln.structured == nil && (ln.measurement == nil || ln.measurement.inferenceDisabled)
	if emitStopped || (detectCycle && ln.cycleBreaker.Observe(next)) {
		ln.stopped, ln.done = true, true
		return 0, false
	}
	if ln.emit != nil {
		if err := ctx.Err(); err != nil {
			ln.err, ln.done = err, true
			return 0, false
		}
	}
	if ln.gen == ln.maxNew {
		ln.done = true
		return 0, false
	}
	return next, true
}

func (ln *decodeLane) vocabSize() int {
	if ln.compact.ready {
		return ln.vocab
	}
	if ln.logits != nil {
		return len(ln.logits)
	}
	return ln.vocab
}

func (ln *decodeLane) deviceGreedy() bool {
	return ln.structured == nil && ln.temp <= 0 && len(ln.logitBias) == 0 && ln.freqPenalty == 0 && ln.presPenalty == 0 &&
		(ln.measurement == nil || (ln.measurement.inferenceDisabled && ln.measurement.topLogprobsK == 0))
}

func (ln *decodeLane) step(ctx context.Context, id int) error {
	if ln.engramAttempt != nil {
		return ln.stepWithEngramLookAhead(ctx, id)
	}
	if ln.deviceSamplingCandidates() {
		ln.bookkeeping = nil
		ln.stepSamplingCandidates(id)
		return nil
	}
	ln.compact.ready = false
	if !ln.deviceGreedy() {
		logits := ln.s.Step(id)
		if ln.bookkeeping != nil {
			started := time.Now()
			ln.logits = logits
			ln.bookkeeping.record(started)
		} else {
			ln.logits = logits
		}
		return nil
	}
	ln.bookkeeping = nil
	if ln.logits != nil {
		ln.vocab = len(ln.logits)
	}
	ln.retainGreedyLogits()
	ln.greedyNext, ln.logits = ln.s.StepGreedy(id)
	ln.greedyReady = ln.logits == nil
	return nil
}

type inKernelEngramAttempt struct{ selected bool }
type inKernelEngramAttemptContextKey struct{}

func (ln *decodeLane) stepWithEngramLookAhead(ctx context.Context, id int) error {
	returned := false
	var payload any
	func() {
		defer func() { payload = recover() }()
		if !ln.deviceGreedy() {
			ln.engramAttempt.selected = true
			ln.logits = ln.s.StepWithV41EngramLookAhead(ctx, id)
		} else {
			if ln.logits != nil {
				ln.vocab = len(ln.logits)
			}
			ln.retainGreedyLogits()
			ln.engramAttempt.selected = true
			ln.greedyNext, ln.logits = ln.s.StepGreedyWithV41EngramLookAhead(ctx, id)
			ln.greedyReady = ln.logits == nil
		}
		returned = true
	}()
	if !returned {
		if err, ok := payload.(error); ok && ctx.Err() != nil && errors.Is(err, ctx.Err()) {
			return err
		}
		panic(payload)
	}
	return nil
}

func (ln *decodeLane) retainGreedyLogits() {
	if ln.forwarded != nil {
		ln.s.SetRetainGreedyLogits(true)
	}
}

func (ln *decodeLane) continuationLogits() []float32 {
	if ln.compact.ready || (ln.logits == nil && ln.greedyReady) {
		return ln.s.TakeGreedyLogits()
	}
	return ln.logits
}

func inKernelDecodeSerial(ctx context.Context, ln *decodeLane) {
	for ln.gen < ln.maxNew {
		laneCtx := ctx
		if ln.ctx != nil {
			laneCtx = ln.ctx
		}
		next, advance := ln.decodeOne(laneCtx)
		if !advance {
			return
		}
		stepStart := time.Now()
		if ln.measurement == nil || ln.measurement.traceNow == nil {
			if err := ln.step(laneCtx, next); err != nil {
				ln.err, ln.done = err, true
				return
			}
			enginestep.Default.ObserveDecodeStep(enginestep.PathSerial, 1, time.Since(stepStart))
			if ln.forwarded != nil {
				ln.forwarded = append(ln.forwarded, next)
			}
			continue
		}
		started := ln.measurement.traceNow()
		if err := ln.step(laneCtx, next); err != nil {
			ln.err, ln.done = err, true
			return
		}
		enginestep.Default.ObserveDecodeStep(enginestep.PathSerial, 1, time.Since(stepStart))
		if ln.forwarded != nil {
			ln.forwarded = append(ln.forwarded, next)
		}
		if err := ln.measurement.recordForwardTiming(ln.gen, NativeForwardSessionStep, 1, ln.measurement.traceNow().Sub(started)); err != nil {
			ln.err, ln.done = err, true
			return
		}
	}
}

func inKernelDecodeLanesBatched(ctx context.Context, lanes []*decodeLane, m *model.Model, quant bool) (sharedPanels int, sharedMACs int64) {
	if len(lanes) == 0 {
		return
	}
	d := newInKernelDecodeIteration(lanes, m, quant)
	for d.step(ctx) {
	}
	return d.sharedPanels, d.sharedMACs
}

type inKernelDecodeIteration struct {
	lanes            []*decodeLane
	bs               *model.BatchSession
	ids              []int
	active, greedy   []bool
	serialSteps      int
	sharedPanels     int
	sharedMACs       int64
	forwarded        int
	preReservedLanes int
}

func newInKernelDecodeIteration(lanes []*decodeLane, m *model.Model, quant bool) *inKernelDecodeIteration {
	d := &inKernelDecodeIteration{lanes: lanes, ids: make([]int, len(lanes)), active: make([]bool, len(lanes)), greedy: make([]bool, len(lanes))}
	seqs := make([]*model.Session, len(lanes))
	for i, ln := range lanes {
		seqs[i] = ln.s
	}
	d.bs = &model.BatchSession{M: m, Seqs: seqs, Quant: quant}
	d.bs.ObserveSerialStep = func(reason string, duration time.Duration) {
		d.serialSteps++
		enginestep.Default.ObserveSerialFallback(reason, duration)
	}
	preReserved := 0
	for i, ln := range lanes {
		if seqs[i].ReserveHALKVEpisode(ln.maxNew) {
			preReserved++
		}
	}
	d.preReservedLanes = preReserved
	return d
}

func (d *inKernelDecodeIteration) stepSerial(ctx context.Context) bool {
	anyActive := false
	d.forwarded = 0
	var diagLanes int
	var diagStepSum, diagStepMax time.Duration
	if batchDiagAgentEnabled {
		roundStart := time.Now()
		defer func() {
			fmt.Fprintf(os.Stderr, "fak_batch_serial_diag lanes=%d step_sum_us=%d step_max_us=%d round_us=%d\n",
				diagLanes, diagStepSum.Microseconds(), diagStepMax.Microseconds(), time.Since(roundStart).Microseconds())
		}()
	}
	for i, ln := range d.lanes {
		d.active[i] = false
		if ln.done || ln.gen >= ln.maxNew {
			continue
		}
		laneCtx := ctx
		if ln.ctx != nil {
			laneCtx = ln.ctx
		}
		next, advance := ln.decodeOne(laneCtx)
		if !advance {
			continue
		}
		var traceStart time.Time
		traceClock := ln.measurement != nil && ln.measurement.traceNow != nil
		if traceClock {
			traceStart = ln.measurement.traceNow()
		}
		stepStart := time.Now()
		if err := ln.step(laneCtx, next); err != nil {
			ln.err, ln.done = err, true
			continue
		}
		stepDur := time.Since(stepStart)
		enginestep.Default.ObserveDecodeStep(enginestep.PathSerial, 1, stepDur)
		if traceClock {
			if err := ln.measurement.recordForwardTiming(ln.gen, NativeForwardSessionStep, 1, ln.measurement.traceNow().Sub(traceStart)); err != nil {
				ln.err, ln.done = err, true
				continue
			}
		}
		diagLanes++
		diagStepSum += stepDur
		diagStepMax = max(diagStepMax, stepDur)
		if ln.logits != nil {
			ln.vocab = len(ln.logits)
		}
		if ln.forwarded != nil {
			ln.forwarded = append(ln.forwarded, next)
		}
		d.active[i] = true
		d.forwarded++
		anyActive = true
	}
	return anyActive
}

func (d *inKernelDecodeIteration) step(ctx context.Context) bool {
	lanes, bs, ids, active, greedy := d.lanes, d.bs, d.ids, d.active, d.greedy
	agentDiagT0 := time.Now()
	anyActive := false
	for i, ln := range lanes {
		active[i] = false
		if ln.done || ln.gen >= ln.maxNew {
			continue
		}
		laneCtx := ctx
		if ln.ctx != nil {
			laneCtx = ln.ctx
		}
		next, advance := ln.decodeOne(laneCtx)
		if !advance {
			continue
		}
		ids[i] = next
		active[i] = true
		anyActive = true
	}
	agentDiagSample := time.Since(agentDiagT0)
	d.forwarded = 0
	if !anyActive {
		return false
	}
	activeLanes := 0
	var forwardNow func() time.Time
	for i, isActive := range active {
		if !isActive {
			continue
		}
		activeLanes++
		if forwardNow == nil && lanes[i].measurement != nil {
			forwardNow = lanes[i].measurement.traceNow
		}
	}
	var forwardStarted time.Time
	if forwardNow != nil {
		forwardStarted = forwardNow()
	}
	stepStart := time.Now()
	d.serialSteps = 0
	var next []int
	out, panels, macs, probed := runQwenSharedReceiptProbe(bs, ids, active)
	anyGreedy := false
	if !probed {
		for i, ln := range lanes {
			greedy[i] = active[i] && ln.deviceGreedy()
			if greedy[i] {
				ln.retainGreedyLogits()
			}
			anyGreedy = anyGreedy || greedy[i]
		}
		if anyGreedy {
			out, next = bs.StepBatchActiveGreedy(ids, active, greedy)
		} else {
			out = bs.StepBatchActive(ids, active)
		}
		panels = bs.LastStepSharedPanels()
		macs = bs.LastStepMACs()
	}
	d.forwarded = activeLanes
	if d.serialSteps == 0 {
		enginestep.Default.ObserveDecodeStep(enginestep.PathBatched, activeLanes, time.Since(stepStart))
	}
	if batchDiagAgentEnabled {
		fmt.Fprintf(os.Stderr, "fak_batch_agent_diag lanes=%d sample_us=%d step_us=%d total_us=%d\n",
			activeLanes, agentDiagSample.Microseconds(), time.Since(stepStart).Microseconds(), time.Since(agentDiagT0).Microseconds())
	}
	if forwardNow != nil {
		duration := forwardNow().Sub(forwardStarted)
		for i, isActive := range active {
			if !isActive {
				continue
			}
			if err := lanes[i].measurement.recordForwardTiming(lanes[i].gen, NativeForwardStepBatchActive, activeLanes, duration); err != nil {
				lanes[i].err, lanes[i].done = err, true
			}
		}
	}
	d.sharedPanels += panels
	d.sharedMACs += macs
	for i, ln := range lanes {
		if active[i] {
			if len(lanes) != 1 || probed || anyGreedy {
				ln.bookkeeping = nil
			}
			var bookkeepingStarted time.Time
			if ln.bookkeeping != nil {
				bookkeepingStarted = time.Now()
			}
			if ln.logits != nil {
				ln.vocab = len(ln.logits)
			}
			ln.compact.ready = false
			ln.logits = out[i]
			ln.greedyReady = next != nil && greedy[i] && out[i] == nil
			if ln.greedyReady {
				ln.greedyNext = next[i]
			}
			if ln.bookkeeping != nil {
				ln.bookkeeping.record(bookkeepingStarted)
			}
			if lanes[i].forwarded != nil {
				lanes[i].forwarded = append(lanes[i].forwarded, ids[i])
			}
		}
	}

	return true
}
