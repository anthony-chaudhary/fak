package agent

import (
	"context"
	"errors"
	"math"
	"os"
	"strconv"
	"time"

	"github.com/anthony-chaudhary/fak/internal/enginestep"
)

var errInKernelQwenCohortAborted = errors.New("agent: Qwen cohort aborted; no request replay permitted")

// inKernelDecodeShare adapts TensorFold's wall-time split between prompt steps
// and live decode rounds to the in-kernel coalescer's prepare/decode visits.
// A prompt step taking ns while decoders are live owes them ns*(1-p)/p of
// decode time (p is the prompt's share of wall time, floored at
// inKernelDecodeShareMinPrompt); decode rounds pay the debt down. A decode
// share outside (0,1) keeps p=1: nothing is ever owed and whole-prompt arrival
// ordering is preserved. An optional row budget caps the rows a visit may fill
// beside live decoders; 0 means no cap. In this seam a row is one prepared
// prompt-fill pass alongside the running lanes.
//
// copied). See THIRD_PARTY_NOTICES.md.
const inKernelDecodeShareMinPrompt = 0.01 // below it a step's debt is minutes of decoding, and is no share

// inKernelDecodeShareDebtCapNs caps the owed-debt accumulator at 2s so a long
// prompt fill cannot silence decode rounds for minutes: decode rounds resume
// at least every cap window, bounding how long live lanes can be starved by
// one prepare visit.
const inKernelDecodeShareDebtCapNs = int64(2_000_000_000)

// FAK_INKERNEL_DECODE_SHARE gives live decode rounds a wall-time share in
// (0,1); an explicit value outside (0,1) keeps whole-prompt arrival ordering,
// and an unset value defaults to 0.5.
const inKernelDecodeShareEnv = "FAK_INKERNEL_DECODE_SHARE"

// FAK_INKERNEL_PROMPT_ROW_BUDGET caps the prompt rows a visit fills beside
// live decoders; unset or non-positive means no cap.
const inKernelPromptRowBudgetEnv = "FAK_INKERNEL_PROMPT_ROW_BUDGET"

type InKernelDecodeSharePolicy struct {
	promptShare float64
	debtNs      int64
	rowBudget   int
}

type inKernelDecodeShare = InKernelDecodeSharePolicy

func NewInKernelDecodeSharePolicy(decodeShare float64, rowBudget int) InKernelDecodeSharePolicy {
	share := InKernelDecodeSharePolicy{promptShare: 1, rowBudget: rowBudget}
	if decodeShare > 0 && decodeShare < 1 {
		share.promptShare = max(1-decodeShare, inKernelDecodeShareMinPrompt)
	}
	return share
}

func newInKernelDecodeShare(decodeShare float64, rowBudget int) inKernelDecodeShare {
	return NewInKernelDecodeSharePolicy(decodeShare, rowBudget)
}

func (s *InKernelDecodeSharePolicy) Stepped(ns int64, decoding bool) { s.stepped(ns, decoding) }
func (s *InKernelDecodeSharePolicy) Rounded(ns int64)                { s.rounded(ns) }
func (s *InKernelDecodeSharePolicy) Retired(decoding bool)           { s.retired(decoding) }
func (s *InKernelDecodeSharePolicy) Due(decoding bool) bool          { return s.due(decoding) }
func (s InKernelDecodeSharePolicy) VisitLimit(planned int) int       { return s.visitLimit(planned) }
func (s InKernelDecodeSharePolicy) DebtNs() int64                    { return s.debtNs }

// inKernelDecodeShareFromEnv reads the operator knobs once per cohort episode;
// an unset share defaults to 0.5 and every parse failure falls back to the
// historical no-debt ordering.
func inKernelDecodeShareFromEnv() inKernelDecodeShare {
	fraction := 0.0
	if raw := os.Getenv(inKernelDecodeShareEnv); raw != "" {
		if value, err := strconv.ParseFloat(raw, 64); err == nil {
			fraction = value
		}
	} else {
		// Default ON (0.5): live decode rounds get half the wall beside prompt
		// steps. The q2kxl rank-1 sweep measured the unset default starving
		// decode lanes of mid-episode prompt fills (cohort_wait 251s average,
		// decode window 370s holding ~23s of steps, aggregate decode 25.3 ->
		// 0.9 tok/s from C=1 to C=16). An explicit 0 preserves the historical
		// whole-prompt arrival ordering.
		fraction = 0.5
	}
	budget := 0
	if raw := os.Getenv(inKernelPromptRowBudgetEnv); raw != "" {
		if value, err := strconv.Atoi(raw); err == nil {
			budget = value
		}
	}
	return newInKernelDecodeShare(fraction, budget)
}

// stepped charges a prompt step of ns taken while decoders were live. The debt
// saturates instead of overflowing.
func (s *inKernelDecodeShare) stepped(ns int64, decoding bool) {
	if s.promptShare >= 1 || !decoding || ns <= 0 {
		return
	}
	owed := float64(ns) * (1 - s.promptShare) / s.promptShare
	if owed > math.MaxInt64/2 {
		owed = math.MaxInt64 / 2
	}
	charge := int64(owed)
	if s.debtNs > inKernelDecodeShareDebtCapNs-charge {
		s.debtNs = inKernelDecodeShareDebtCapNs
		return
	}
	s.debtNs += charge
}

// rounded pays a decode round of ns back against the owed debt, floored at zero.
func (s *inKernelDecodeShare) rounded(ns int64) {
	s.debtNs = max(0, s.debtNs-ns)
}

// retired discards debt when its last beneficiary leaves. An incoming prompt
// that is still preparing must not give its future decoder another lane's debt.
func (s *inKernelDecodeShare) retired(decoding bool) {
	if !decoding {
		s.debtNs = 0
	}
}

// due reports whether a prompt step may run now: none owed, or nothing decoding.
func (s *inKernelDecodeShare) due(decoding bool) bool {
	return s.debtNs <= 0 || !decoding
}

// visitLimit caps a visit's planned prompt rows by the row budget; no budget
// leaves the visit uncapped.
func (s inKernelDecodeShare) visitLimit(planned int) int {
	if s.rowBudget <= 0 || s.rowBudget >= planned {
		return planned
	}
	return s.rowBudget
}

type inKernelQwenRequestState struct {
	req   *inKernelCoalesceRequest
	lane  *decodeLane
	panic any
}

// runDecodeCohort retains the device gate across native forwards and late
// preparation. A completed iteration is the only admission boundary: new requests
// run their ordinary scoped lookup and suffix prefill while existing sessions are
// paused, never concurrently with their shared device forward. Each request still
// owns its own session and its Complete-level memory reservations.
//
// The lifecycle follows the V4.1 coordinator: retire and join cleanup before slot
// reuse, publish early results independently, and preserve FIFO across model kinds.
// Final receipts are returned to the drainer for publication after gate release
// and baton handoff, so an idle completion cannot leave ownership behind it.
type qwenCohortRunner struct {
	p                *InKernelPlanner
	cohortID         uint64
	active           []*inKernelQwenRequestState
	final            []*inKernelCoalesceRequest
	joinedCloses     uint32
	panels, peak     int
	macs             int64
	terminal         error
	primary          any
	cause            *inKernelCoalesceRequest
	preparing        *inKernelQwenRequestState
	boundary         *inKernelPrefillBoundary
	boundaryPending  bool
	unstarted        []*inKernelCoalesceRequest
	iteration        *inKernelDecodeIteration
	share            inKernelDecodeShare
	health           *batchStepHealth
	healthCalibrated bool
}

func (r *qwenCohortRunner) setPrimary(value any, request *inKernelCoalesceRequest) {
	if r.primary != nil {
		return
	}
	r.primary, r.cause, r.terminal = value, request, errInKernelQwenCohortAborted
	if r.cause == nil && len(r.active) > 0 {
		r.cause = r.active[0].req
	}
	if r.cause == nil && len(r.final) > 0 {
		r.cause = r.final[0]
	}
}

func (r *qwenCohortRunner) publish(state *inKernelQwenRequestState) {
	request := state.req
	request.receipt.CohortID = r.cohortID
	request.receipt.SessionCloses = r.joinedCloses
	ending := len(r.active) == 0 && (r.preparing == nil || r.preparing == state)
	if ending || r.primary != nil || r.terminal != nil {
		r.final = append(r.final, request)
	} else {
		request.publishReceipt()
	}
}

func (r *qwenCohortRunner) prepare(requests []*inKernelCoalesceRequest, interleave bool) {
	for index, request := range requests {
		state := &inKernelQwenRequestState{req: request}
		r.unstarted = requests[index+1:]
		if r.primary != nil || r.terminal != nil {
			request.result <- inKernelCoalesceResult{err: errInKernelQwenCohortAborted}
			close(request.done)
			r.publish(state)
			continue
		}
		r.preparing = state
		r.boundary = nil
		if interleave {
			r.boundary = &inKernelPrefillBoundary{ready: make(chan struct{}), resume: make(chan error)}
		}
		requestBoundary := r.boundary
		segmentStart, segmentDecoding := time.Now(), len(r.active) > 0
		go func() {
			var out inKernelCoalesceResult
			returned := false
			defer func() {
				if value := recover(); value != nil {
					if err, known := recoverDevicePanic(value); known {
						out.err = err
					} else {
						state.panic, out.err = value, errInKernelQwenCohortAborted
					}
				}
				if !returned && out.err == nil {
					out.err = errInKernelQwenCohortAborted
				}
				request.result <- out
				close(request.done)
				select {
				case request.prepared <- nil:
				default:
				}
			}()
			runCtx := context.WithValue(request.ctx, inKernelCoalesceContextKey{}, request)
			if requestBoundary != nil {
				runCtx = context.WithValue(runCtx, inKernelPrefillBoundaryKey{}, requestBoundary)
			}
			out.result, out.err = request.run(runCtx)
			returned = true
		}()
		lane := r.awaitPreparedLane(request, requestBoundary, segmentStart, segmentDecoding)
		if lane != nil {
			state.lane, lane.ctx = lane, request.ctx
			r.active = append(r.active, state)
			r.iteration = nil
		} else {
			<-request.done
			r.joinedCloses += request.closes.Load()
			if state.panic != nil {
				r.setPrimary(state.panic, request)
			}
			r.publish(state)
		}
		r.preparing, r.boundary = nil, nil
	}
	r.unstarted = nil
}

func (r *qwenCohortRunner) awaitPreparedLane(request *inKernelCoalesceRequest, requestBoundary *inKernelPrefillBoundary, segmentStart time.Time, segmentDecoding bool) *decodeLane {
	if requestBoundary == nil {
		return <-request.prepared
	}
	for {
		select {
		case lane := <-request.prepared:
			r.share.stepped(time.Since(segmentStart).Nanoseconds(), segmentDecoding)
			return lane
		case <-requestBoundary.ready:
			r.boundaryPending = true
			r.share.stepped(time.Since(segmentStart).Nanoseconds(), segmentDecoding)
			func() {
				defer func() {
					if value := recover(); value != nil {
						if err, known := recoverDevicePanic(value); known {
							r.terminal = err
						} else {
							r.setPrimary(value, nil)
						}
					}
				}()
				if len(r.active) > 0 && r.primary == nil && r.terminal == nil {
					r.stepRound()
				}
			}()
			var resumeErr error
			if r.primary != nil || r.terminal != nil {
				resumeErr = errInKernelQwenCohortAborted
			}
			segmentStart, segmentDecoding = time.Now(), len(r.active) > 0
			requestBoundary.resume <- resumeErr
			r.boundaryPending = false
		}
	}
}

func (r *qwenCohortRunner) retire(all bool) bool {
	finished := make([]*inKernelQwenRequestState, 0, len(r.active))
	kept := r.active[:0]
	for _, state := range r.active {
		lane := state.lane
		if all || lane.done || lane.gen >= lane.maxNew {
			if all && lane.err == nil && !lane.done && lane.gen < lane.maxNew {
				lane.err, lane.done = r.terminal, true
			}
			finished = append(finished, state)
		} else {
			kept = append(kept, state)
		}
	}
	clear(r.active[len(kept):])
	r.active = kept
	for _, state := range finished {
		state.req.proceed <- state.lane.err
	}
	for _, state := range finished {
		<-state.req.done
		r.joinedCloses += state.req.closes.Load()
		if state.panic != nil {
			r.setPrimary(state.panic, state.req)
		}
	}
	for _, state := range finished {
		if r.primary != nil && state.req != r.cause {
			state.req.terminalErr = errInKernelQwenCohortAborted
		}
		r.publish(state)
	}
	return len(finished) != 0
}

func (r *qwenCohortRunner) stepRound() bool {
	if r.iteration == nil {
		lanes := make([]*decodeLane, len(r.active))
		for index, state := range r.active {
			lanes[index] = state.lane
			state.req.receipt.CohortSize = max(state.req.receipt.CohortSize, len(r.active))
		}
		r.peak = max(r.peak, len(r.active))
		r.iteration = newInKernelDecodeIteration(lanes, r.p.m, r.p.quant)
	}
	beforePanels, beforeMACs := r.iteration.sharedPanels, r.iteration.sharedMACs
	stepStart := time.Now()
	stepCtx := context.Background()
	if len(r.iteration.lanes) == 1 && r.iteration.lanes[0] != nil && r.iteration.lanes[0].ctx != nil {
		stepCtx = r.iteration.lanes[0].ctx
	}
	switch {
	case !r.health.enabled():
		r.iteration.step(stepCtx)
	case !r.healthCalibrated:
		r.iteration.stepSerial(stepCtx)
		r.health.observeSerial(time.Since(stepStart), r.iteration.forwarded)
		r.healthCalibrated = true
	case r.health.useSerial():
		r.iteration.stepSerial(stepCtx)
		r.health.observeSerial(time.Since(stepStart), r.iteration.forwarded)
	case r.health.probeDue():
		r.iteration.stepSerial(stepCtx)
		r.health.observeSerial(time.Since(stepStart), r.iteration.forwarded)
		r.health.sinceProbe = 0
	default:
		r.iteration.step(stepCtx)
		if r.iteration.serialSteps == 0 {
			r.health.observeBatched(time.Since(stepStart), r.iteration.forwarded)
		}
	}
	r.share.rounded(time.Since(stepStart).Nanoseconds())
	stepPanels := r.iteration.sharedPanels - beforePanels
	stepMACs := r.iteration.sharedMACs - beforeMACs
	r.panels, r.macs = r.panels+stepPanels, r.macs+stepMACs
	for index, state := range r.active {
		if r.iteration.active[index] {
			state.req.receipt.SharedPanels += stepPanels
			state.req.receipt.SharedMACs += stepMACs
		}
	}
	changed := r.retire(false)
	if changed {
		r.iteration = nil
		r.share.retired(len(r.active) > 0)
	}
	return changed
}

func (r *qwenCohortRunner) cleanupIncomplete() {
	if r.terminal == nil {
		r.terminal = errInKernelQwenCohortAborted
	}
	if r.preparing != nil {
		if r.boundaryPending {
			r.boundary.resume <- errInKernelQwenCohortAborted
			r.boundaryPending = false
		}
		<-r.preparing.req.done
		r.joinedCloses += r.preparing.req.closes.Load()
		if r.preparing.panic != nil {
			r.setPrimary(r.preparing.panic, r.preparing.req)
		}
		r.publish(r.preparing)
	}
	for _, request := range r.unstarted {
		request.result <- inKernelCoalesceResult{err: errInKernelQwenCohortAborted}
		close(request.done)
		r.publish(&inKernelQwenRequestState{req: request})
	}
	r.retire(true)
	for _, request := range r.final {
		if r.primary != nil && request == r.cause {
			request.panicValue = r.primary
		} else {
			request.terminalErr = errInKernelQwenCohortAborted
		}
	}
}

func (p *InKernelPlanner) runDecodeCohort(cohort []*inKernelCoalesceRequest) (final []*inKernelCoalesceRequest) {
	deviceWait := time.Now()
	cohort = p.devMu.LockCohort(cohort)
	if len(cohort) == 0 {
		enginestep.Default.ObservePhase(enginestep.PhaseDeviceWait, time.Since(deviceWait))
		return nil
	}
	completed := false
	health := newBatchStepHealth(p)
	r := &qwenCohortRunner{
		p:                p,
		cohortID:         p.coalesceCohortID.Add(1),
		active:           make([]*inKernelQwenRequestState, 0, inKernelDecodeCohortMax),
		share:            inKernelDecodeShareFromEnv(),
		health:           health,
		healthCalibrated: health.calibrated(),
	}
	defer func() {
		if !completed {
			p.finishCoalescedCohort()
			for _, request := range final {
				request.publishReceipt()
			}
		}
	}()
	defer p.devMu.Unlock()
	enginestep.Default.ObservePhase(enginestep.PhaseDeviceWait, time.Since(deviceWait))

	defer func() {
		if completed {
			return
		}
		r.cleanupIncomplete()
		final = r.final
	}()

	func() {
		defer func() {
			if value := recover(); value != nil {
				if err, known := recoverDevicePanic(value); known {
					r.terminal = err
				} else {
					r.setPrimary(value, nil)
				}
			}
		}()
		r.prepare(cohort, false)
		if p.coalesceBatchHook != nil {
			p.coalesceBatchHook(len(r.active))
		}
		for len(r.active) > 0 && r.primary == nil && r.terminal == nil {
			changed := r.stepRound()
			if r.primary != nil || r.terminal != nil || len(r.active) == 0 {
				break
			}
			if !r.share.due(len(r.active) > 0) {
				continue
			}
			limit := r.share.visitLimit(inKernelDecodeCohortMax - len(r.active))
			requests := p.dequeueCoalescedRequests(inKernelCoalesceQwen, limit)
			if len(requests) > 0 {
				prepStart := time.Now()
				interleave := r.share.promptShare < 1
				r.prepare(requests, interleave)
				if !interleave {
					r.share.stepped(time.Since(prepStart).Nanoseconds(), len(r.active) > 0)
				}
				changed = true
			}
			if changed {
				r.iteration = nil
			}
		}
		if p.coalesceSharedHook != nil {
			p.coalesceSharedHook(r.panels, r.macs)
		}
	}()
	enginestep.Default.ObserveCohort(r.peak)
	if len(r.active) > 0 {
		if r.terminal == nil {
			r.terminal = errInKernelQwenCohortAborted
		}
		r.retire(true)
	}
	for _, request := range r.final {
		if r.primary != nil {
			if request == r.cause {
				request.panicValue = r.primary
			} else {
				request.terminalErr = errInKernelQwenCohortAborted
			}
		}
	}
	completed = true
	return r.final
}
