package agent

import (
	"context"
	"errors"
	"fmt"
	"log"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/enginestep"
	"github.com/anthony-chaudhary/fak/internal/model"
)

var errInKernelV41CohortAborted = errors.New("agent: V4.1 cohort aborted; no request replay permitted")

// runV41CoalescedGenerate validates the production V4.1 coordinator boundary.
// StepV41Batch still owns exact runtime admission and backend execution ownership.
func (p *InKernelPlanner) runV41CoalescedGenerate(ctx context.Context, run func(context.Context) (inKernelGenerateResult, error)) (inKernelGenerateResult, error) {
	decline := func() (inKernelGenerateResult, error) {
		return inKernelGenerateResult{}, fmt.Errorf("%w: planner lacks V4.1 cohort prerequisites", model.ErrV41BatchUnavailable)
	}
	if p == nil || !p.batchDecode || p.m == nil || !p.m.Cfg.IsDeepSeekV41() || p.backend == nil {
		return decline()
	}
	owner, ok := p.backend.(compute.ForwardExecutionOwnerBackend)
	if !ok || owner.ForwardExecutionOwner() == nil {
		return decline() // An implemented nil owner also fails closed.
	}
	if _, ok := p.backend.(interface {
		V41SharedHeadAvailable(compute.Dtype, int, int, int) bool
	}); !ok || !p.backend.Caps().DeviceMemory {
		return decline()
	}
	return p.runCoalescedGenerateKind(ctx, run, inKernelCoalesceV41)
}

type inKernelV41RequestState struct {
	req              *inKernelCoalesceRequest
	lane             *decodeLane
	panic            any
	basePanels       int
	baseRows         int
	endPanels        int
	endRows          int
	endCloses        uint32
	peakActive       int
	coldPrefillLanes int
	participated     bool
	ended            bool
	receiptStored    bool
}

type inKernelV41Fatal struct {
	value   any
	request *inKernelCoalesceRequest
}

func (p *InKernelPlanner) runV41DecodeCohort(cohort []*inKernelCoalesceRequest, decode func(context.Context, []*decodeLane, *model.Model) (inKernelV41DecodeReceipt, error)) {
	fatal := p.runV41DecodeCohortCore(cohort, func(int) inKernelV41DecodeFunc { return decode })
	if fatal != nil {
		if fatal.request != nil {
			fatal.request.publishReceipt()
		}
		panic(fatal.value)
	}
}

// inKernelV41DecodeFunc is one V4.1 decode driver for a locked cohort.
type inKernelV41DecodeFunc func(context.Context, []*decodeLane, *model.Model) (inKernelV41DecodeReceipt, error)

// runV41DecodeCohortCore takes the driver from pick only after LockCohort has
// pruned canceled requests, so a cohort of one never reaches the batch driver.
type v41CohortRunner struct {
	p            *InKernelPlanner
	cohortID     uint64
	active       []*inKernelV41RequestState
	byLane       map[*decodeLane]*inKernelV41RequestState
	sharedPanels int
	sharedRows   int
	episodePeak  int
	joinedCloses uint32
	primary      any
	cause        *inKernelV41RequestState
	share        inKernelDecodeShare
	shareVisit   time.Time
}

func (r *v41CohortRunner) setPrimary(value any, state *inKernelV41RequestState) {
	if value == nil || r.primary != nil {
		return
	}
	r.primary = value
	r.cause = state
	if r.cause == nil && len(r.active) > 0 {
		r.cause = r.active[0]
	}
}

func (r *v41CohortRunner) receiptFor(state *inKernelV41RequestState) InKernelBatchReceipt {
	receipt := InKernelBatchReceipt{CohortID: r.cohortID, SessionCloses: state.endCloses, ColdPrefillLanes: state.coldPrefillLanes}
	if state.participated {
		endPanels, endRows := r.sharedPanels, r.sharedRows
		if state.ended {
			endPanels, endRows = state.endPanels, state.endRows
		}
		receipt.CohortSize = state.peakActive
		receipt.SharedPanels = max(0, endPanels-state.basePanels)
		receipt.SharedRows = max(0, endRows-state.baseRows)
	}
	return receipt
}

func (r *v41CohortRunner) publish(state *inKernelV41RequestState) {
	if state.receiptStored {
		return
	}
	state.req.receipt = r.receiptFor(state)
	state.receiptStored = true
	if r.primary != nil && state == r.cause {
		state.req.panicValue = r.primary
		return
	}
	state.req.publishReceipt()
}

func (r *v41CohortRunner) removeActive(states []*inKernelV41RequestState) {
	retiring := make(map[*inKernelV41RequestState]bool, len(states))
	for _, state := range states {
		retiring[state] = true
		delete(r.byLane, state.lane)
	}
	kept := r.active[:0]
	for _, state := range r.active {
		if !retiring[state] {
			kept = append(kept, state)
		}
	}
	keptLength := len(kept)
	for index := keptLength; index < len(r.active); index++ {
		r.active[index] = nil
	}
	r.active = r.active[:keptLength]
}

func (r *v41CohortRunner) prepare(requests []*inKernelCoalesceRequest) []*decodeLane {
	selected := make([]*inKernelV41RequestState, len(requests))
	for index, request := range requests {
		selected[index] = &inKernelV41RequestState{req: request, basePanels: r.sharedPanels, baseRows: r.sharedRows}
	}
	admitted := make([]*decodeLane, 0, len(requests))
	accept := func(state *inKernelV41RequestState, lane *decodeLane) {
		if lane != nil {
			state.lane = lane
			lane.ctx = state.req.ctx
			r.active = append(r.active, state)
			r.byLane[lane] = state
			admitted = append(admitted, lane)
			return
		}
		<-state.req.done
		state.endCloses = r.joinedCloses
		if state.panic != nil {
			r.setPrimary(state.panic, state)
		}
		r.publish(state)
	}
	offerCh := v41ColdOfferChannel(len(selected))
	var offers []*v41ColdOffer
	var parked []*inKernelV41RequestState
	started := 0
	for _, state := range selected {
		go r.runPrepareGoroutine(state, offerCh)
		started++
		select {
		case offer := <-offerCh:
			offers = append(offers, offer)
			parked = append(parked, state)
		case lane := <-state.req.prepared:
			accept(state, lane)
		}
		if r.primary != nil {
			break
		}
	}
	if len(offers) != 0 {
		var replies []v41ColdReply
		if r.primary == nil {
			var panicValue any
			replies, panicValue = resolveV41ColdOffers(offers, r.p.m.PrefillV41ColdCohort)
			r.setPrimary(panicValue, parked[0])
		}
		for index, offer := range offers {
			reply := v41ColdReply{err: errInKernelV41CohortAborted}
			if r.primary == nil {
				reply = replies[index]
				if !reply.serial && reply.err == nil && len(reply.logits) != 0 {
					parked[index].coldPrefillLanes = len(offers)
				}
			}
			offer.resume <- reply
			accept(parked[index], <-parked[index].req.prepared)
		}
	}
	if r.primary != nil {
		for _, state := range selected[started:] {
			state.req.result <- inKernelCoalesceResult{err: errInKernelV41CohortAborted}
			close(state.req.done)
			state.req.terminalErr = errInKernelV41CohortAborted
			state.endCloses = r.joinedCloses
			r.publish(state)
		}
	}
	return admitted
}

func (r *v41CohortRunner) runPrepareGoroutine(state *inKernelV41RequestState, offerCh chan *v41ColdOffer) {
	request := state.req
	var out inKernelCoalesceResult
	defer func() {
		if cause := recover(); cause != nil {
			if err, known := recoverDevicePanic(cause); known {
				out.err = err
			} else {
				state.panic, out.err = cause, errInKernelV41CohortAborted
			}
			if state.lane != nil && state.lane.err != nil {
				out.err = state.lane.err
			}
		}
		request.result <- out
		close(request.done)
		select {
		case request.prepared <- nil:
		default:
		}
	}()
	runCtx := context.WithValue(request.ctx, inKernelCoalesceContextKey{}, request)
	if offerCh != nil {
		runCtx = context.WithValue(runCtx, v41ColdPrefillKey{}, &v41ColdPrefillSlot{offers: offerCh})
	}
	out.result, out.err = request.run(runCtx)
}

func (r *v41CohortRunner) membership(lanes []*decodeLane) {
	if len(lanes) > r.episodePeak {
		r.episodePeak = len(lanes)
	}
	for _, lane := range lanes {
		if state := r.byLane[lane]; state != nil {
			state.participated = true
			if len(lanes) > state.peakActive {
				state.peakActive = len(lanes)
			}
		}
	}
}

func (r *v41CohortRunner) finishGroup(states []*inKernelV41RequestState) {
	for _, state := range states {
		state.req.proceed <- state.lane.err
	}
	for _, state := range states {
		<-state.req.done
		if state.panic != nil {
			r.setPrimary(state.panic, state)
		}
	}
	for _, state := range states {
		r.joinedCloses += state.req.closes.Load()
	}
	for _, state := range states {
		state.endCloses = r.joinedCloses
		if r.primary != nil && state != r.cause {
			state.req.terminalErr = errInKernelV41CohortAborted
		}
		r.publish(state)
	}
	r.removeActive(states)
}

func (r *v41CohortRunner) retire(lanes []*decodeLane) error {
	states := make([]*inKernelV41RequestState, 0, len(lanes))
	for _, lane := range lanes {
		if state := r.byLane[lane]; state != nil {
			state.endPanels, state.endRows, state.ended = r.sharedPanels, r.sharedRows, true
			states = append(states, state)
		}
	}
	if len(states) > 0 {
		r.finishGroup(states)
	}
	if r.primary != nil {
		for _, state := range r.active {
			if state != r.cause {
				state.req.terminalErr = errInKernelV41CohortAborted
			}
		}
		return errInKernelV41CohortAborted
	}
	return nil
}

func (r *v41CohortRunner) admit(freeSlots int) ([]*decodeLane, error) {
	now := time.Now()
	if !r.shareVisit.IsZero() {
		r.share.rounded(now.Sub(r.shareVisit).Nanoseconds())
	}
	r.shareVisit = now
	if !r.share.due(true) {
		return nil, nil
	}
	freeSlots = r.share.visitLimit(min(freeSlots, 4-len(r.active)))
	admitted := make([]*decodeLane, 0, freeSlots)
	attempts := 0
	for len(admitted) < freeSlots && attempts < 4 && r.primary == nil {
		limit := min(freeSlots-len(admitted), 4-attempts)
		requests := r.p.dequeueV41CoalescedRequests(limit)
		if len(requests) == 0 {
			break
		}
		attempts += len(requests)
		prepStart := time.Now()
		admitted = append(admitted, r.prepare(requests)...)
		r.share.stepped(time.Since(prepStart).Nanoseconds(), true)
	}
	if r.primary != nil {
		return admitted, errInKernelV41CohortAborted
	}
	return admitted, nil
}

func (p *InKernelPlanner) runV41DecodeCohortCore(cohort []*inKernelCoalesceRequest, pick func(lanes int) inKernelV41DecodeFunc) *inKernelV41Fatal {
	deviceWait := time.Now()
	cohort = p.devMu.LockCohort(cohort)
	if len(cohort) == 0 {
		enginestep.Default.ObservePhase(enginestep.PhaseDeviceWait, time.Since(deviceWait))
		return nil
	}
	decode := pick(len(cohort))
	gateHeld := true
	defer func() {
		if gateHeld {
			p.devMu.Unlock()
		}
	}()
	enginestep.Default.ObservePhase(enginestep.PhaseDeviceWait, time.Since(deviceWait))

	r := &v41CohortRunner{
		p:        p,
		cohortID: p.coalesceCohortID.Add(1),
		active:   make([]*inKernelV41RequestState, 0, 4),
		byLane:   make(map[*decodeLane]*inKernelV41RequestState, 4),
		share:    inKernelDecodeShareFromEnv(),
	}
	lanes := r.prepare(cohort)
	r.membership(lanes)
	lifecycle := &inKernelV41Lifecycle{
		progress:   func(panels, rows int) { r.sharedPanels, r.sharedRows = panels, rows },
		membership: r.membership,
		retire:     r.retire,
		admit:      r.admit,
	}

	var receipt inKernelV41DecodeReceipt
	var terminal error
	if r.primary == nil {
		func() {
			defer func() {
				if cause := recover(); cause != nil {
					if err, known := recoverDevicePanic(cause); known {
						terminal = err
					} else {
						r.setPrimary(cause, nil)
					}
				}
			}()
			if p.coalesceBatchHook != nil {
				p.coalesceBatchHook(len(lanes))
			}
			baseCtx := context.Background()
			if len(lanes) == 1 && lanes[0] != nil && lanes[0].ctx != nil {
				baseCtx = lanes[0].ctx
			}
			decodeCtx := context.WithValue(baseCtx, inKernelV41LifecycleContextKey{}, lifecycle)
			receipt, terminal = decode(decodeCtx, lanes, p.m)
		}()
	}
	if receipt.sharedPanels > r.sharedPanels {
		r.sharedPanels = receipt.sharedPanels
	}
	if receipt.sharedRows > r.sharedRows {
		r.sharedRows = receipt.sharedRows
	}
	func() {
		defer func() {
			if recovered := recover(); recovered != nil {
				if len(r.active) == 0 {
					log.Printf("agent: V4.1 cohort observer panic after all requests retired: %v", recovered)
					return
				}
				r.setPrimary(recovered, nil)
			}
		}()
		if p.coalesceSharedHook != nil {
			p.coalesceSharedHook(r.sharedPanels, 0)
		}
		enginestep.Default.ObserveCohort(r.episodePeak)
	}()
	if r.primary != nil {
		terminal = errInKernelV41CohortAborted
	}
	remaining := append([]*inKernelV41RequestState(nil), r.active...)
	for _, state := range remaining {
		lane := state.lane
		if !state.ended {
			state.endPanels, state.endRows, state.ended = r.sharedPanels, r.sharedRows, true
		}
		if lane.err == nil && !lane.done && lane.gen < lane.maxNew {
			lane.err = terminal
			if lane.err == nil {
				lane.err = errInKernelV41CohortAborted
			}
			lane.done = true
		}
		if r.primary != nil && state != r.cause {
			lane.err = errInKernelV41CohortAborted
			lane.done = true
			state.req.terminalErr = errInKernelV41CohortAborted
		}
	}
	if len(remaining) > 0 {
		r.finishGroup(remaining)
	}
	p.devMu.Unlock()
	gateHeld = false
	if r.primary != nil {
		if r.cause == nil {
			return &inKernelV41Fatal{value: r.primary}
		}
		r.cause.req.panicValue = r.primary
		return &inKernelV41Fatal{value: r.primary, request: r.cause.req}
	}
	return nil
}
