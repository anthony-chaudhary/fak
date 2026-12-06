package agent

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/anthony-chaudhary/fak/internal/enginestep"
	"github.com/anthony-chaudhary/fak/internal/model"
)

// The production V4.1 coordinator owns each request Session until this driver
// returns, preserves coalescedDecode's no-request-retry boundary, and delivers
// lane.err individually instead of broadcasting a peer's failure to every request.
// The planner gate may surround this call; the backend mutex must not, because
// StepV41Batch and public Session.Step acquire their own recording-domain owner.
func inKernelDecodeV41Lanes(ctx context.Context, lanes []*decodeLane, m *model.Model) (inKernelV41DecodeReceipt, error) {
	return inKernelDecodeV41LanesWithOps(ctx, lanes, inKernelV41DecodeOps{
		batch:  m.StepV41Batch,
		serial: inKernelV41SerialStep,
		wait:   inKernelV41BusyWait,
	})
}

// inKernelV41DriverForLanes selects the V4.1 driver for a locked cohort of n lanes.
func inKernelV41DriverForLanes(n int) inKernelV41DecodeFunc {
	if n == 1 {
		return inKernelDecodeV41SingleLane
	}
	return inKernelDecodeV41Lanes
}

// inKernelDecodeV41SingleLane is the c=1 driver. A cohort of one never reaches
// StepV41Batch: every step takes the serial Session.Step path with the same token.
func inKernelDecodeV41SingleLane(ctx context.Context, lanes []*decodeLane, m *model.Model) (inKernelV41DecodeReceipt, error) {
	_ = m
	return inKernelDecodeV41LanesWithOps(ctx, lanes, inKernelV41DecodeOps{
		batch: func(input []model.V41BatchLane) (model.V41BatchResult, error) {
			out := model.V41BatchResult{Lanes: make([]model.V41BatchLaneResult, len(input))}
			for i, lane := range input {
				out.Lanes[i].ID = lane.ID
			}
			return out, model.ErrV41BatchUnavailable
		},
		serial: inKernelV41SerialStep,
		wait:   inKernelV41BusyWait,
	})
}

func inKernelV41SerialStep(s *model.Session, token int) (logits []float32, err error) {
	defer func() {
		if primary := recover(); primary != nil {
			var handled bool
			err, handled = recoverDevicePanic(primary)
			if !handled {
				panic(primary)
			}
		}
	}()
	return s.Step(token), nil
}

func inKernelV41BusyWait(ctx context.Context) error {
	// Mutex ownership has no notification API. A bounded sleep avoids
	// spinning; every retry rechecks each request's cancellation.
	timer := time.NewTimer(time.Millisecond)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}

type inKernelV41DecodeReceipt struct {
	sharedPanels int
	sharedRows   int
}

// Test substitution is confined to this private driver. It is not an admission
// capability, and scripted results cannot qualify model arithmetic or serving.
type inKernelV41DecodeOps struct {
	batch  func([]model.V41BatchLane) (model.V41BatchResult, error)
	serial func(*model.Session, int) ([]float32, error)
	wait   func(context.Context) error
}

type inKernelV41Lifecycle struct {
	admit      func(int) ([]*decodeLane, error)
	retire     func([]*decodeLane) error
	progress   func(int, int)
	membership func([]*decodeLane)
}

type inKernelV41LifecycleContextKey struct{}

type inKernelV41Pending struct {
	lane    *decodeLane
	id      uint64
	token   int
	pending bool
}

func inKernelV41LaneContext(ctx context.Context, lane *decodeLane) context.Context {
	if lane.ctx != nil {
		return lane.ctx
	}
	return ctx
}

type InKernelDecodeCoordinatorSpec struct {
	ModelFamily     string
	MaxCohort       int
	DecodeShare     float64
	PromptRowBudget int
}

type InKernelDecodeReceipt struct {
	SharedPanels int
	SharedRows   int
}

type InKernelDecodeOps struct {
	Batch  func([]model.V41BatchLane) (model.V41BatchResult, error)
	Serial func(*model.Session, int) ([]float32, error)
	Wait   func(context.Context) error
}

type InKernelDecodeCoordinator struct {
	spec  InKernelDecodeCoordinatorSpec
	ops   InKernelDecodeOps
	share InKernelDecodeSharePolicy
}

func NewInKernelDecodeCoordinator(spec InKernelDecodeCoordinatorSpec, ops InKernelDecodeOps) *InKernelDecodeCoordinator {
	if spec.ModelFamily == "" {
		spec.ModelFamily = "generic"
	}
	if spec.MaxCohort <= 0 {
		spec.MaxCohort = 4
	}
	if ops.Serial == nil {
		ops.Serial = inKernelV41SerialStep
	}
	if ops.Wait == nil {
		ops.Wait = inKernelV41BusyWait
	}
	return &InKernelDecodeCoordinator{
		spec:  spec,
		ops:   ops,
		share: NewInKernelDecodeSharePolicy(spec.DecodeShare, spec.PromptRowBudget),
	}
}

func (c *InKernelDecodeCoordinator) Spec() InKernelDecodeCoordinatorSpec {
	return c.spec
}

func (c *InKernelDecodeCoordinator) SharePolicy() *InKernelDecodeSharePolicy {
	return &c.share
}

func (c *InKernelDecodeCoordinator) RunLanes(ctx context.Context, lanes []*decodeLane) (InKernelDecodeReceipt, error) {
	r, err := inKernelDecodeLanesWithOpsAndLimit(ctx, lanes, c.spec.MaxCohort, inKernelV41DecodeOps{
		batch:  c.ops.Batch,
		serial: c.ops.Serial,
		wait:   c.ops.Wait,
	})
	return InKernelDecodeReceipt{SharedPanels: r.sharedPanels, SharedRows: r.sharedRows}, err
}

func inKernelDecodeV41LanesWithOps(ctx context.Context, lanes []*decodeLane, ops inKernelV41DecodeOps) (receipt inKernelV41DecodeReceipt, terminal error) {
	return inKernelDecodeLanesWithOpsAndLimit(ctx, lanes, 4, ops)
}

type inKernelV41BatchDriver struct {
	maxCohort int
	ops       inKernelV41DecodeOps
	lifecycle *inKernelV41Lifecycle
	pending   []*inKernelV41Pending
	seen      map[*model.Session]bool
	nextID    uint64
}

func (d *inKernelV41BatchDriver) notifyMembership() {
	if d.lifecycle == nil || d.lifecycle.membership == nil {
		return
	}
	active := make([]*decodeLane, len(d.pending))
	for index, item := range d.pending {
		active[index] = item.lane
	}
	d.lifecycle.membership(active)
}

func (d *inKernelV41BatchDriver) appendLanes(candidates []*decodeLane) error {
	if len(d.pending)+len(candidates) > d.maxCohort {
		return fmt.Errorf("agent: invalid V4.1 decode driver admission")
	}
	if d.nextID == 0 || uint64(len(candidates)) > ^uint64(0)-d.nextID+1 {
		return fmt.Errorf("agent: exhausted V4.1 decode lane IDs")
	}
	candidateSessions := make(map[*model.Session]bool, len(candidates))
	for _, lane := range candidates {
		if lane == nil || lane.s == nil || d.seen[lane.s] || candidateSessions[lane.s] {
			return fmt.Errorf("agent: nil or aliased V4.1 decode lane")
		}
		candidateSessions[lane.s] = true
	}
	for _, lane := range candidates {
		d.seen[lane.s] = true
		d.pending = append(d.pending, &inKernelV41Pending{lane: lane, id: d.nextID})
		d.nextID++
	}
	d.notifyMembership()
	return nil
}

func (d *inKernelV41BatchDriver) failPending(err error) {
	for _, p := range d.pending {
		if p.pending {
			p.lane.err, p.lane.done, p.pending = err, true, false
		}
	}
}

func (d *inKernelV41BatchDriver) retireFinished() error {
	retired := make([]*decodeLane, 0, len(d.pending))
	kept := d.pending[:0]
	for _, item := range d.pending {
		if item.lane.done {
			retired = append(retired, item.lane)
			delete(d.seen, item.lane.s)
			continue
		}
		kept = append(kept, item)
	}
	keptLength := len(kept)
	for index := keptLength; index < len(d.pending); index++ {
		d.pending[index] = nil
	}
	d.pending = d.pending[:keptLength]
	if len(retired) == 0 || d.lifecycle == nil || d.lifecycle.retire == nil {
		return nil
	}
	return d.lifecycle.retire(retired)
}

func (d *inKernelV41BatchDriver) advance(ctx context.Context) {
	for _, item := range d.pending {
		laneCtx := inKernelV41LaneContext(ctx, item.lane)
		if err := laneCtx.Err(); err != nil {
			item.lane.err, item.lane.done, item.pending = err, true, false
		} else if !item.pending && !item.lane.done && item.lane.gen < item.lane.maxNew {
			item.token, item.pending = item.lane.decodeOne(laneCtx)
		}
	}
}

func (d *inKernelV41BatchDriver) runSerialFallback(input []model.V41BatchLane, byID map[uint64]*inKernelV41Pending, traceNow func() time.Time) (bool, error) {
	committed := 0
	var terminal error
	for _, lane := range input {
		p := byID[lane.ID]
		if err := lane.Context.Err(); err != nil {
			p.lane.err, p.lane.done, p.pending = err, true, false
			continue
		}
		var traceStart time.Time
		if traceNow != nil {
			traceStart = traceNow()
		}
		started := time.Now()
		logits, err := d.ops.serial(p.lane.s, p.token)
		elapsed := time.Since(started)
		var traceDuration time.Duration
		if traceNow != nil {
			traceDuration = traceNow().Sub(traceStart)
		}
		if err != nil {
			p.lane.err, p.lane.done, p.pending = err, true, false
			terminal = err
			continue
		}
		row := model.V41BatchLaneResult{ID: p.id, Logits: logits, Committed: true}
		inKernelV41ApplyRow(p, row, nil, NativeForwardSessionStep, 1, traceDuration)
		committed++
		enginestep.Default.ObserveDecodeStep(enginestep.PathSerial, 1, elapsed)
	}
	return committed > 0, terminal
}

func inKernelDecodeLanesWithOpsAndLimit(ctx context.Context, lanes []*decodeLane, maxCohort int, ops inKernelV41DecodeOps) (receipt inKernelV41DecodeReceipt, terminal error) {
	if len(lanes) == 0 {
		return receipt, nil
	}
	if maxCohort <= 0 {
		maxCohort = 4
	}
	if len(lanes) > maxCohort || ops.batch == nil || ops.serial == nil || ops.wait == nil {
		return receipt, fmt.Errorf("agent: invalid V4.1 decode driver admission")
	}
	lifecycle, _ := ctx.Value(inKernelV41LifecycleContextKey{}).(*inKernelV41Lifecycle)
	d := &inKernelV41BatchDriver{
		maxCohort: maxCohort,
		ops:       ops,
		lifecycle: lifecycle,
		pending:   make([]*inKernelV41Pending, 0, maxCohort),
		seen:      make(map[*model.Session]bool, maxCohort),
		nextID:    1,
	}
	if err := d.appendLanes(lanes); err != nil {
		return receipt, err
	}
	admitAtBoundary := false
	for {
		d.advance(ctx)
		if err := d.retireFinished(); err != nil {
			return receipt, err
		}
		if admitAtBoundary && lifecycle != nil && lifecycle.admit != nil && len(d.pending) < maxCohort {
			admitAtBoundary = false
			admitted, err := lifecycle.admit(maxCohort - len(d.pending))
			if err != nil {
				return receipt, err
			}
			if err := d.appendLanes(admitted); err != nil {
				d.failPending(err)
				return receipt, err
			}
			d.advance(ctx)
			if err := d.retireFinished(); err != nil {
				return receipt, err
			}
		}
		input := make([]model.V41BatchLane, 0, len(d.pending))
		byID := make(map[uint64]*inKernelV41Pending, len(d.pending))
		for _, item := range d.pending {
			if item.pending {
				laneCtx := inKernelV41LaneContext(ctx, item.lane)
				input = append(input, model.V41BatchLane{ID: item.id, Context: laneCtx, Session: item.lane.s, Token: item.token})
				byID[item.id] = item
			}
		}
		if len(input) == 0 {
			return receipt, terminal
		}
		traceNow := firstBatchTraceNow(input, byID)
		var traceStart time.Time
		if traceNow != nil {
			traceStart = traceNow()
		}
		started := time.Now()
		out, batchErr := ops.batch(input)
		elapsed := time.Since(started)
		var traceDuration time.Duration
		if traceNow != nil {
			traceDuration = traceNow().Sub(traceStart)
		}
		if err := inKernelV41ValidateResult(input, out); err != nil {
			d.failPending(err)
			return receipt, err
		}
		if !out.Selected && (errors.Is(batchErr, model.ErrV41BatchBusy) || errors.Is(batchErr, model.ErrV41BatchUnavailable)) {
			for _, row := range out.Lanes {
				if row.Err != nil {
					d.failPending(batchErr)
					return receipt, batchErr
				}
			}
			if errors.Is(batchErr, model.ErrV41BatchBusy) {
				waitStart := time.Now()
				err := ops.wait(ctx)
				enginestep.Default.ObservePhase(enginestep.PhaseDeviceWait, time.Since(waitStart))
				if err != nil {
					d.failPending(err)
					return receipt, err
				}
				continue
			}
			var serialErr error
			admitAtBoundary, serialErr = d.runSerialFallback(input, byID, traceNow)
			if serialErr != nil {
				terminal = serialErr
			}
			continue
		}
		if batchErr != nil {
			terminal = batchErr
		}
		receipt.sharedPanels += out.SharedHeadPanels
		receipt.sharedRows += out.SharedHeadRows
		if lifecycle != nil && lifecycle.progress != nil {
			lifecycle.progress(receipt.sharedPanels, receipt.sharedRows)
		}
		committed := 0
		for _, row := range out.Lanes {
			if row.Committed {
				committed++
			}
			inKernelV41ApplyRow(byID[row.ID], row, batchErr, NativeForwardV41BatchStep, len(input), traceDuration)
		}
		enginestep.Default.ObserveDecodeStep(enginestep.PathBatched, committed, elapsed)
		admitAtBoundary = committed > 0
	}
}

func firstBatchTraceNow(input []model.V41BatchLane, byID map[uint64]*inKernelV41Pending) func() time.Time {
	for _, lane := range input {
		if measurement := byID[lane.ID].lane.measurement; measurement != nil && measurement.traceNow != nil {
			return measurement.traceNow
		}
	}
	return nil
}

func inKernelV41ValidateResult(input []model.V41BatchLane, out model.V41BatchResult) error {
	invalid := func() error { return fmt.Errorf("agent: invalid V4.1 batch result; no replay permitted") }
	if len(out.Lanes) != len(input) || out.SharedHeadPanels < 0 || out.SharedHeadRows < 0 ||
		(!out.Selected && (out.SharedHeadPanels != 0 || out.SharedHeadRows != 0)) {
		return invalid()
	}
	ids := make(map[uint64]bool, len(input))
	for _, lane := range input {
		ids[lane.ID] = true
	}
	for _, row := range out.Lanes {
		if !ids[row.ID] || (!out.Selected && (row.Committed || len(row.Logits) != 0)) {
			return invalid()
		}
		delete(ids, row.ID)
	}
	return nil
}

func inKernelV41ApplyRow(p *inKernelV41Pending, row model.V41BatchLaneResult, batchErr error, kind string, active int, duration time.Duration) {
	ln := p.lane
	p.pending = false
	if row.Committed {
		if ln.forwarded != nil {
			ln.forwarded = append(ln.forwarded, p.token)
		}
		ln.logits = row.Logits
		if err := ln.measurement.recordForwardTiming(ln.gen, kind, active, duration); err != nil && row.Err == nil {
			row.Err = err
		}
		if len(row.Logits) == 0 && row.Err == nil {
			row.Err = fmt.Errorf("agent: committed V4.1 lane has no logits; no replay permitted")
		}
	} else if row.Err == nil {
		row.Err = model.ErrV41BatchAborted
		if batchErr == nil {
			row.Err = fmt.Errorf("agent: V4.1 lane neither committed nor failed; no replay permitted")
		}
	}
	if row.Err != nil {
		ln.err, ln.done = row.Err, true
	}
}
