package model

import (
	"context"
	"errors"
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

var (
	ErrV41BatchUnavailable = errors.New("model: V4.1 shared-head batch unavailable")
	ErrV41BatchBusy        = errors.New("model: V4.1 backend execution owner is busy")
	ErrV41BatchAborted     = errors.New("model: V4.1 batch peer aborted")
)

type V41BatchLane struct {
	ID      uint64
	Context context.Context
	Session *Session
	Token   int
}

type V41BatchLaneResult struct {
	ID        uint64
	Logits    []float32
	Err       error
	Committed bool
}

type V41BatchResult struct {
	Lanes            []V41BatchLaneResult
	Selected         bool
	SharedHeadPanels int
	SharedHeadRows   int
}

func (m *Model) StepV41Batch(input []V41BatchLane) (out V41BatchResult, err error) {
	out.Lanes = make([]V41BatchLaneResult, len(input))
	lanes := make([]v41StepCohortLane, len(input))
	seenIDs := make(map[uint64]bool, len(input))
	seenSessions := make(map[*Session]bool, len(input))
	for i, lane := range input {
		out.Lanes[i].ID = lane.ID
		lanes[i] = v41StepCohortLane{session: lane.Session, id: lane.Token, ctx: lane.Context}
	}
	if m == nil || !m.Cfg.IsDeepSeekV41() || len(input) < 2 || len(input) > v41SharedHeadMaxLanes {
		return out, fmt.Errorf("%w: need two to four V4.1 sessions", ErrV41BatchUnavailable)
	}
	for _, lane := range input {
		if lane.Session == nil || lane.Session.M != m || seenIDs[lane.ID] || seenSessions[lane.Session] || lane.Token < 0 || lane.Token >= m.Cfg.VocabSize {
			return out, fmt.Errorf("%w: invalid or aliased lane", ErrV41BatchUnavailable)
		}
		seenIDs[lane.ID], seenSessions[lane.Session] = true, true
	}
	owner := backendExecutionOwner(input[0].Session.Backend)
	if owner == nil {
		return out, fmt.Errorf("%w: backend has no execution owner", ErrV41BatchUnavailable)
	}
	for _, lane := range input[1:] {
		if backendExecutionOwner(lane.Session.Backend) != owner {
			return out, fmt.Errorf("%w: backend recording domains differ", ErrV41BatchUnavailable)
		}
	}
	if !owner.TryLock() {
		return out, ErrV41BatchBusy
	}
	scope := &backendExecutionScope{owner: owner, live: true}
	complete := false
	defer func() {
		successful := complete && err == nil
		scope.finishCompleted(&successful)
	}()
	out, err = func() (V41BatchResult, error) {
		if cause := m.v41StepCohortAdmit(lanes); cause != nil {
			return out, fmt.Errorf("%w: %w", ErrV41BatchUnavailable, cause)
		}
		if cause := m.v41SharedHeadAdmit(lanes); cause != nil {
			return out, fmt.Errorf("%w: %w", ErrV41BatchUnavailable, cause)
		}
		active := 0
		for i, lane := range input {
			if lane.Context != nil && lane.Context.Err() != nil {
				out.Lanes[i].Err = lane.Context.Err()
			} else {
				active++
			}
		}
		if active == 0 {
			return out, nil
		}
		for _, lane := range input {
			scope.bind(lane.Session)
		}
		out.Selected = true
		results := make([]v41StepCohortResult, len(input))
		receipt := &v41StepCohortReceipt{faultLane: -1}
		err = m.stepV41BatchOwned(scope, lanes, results, receipt)
		out.SharedHeadPanels, out.SharedHeadRows = receipt.sharedPanels, receipt.sharedRows
		for i, result := range results {
			lane := &out.Lanes[i]
			lane.Logits, lane.Committed, lane.Err = result.logits, result.stats.Committed, result.err
			if lane.Err == nil && !lane.Committed && err != nil {
				lane.Err = ErrV41BatchAborted
			}
		}
		return out, err
	}()
	complete = true
	return out, err
}

func (m *Model) stepV41BatchOwned(scope *backendExecutionScope, lanes []v41StepCohortLane, results []v41StepCohortResult, receipt *v41StepCohortReceipt) (err error) {
	keepAlive := make([]func(), 0, len(lanes))
	complete := false
	defer func() { v41BatchEndKeepAlive(&keepAlive, &err, complete) }()
	guarded := make([]bool, len(lanes))
	var primary any
	bodyComplete := false
	func() {
		defer func() { primary = recover() }()
		err = func() (err error) {
			for i, lane := range lanes {
				receipt.atLane(i)
				if lane.ctx != nil && lane.ctx.Err() != nil {
					results[i].err = lane.ctx.Err()
					continue
				}
				s := lane.session
				if cause := s.refuseUnimplementedV4FlashAttention(); cause != nil {
					return cause
				}
				keepAlive = append(keepAlive, s.BeginGPUKeepAlive())
				s.validateDeviceOnlyExecution("decode")
				s.ensureOpenBackendSession()
				guarded[i] = true
				if cause := m.v41ForwardAdmitted(); cause != nil {
					return cause
				}
			}
			m.v41SetExpertFaultPhase(V41PhaseDecode)
			defer func() {
				defer m.v41SetExpertFaultPhase(V41PhaseUnknown)
				for _, result := range results {
					if result.stats.Committed {
						// A committed lane remains observed work even if cleanup later fails.
						m.v41NoteWorkload(v41WorkloadCohort, 1, 1)
						m.v41NoteExpertFaultToken(1)
						if v41IncrementalStepProbe != nil {
							v41IncrementalStepProbe()
						}
					}
				}
			}()
			return m.forwardV41StepCohortOwned(scope, lanes, true, results, receipt)
		}()
		bodyComplete = true
	}()
	present := !bodyComplete
	lane := receipt.faultLane
	var selectedScore *V41IndexerScoreOperationError
	if !present && errors.As(err, &selectedScore) {
		primary, present = err, true
	}
	if present {
		if primary != nil && lane >= 0 && lane < len(lanes) && guarded[lane] {
			primary = v41BatchIndexerGuard(lanes[lane].session, primary)
		}
		cause, ok := primary.(error)
		if !ok || !v41BatchSelectedError(cause) {
			panic(primary)
		}
		err = cause
	}
	if err != nil && lane >= 0 && lane < len(results) {
		results[lane].err = err
	}
	complete = true
	return err
}

func v41BatchIndexerGuard(s *Session, primary any) (out any) {
	defer func() { out = recover() }()
	defer s.v41IndexerScoreGuard()
	panic(primary)
}

// Keep all scopes balanced without replacing an earlier operation failure.
func v41BatchEndKeepAlive(ends *[]func(), err *error, complete bool) {
	failed := !complete || *err != nil
	pending := *ends
	*ends = nil
	var cleanup any
	present := false
	for i := len(pending) - 1; i >= 0; i-- {
		func() {
			returned := false
			defer func() {
				value := recover()
				if !returned && !present {
					cleanup, present = value, true
				}
			}()
			pending[i]()
			returned = true
		}()
	}
	if present && !failed {
		panic(cleanup)
	}
}

func v41BatchSelectedError(err error) bool {
	var backend *BackendForwardOperationError
	var device *compute.BackendError
	var batch *v41StepBatchError
	var expert *V41ExpertOperationError
	var projection *V41ProjectionOperationError
	var rope *V41TailRoPEOperationError
	var attention *V41SharedAttentionOperationError
	var score *V41IndexerScoreOperationError
	var mhc *V41MHCOperationError
	return errors.As(err, &backend) || errors.As(err, &device) || errors.As(err, &batch) ||
		errors.As(err, &expert) || errors.As(err, &projection) || errors.As(err, &rope) ||
		errors.As(err, &attention) || errors.As(err, &score) || errors.As(err, &mhc) ||
		errors.Is(err, ErrV41BF16BoundaryOperation) || errors.Is(err, ErrV41LogitScaleOperation) ||
		errors.Is(err, ErrV41IndexWeightScaleOperation) || errors.Is(err, ErrV41QueryPrefixOperation)
}
