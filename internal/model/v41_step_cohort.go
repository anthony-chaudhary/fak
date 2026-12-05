package model

import (
	"context"
	"errors"
	"fmt"
	"os"
	"reflect"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

var errV41StepCohortDeclined = errors.New("model: incompatible V4.1 step cohort")

type v41StepCohortLane struct {
	session *Session
	id      int
	ctx     context.Context
}

type v41StepCohortResult struct {
	logits []float32
	stats  v41StepStats
	err    error
}

type v41StepCohortReceipt struct {
	faultLane                int
	sharedPanels, sharedRows int
	windowDeclined           bool
}

func (r *v41StepCohortReceipt) atLane(lane int) {
	if r != nil {
		r.faultLane = lane
	}
}

func (m *Model) forwardV41StepCohort(owner *sync.Mutex, lanes []v41StepCohortLane) (results []v41StepCohortResult, err error) {
	return m.forwardV41StepCohortWithHead(owner, lanes, false)
}

func (m *Model) forwardV41StepCohortSharedHead(owner *sync.Mutex, lanes []v41StepCohortLane) ([]v41StepCohortResult, error) {
	return m.forwardV41StepCohortWithHead(owner, lanes, true)
}

func (m *Model) forwardV41StepCohortWithHead(owner *sync.Mutex, lanes []v41StepCohortLane, sharedHead bool) (results []v41StepCohortResult, err error) {
	if owner == nil {
		return nil, fmt.Errorf("%w: missing device owner", errV41StepCohortDeclined)
	}
	if !owner.TryLock() {
		return nil, fmt.Errorf("%w: device owner is already held", errV41StepCohortDeclined)
	}
	scope := &backendExecutionScope{owner: owner, live: true}
	defer scope.finishError(&err)
	if err := m.v41StepCohortAdmit(lanes); err != nil {
		return nil, err
	}
	if sharedHead {
		if err := m.v41SharedHeadAdmit(lanes); err != nil {
			return nil, err
		}
	}
	for _, lane := range lanes {
		if domain := backendExecutionOwner(lane.session.Backend); domain != nil && domain != owner {
			return nil, fmt.Errorf("%w: caller does not own the backend recording domain", errV41StepCohortDeclined)
		}
	}
	for _, lane := range lanes {
		scope.bind(lane.session)
	}
	results = make([]v41StepCohortResult, len(lanes))
	receipt := &v41StepCohortReceipt{faultLane: -1}
	err = m.forwardV41StepCohortOwned(scope, lanes, sharedHead, results, receipt)
	if receipt.windowDeclined {
		return nil, err
	}
	return results, err
}

func (m *Model) forwardV41StepCohortOwned(scope *backendExecutionScope, lanes []v41StepCohortLane, sharedHead bool, results []v41StepCohortResult, receipt *v41StepCohortReceipt) (err error) {
	if scope == nil || !scope.live || len(results) != len(lanes) {
		panic("model: invalid owned V4.1 cohort scope")
	}
	for _, lane := range lanes {
		if lane.session.backendExecutionScope != scope {
			panic("model: V4.1 cohort session is not bound to its owner")
		}
	}
	txs := make([]*v41StepTransaction, len(lanes))
	scratch := make([]v41ProjScratch, len(lanes))
	complete := false
	defer func() { v41AbortStepCohort(txs, results, &err, complete) }()
	err = func() (err error) {

		cancelled := func(lane int) bool {
			receipt.atLane(lane)
			if ctx := lanes[lane].ctx; ctx != nil && ctx.Err() != nil {
				results[lane].err = ctx.Err()
				if txs[lane] != nil {
					txs[lane].abort()
				}
				return true
			}
			return false
		}
		active := 0
		for lane := range lanes {
			if !cancelled(lane) {
				active++
			}
		}
		if active == 0 {
			return nil
		}

		var end func() error
		receipt.atLane(-1)
		if backend, ok := lanes[0].session.Backend.(compute.V41StepBatchBackend); ok && os.Getenv(v41StepBatchEnv) != "0" {
			if !backend.BeginV41StepBatch() {
				if receipt != nil {
					receipt.windowDeclined = true
				}
				return fmt.Errorf("%w: backend recording window is unavailable", errV41StepCohortDeclined)
			}
			end = backend.EndV41StepBatch
		}
		finish := func() error {
			if end == nil {
				return nil
			}
			closeWindow := end
			end = nil
			if err := closeWindow(); err != nil {
				return &v41StepBatchError{err: err}
			}
			return nil
		}
		windowComplete := false
		defer func() { v41FinishStepCohort(finish, &err, windowComplete) }()
		err = func() error {

			for lane, input := range lanes {
				if cancelled(lane) {
					continue
				}
				txs[lane], err = m.beginV41StepAdmitted(input.id, input.session.v41State(), &scratch[lane])
				if err != nil {
					results[lane].err = err
					return err
				}
			}
			for layer := 0; layer < m.Cfg.NumLayers; layer++ {
				if m.v41LayerCohortEnabled(lanes, txs) {
					if err = m.advanceV41LayerCohort(scope, lanes, txs, results, receipt, cancelled); err != nil {
						return err
					}
					continue
				}
				for lane, tx := range txs {
					if tx == nil || tx.closed || cancelled(lane) {
						continue
					}
					if err = tx.advanceLayer(); err != nil {
						results[lane].err = err
						return err
					}
				}
			}
			receipt.atLane(-1)
			if err = finish(); err != nil {
				return err
			}
			if sharedHead {
				return m.v41FinishSharedHeads(lanes, txs, results, cancelled, receipt)
			}
			for lane, tx := range txs {
				if tx == nil || tx.closed || cancelled(lane) {
					continue
				}
				results[lane].logits, err = tx.finalize()
				if err != nil {
					results[lane].err = err
					return err
				}
			}
			return nil
		}()
		windowComplete = true
		return err
	}()
	complete = true
	return err
}

func (m *Model) v41StepCohortAdmit(lanes []v41StepCohortLane) error {
	decline := func(reason string) error { return fmt.Errorf("%w: %s", errV41StepCohortDeclined, reason) }
	if m == nil || len(lanes) < 2 || !m.Cfg.IsDeepSeekV41() {
		return decline("need at least two V4.1 sessions")
	}
	if m.v41EPRequested() || m.EPDecodeCoordinated() {
		return decline("expert-parallel sessions require coordinated scalar entrypoints")
	}
	if err := m.v41ForwardAdmitted(); err != nil {
		return err
	}
	if lanes[0].session == nil {
		return decline("nil session")
	}
	first := lanes[0].session
	if first.Backend != nil {
		v := reflect.ValueOf(first.Backend)
		if v.Kind() != reflect.Pointer || v.IsNil() {
			return decline("backend lacks a stable pointer identity")
		}
	}
	seenSessions := make(map[*Session]bool, len(lanes))
	seenStates := make(map[*v41ForwardState]bool, len(lanes))
	seenAttention := make(map[*V41AttentionState]bool, len(lanes)*(m.Cfg.NumLayers+1))
	for _, lane := range lanes {
		s := lane.session
		if s == nil || s.M != m || seenSessions[s] || s.Backend != first.Backend || s.BackendSessionClosed() {
			return decline("session, model or backend identity differs")
		}
		if s.Quant != first.Quant || s.Q4K != first.Q4K || s.KVPrecision != first.KVPrecision || s.executionPolicy != first.executionPolicy || s.DenseGPULayers != first.DenseGPULayers || s.GPULayers != first.GPULayers {
			return decline("session execution layout differs")
		}
		if lane.id < 0 || lane.id >= m.Cfg.VocabSize || !s.v41IncrementalEligible() {
			return decline("invalid token or unseeded incremental state")
		}
		st := s.v41Forward
		if seenStates[st] {
			return decline("lanes share a continuation state")
		}
		seenSessions[s], seenStates[st] = true, true
		if err := v41CandidatePoolCovers(m.Cfg, len(st.history)+1); err != nil {
			return err
		}
		if st.attn != nil {
			if seenAttention[st.attn] {
				return decline("lanes share a source registry")
			}
			seenAttention[st.attn] = true
		}
		for layer := 0; layer < m.Cfg.NumLayers; layer++ {
			state := st.layerState(layer)
			if seenAttention[state] || state.nextWindowPos != len(st.history) {
				return decline("retained layer is shared or has a stale cursor")
			}
			seenAttention[state] = true
		}
	}
	return nil
}

func v41AbortStepCohort(txs []*v41StepTransaction, results []v41StepCohortResult, err *error, complete bool) {
	failed := !complete || *err != nil
	var cleanupPanic any
	for lane, tx := range txs {
		if tx == nil {
			continue
		}
		func() {
			defer func() {
				if r := recover(); r != nil && cleanupPanic == nil {
					cleanupPanic = r
				}
			}()
			tx.abort()
		}()
		results[lane].stats = tx.stats
	}
	if !failed && cleanupPanic != nil {
		panic(cleanupPanic)
	}
}

func v41FinishStepCohort(finish func() error, err *error, complete bool) {
	if !complete {
		defer func() { _ = recover() }()
		_ = finish()
		return
	}
	if *err != nil {
		defer func() { _ = recover() }()
	}
	if closeErr := finish(); closeErr != nil {
		*err = errors.Join(*err, closeErr)
	}
}
