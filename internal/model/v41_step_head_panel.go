package model

import (
	"context"
	"errors"
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

const v41SharedHeadMaxLanes = 4

type v41SharedHeadBackend interface {
	V41SharedHeadAvailable(dtype compute.Dtype, out, in, maxRows int) bool
}

type v41SharedHeadProjector interface {
	V41SharedHeadMatMul(w, X compute.Tensor, P int) compute.Tensor
}

func v41SharedHeadProjectorFor(be compute.Backend, dtype compute.Dtype, out, in, rows int) v41SharedHeadProjector {
	p, ok := be.(v41SharedHeadProjector)
	if !ok {
		return nil
	}
	avail, ok := be.(v41SharedHeadBackend)
	if !ok || !avail.V41SharedHeadAvailable(dtype, out, in, rows) {
		return nil
	}
	return p
}

func (m *Model) v41SharedHeadAdmit(lanes []v41StepCohortLane) error {
	decline := func() error {
		return fmt.Errorf("%w: shared head dtype, layout or row-reduction capability is unsupported", errV41StepCohortDeclined)
	}
	if len(lanes) > v41SharedHeadMaxLanes {
		return decline()
	}
	_, inputOK := checkedMulInt(len(lanes), m.Cfg.HiddenSize)
	_, outputOK := checkedMulInt(len(lanes), m.Cfg.VocabSize)
	if !inputOK || !outputOK {
		return decline()
	}
	s := lanes[0].session
	dtype, supported := s.v41HeadProjectionDtype(m.headName(), m.Cfg.VocabSize, m.Cfg.HiddenSize)
	if !supported || (dtype != compute.F32 && dtype != compute.Q2_K && dtype != compute.Q5_K && dtype != compute.Q6_K) {
		return decline()
	}
	backend, ok := s.Backend.(v41SharedHeadBackend)
	if !ok || !backend.V41SharedHeadAvailable(dtype, m.Cfg.VocabSize, m.Cfg.HiddenSize, len(lanes)) {
		return decline()
	}
	return nil
}

func (m *Model) v41FinishSharedHeads(lanes []v41StepCohortLane, txs []*v41StepTransaction, results []v41StepCohortResult, cancelled func(int) bool, receipt *v41StepCohortReceipt) error {
	indices := make([]int, 0, len(lanes))
	panel := make([]float32, 0, len(lanes)*m.Cfg.HiddenSize)
	for lane, tx := range txs {
		if tx == nil || tx.closed || cancelled(lane) {
			continue
		}
		row, err := tx.prepareHead()
		if err != nil {
			results[lane].err = err
			return err
		}
		if cancelled(lane) {
			continue
		}
		indices = append(indices, lane)
		panel = append(panel, row...)
	}
	if len(indices) == 0 {
		return nil
	}
	receipt.atLane(-1)
	projected, err := m.v41ProjectSharedHead(lanes, txs, indices, panel)
	if err != nil {
		panic(err)
	}
	if receipt != nil && len(indices) > 1 {
		receipt.sharedPanels++
		receipt.sharedRows += len(indices)
	}
	for row, lane := range indices {
		if cancelled(lane) {
			continue
		}
		lo, hi := row*m.Cfg.VocabSize, (row+1)*m.Cfg.VocabSize
		var beforeCommit func() error
		if ctx := lanes[lane].ctx; ctx != nil {
			beforeCommit = ctx.Err
		}
		results[lane].logits, err = txs[lane].finishHead(projected[lo:hi:hi], beforeCommit)
		if err != nil {
			results[lane].err = err
			if ctx := lanes[lane].ctx; ctx != nil && ctx.Err() != nil && errors.Is(err, ctx.Err()) {
				continue
			}
			return err
		}
	}
	return nil
}

func (m *Model) v41ProjectSharedHead(lanes []v41StepCohortLane, txs []*v41StepTransaction, indices []int, panel []float32) (projected []float32, err error) {
	retire := func(primary any) {
		cause, ok := primary.(error)
		if !ok {
			cause = fmt.Errorf("shared head panic: %v", primary)
		}
		for _, lane := range indices {
			func() {
				defer func() { _ = recover() }()
				txs[lane].abort()
			}()
			func() {
				defer func() { _ = recover() }()
				s := lanes[lane].session
				if !s.BackendSessionClosed() {
					s.v41HeadCloseFailure("shared projection", cause)
				}
			}()
		}
	}
	defer func() {
		if primary := recover(); primary != nil {
			retire(primary)
			panic(primary)
		}
		if err != nil {
			retire(err)
		}
	}()
	project := lanes[indices[0]].session.v41DenseProjectionFunc()
	selected := func(layer int, leaf string, input []float32, out, in, rows int) ([]float32, v41DenseProjectionOutcome, error) {
		if project == nil {
			return nil, v41ProjectionError, errV41ProjectionResult
		}
		y, outcome, cause := project(layer, leaf, input, out, in, rows)
		if outcome != v41ProjectionHandled {
			if cause == nil {
				cause = errV41ProjectionResult
			}
			return nil, v41ProjectionError, cause
		}
		return y, outcome, cause
	}
	return m.v41ProjectHeadInput(panel, selected, len(indices))
}

func (m *Model) v41FinishVerificationHeads(ctx context.Context, s *Session, txs []*v41StepTransaction) ([][]float32, error) {
	rows := make([][]float32, len(txs))
	for first := 0; first < len(txs); {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		n := min(v41SharedHeadMaxLanes, len(txs)-first)
		lanes := make([]v41StepCohortLane, n)
		for i := range lanes {
			lanes[i] = v41StepCohortLane{session: s, ctx: ctx}
		}
		if n < 2 || m.v41SharedHeadAdmit(lanes) != nil {
			row, err := txs[first].finalize()
			if err != nil {
				return nil, err
			}
			s.v41State().activeStepRound.panelWork.HeadProjections++
			s.v41State().activeStepRound.panelWork.HeadRows++
			rows[first] = append([]float32(nil), row...)
			first++
			continue
		}
		panel := make([]float32, 0, n*m.Cfg.HiddenSize)
		for i := 0; i < n; i++ {
			row, err := txs[first+i].prepareHead()
			if err != nil {
				return nil, err
			}
			panel = append(panel, row...)
		}
		project := s.v41DenseProjectionFunc()
		selected := func(l int, leaf string, x []float32, out, in, count int) ([]float32, v41DenseProjectionOutcome, error) {
			if project == nil {
				return nil, v41ProjectionError, errV41ProjectionResult
			}
			y, outcome, err := project(l, leaf, x, out, in, count)
			if outcome != v41ProjectionHandled {
				if err == nil {
					err = errV41ProjectionResult
				}
				return nil, v41ProjectionError, err
			}
			return y, outcome, err
		}
		projected, err := m.v41ProjectHeadInput(panel, selected, n)
		if err == nil {
			s.v41State().activeStepRound.panelWork.HeadProjections++
			s.v41State().activeStepRound.panelWork.SharedHeadTiles++
			s.v41State().activeStepRound.panelWork.HeadRows += n
		}
		if err != nil {
			return nil, err
		}
		for i := 0; i < n; i++ {
			lo, hi := i*m.Cfg.VocabSize, (i+1)*m.Cfg.VocabSize
			row, err := txs[first+i].finishHead(projected[lo:hi:hi], ctx.Err)
			if err != nil {
				return nil, err
			}
			rows[first+i] = append([]float32(nil), row...)
		}
		first += n
	}
	return rows, nil
}
