package model

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strconv"
)

const v41SuffixUbatchEnv = "FAK_V41_SUFFIX_UBATCH"

const v41SuffixUbatchMaxRows = 1024

// v41SuffixUbatchProbe observes each completed ubatch's row count in tests.
var v41SuffixUbatchProbe func(rows int)

func v41SuffixUbatchMinRows() int {
	n, err := strconv.Atoi(os.Getenv(v41SuffixUbatchEnv))
	if err != nil || n <= 0 {
		return 0
	}
	return max(n, 2)
}

func (s *Session) prefillV41SuffixBatched(ids []int, wantLogits bool) ([]float32, bool) {
	minRows := v41SuffixUbatchMinRows()
	st := s.v41State()
	if minRows == 0 || len(ids) < minRows || s.M.v41EPRequested() || st.activeStepRound != nil || v41ActivationTraceEnvPath() != "" {
		return nil, false
	}
	startLen := len(st.history)
	chunks := (len(ids) + v41SuffixUbatchMaxRows - 1) / v41SuffixUbatchMaxRows
	size := (len(ids) + chunks - 1) / chunks
	var logits []float32
	for done := 0; done < len(ids); done += size {
		end := min(done+size, len(ids))
		got, err := s.v41SuffixUbatch(ids[done:end], wantLogits && end == len(ids))
		if err != nil {
			if v41SuffixFailureIsSelected(s.M, err) {
				panic(err)
			}
			return s.prefillV41Refold(st, startLen, ids, wantLogits), true
		}
		s.M.v41NoteWorkload(v41WorkloadSuffixBatch, end-done, end-done)
		logits = got
	}
	s.M.v41NoteExpertFaultToken(len(ids))
	return logits, true
}

// v41SuffixUbatch runs one ubatch inside one step-batch window.
func (s *Session) v41SuffixUbatch(ids []int, wantLogits bool) (logits []float32, err error) {
	endBatch := s.v41BeginStepBatch()
	bodyComplete := false
	defer func() {
		v41FinishStepBatch(endBatch, &err, bodyComplete)
		if err != nil {
			logits = nil
		}
	}()
	logits, err = s.v41SuffixUbatchBody(ids, wantLogits)
	bodyComplete = true
	return logits, err
}

func (s *Session) v41SuffixUbatchBody(ids []int, wantLogits bool) (logits []float32, err error) {
	m, st := s.M, s.v41State()
	txs := make([]*v41StepTransaction, 0, len(ids))
	defer func() {
		for k := len(txs) - 1; k >= 0; k-- {
			txs[k].abortAfterFailure()
		}
	}()
	base := st.history
	view := append(base[:len(base):len(base)], ids...)
	admissionReusable := false
	for k, id := range ids {
		var tx *v41StepTransaction
		var berr error
		func() {
			defer func() { st.history = base }()
			st.history = view[:len(base)+k]
			callbackFree := st.gatherOps.embeddingGatherFunc() == nil && st.mhcDevice == nil && v41ActivationTraceEnvPath() == ""
			if ledger := v41ExpertFaultLedgerOf(m, false); ledger != nil {
				ledger.mu.Lock()
				callbackFree = callbackFree && ledger.nowNanos == nil
				ledger.mu.Unlock()
			}
			if admissionReusable && callbackFree {
				tx, berr = m.beginV41StepAdmitted(id, st, &v41ProjScratch{})
			} else {
				tx, berr = m.beginV41Step(id, st, &v41ProjScratch{})
			}
			admissionReusable = callbackFree && berr == nil
		}()
		if berr != nil {
			return nil, berr
		}
		txs = append(txs, tx)
	}
	if err = s.v41RunSuffixLayers(context.Background(), txs); err != nil {
		return nil, err
	}
	if v41SuffixUbatchProbe != nil {
		v41SuffixUbatchProbe(len(txs))
	}
	for k, tx := range txs {
		if wantLogits && k == len(txs)-1 {
			logits, err = tx.finalize()
		} else {
			err = tx.finalizeNoLogits()
		}
		if err != nil {
			return nil, err
		}
	}
	return logits, nil
}

func (m *Model) v41SuffixUbatchRouted(l int, works []*v41LayerStepWork, st *v41ForwardState, scratch *v41ProjScratch) ([][]float32, error) {
	inputs := make([][]float32, len(works))
	picks := make([][]routePick, len(works))
	for k, w := range works {
		if w == nil || w.layer != l || w.full != works[0].full {
			return nil, v41StageErr(v41StageMoE, l, fmt.Errorf("%w: suffix ubatch layer continuations disagree", ErrV41ForwardStage))
		}
		inputs[k], picks[k] = w.input, w.picks
	}
	scratch.v41LayerCacheReset()
	scratch.v41SizeExpertLayerBudget(m)
	routed := make([][]float32, len(works))
	if err := m.v41ContractRoutedGrouped(l, inputs, picks, scratch, m.Cfg, routed, st); err != nil {
		return nil, err
	}
	return routed, nil
}

func (s *Session) v41RunSuffixLayers(ctx context.Context, txs []*v41StepTransaction) (err error) {
	m, st := s.M, s.v41State()
	scratch := &v41ProjScratch{}
	scratch.bindLayerSessionBindings(st)
	defer scratch.clearLayerSessionBindings()
	works := make([]*v41LayerStepWork, len(txs))
	for l := 0; l < m.Cfg.NumLayers; l++ {
		if err = ctx.Err(); err != nil {
			return err
		}
		for k, tx := range txs {
			if err = ctx.Err(); err != nil {
				return err
			}
			if err = tx.prepareLayer(); err != nil {
				return err
			}
			if err = tx.publishPendingKV(); err != nil {
				return err
			}
			works[k] = tx.pendingLayer
		}
		routed, rerr := m.v41SuffixUbatchRouted(l, works, st, scratch)
		if rerr == nil && len(txs) > 0 && txs[0].roundEntry != nil && txs[0].roundEntry.round.panel {
			txs[0].roundEntry.round.panelWork.LayerPanels++
		}
		if rerr != nil {
			return rerr
		}
		for k, tx := range txs {
			if err = tx.finishLayer(routed[k]); err != nil {
				return err
			}
		}
	}
	return nil
}

func (s *Session) parallelVerifyV41Panel(ctx context.Context, round *v41StepRound, ids []int) (rows [][]float32, err error) {
	s.M.v41SetExpertFaultPhase(V41PhaseDecode)
	defer s.M.v41SetExpertFaultPhase(V41PhaseUnknown)
	s.v41IndexerScoreRecovering(func() []float32 {
		callbackComplete := false
		defer func() {
			if !callbackComplete {
				primary := recover()
				if primary != nil {
					defer func() { _ = recover(); panic(primary) }()
				}
				_ = round.abort()
			}
		}()
		txs, cause := round.beginPanel(ids)
		if cause != nil {
			err = cause
			return nil
		}
		err = func() (cause error) {
			endBatch := s.v41BeginStepBatch()
			complete := false
			defer func() { v41FinishStepBatch(endBatch, &cause, complete) }()
			cause = s.v41RunSuffixLayers(ctx, txs)
			complete = true
			return cause
		}()
		if err == nil {
			rows, err = s.M.v41FinishVerificationHeads(ctx, s, txs)
		}
		callbackComplete = true
		return nil
	})
	if err != nil {
		var selected *V41IndexerScoreOperationError
		if errors.As(err, &selected) {
			s.v41IndexerScoreRecovering(func() []float32 {
				func() { defer round.abort(); panic(err) }()
				return nil
			})
		}
		return nil, err
	}
	s.M.v41NoteWorkload(v41WorkloadDecode, len(ids), len(ids))
	s.M.v41NoteExpertFaultToken(len(ids))
	return rows, nil
}
