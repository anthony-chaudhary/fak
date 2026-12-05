package model

import (
	"errors"
	"os"
	"strconv"
)

func (s *Session) prefillV41(ids []int) []float32 {
	return s.prefillV41WithLogits(ids, true)
}

func (s *Session) prefillV41WithLogits(ids []int, wantLogits bool) []float32 {
	s.ensureOpenBackendSession()
	return s.v41IndexerScoreRecovering(func() []float32 {
		if err := s.M.v41ForwardAdmitted(); err != nil {
			panic(err)
		}
		if err := s.M.v41PrefillFirstTokenAdmitted(len(ids)); err != nil {
			panic(err)
		}
		s.M.v41SetExpertFaultPhase(V41PhasePrefill)
		defer s.M.v41SetExpertFaultPhase(V41PhaseUnknown)
		if s.v41IncrementalEligible() && len(s.v41Forward.history) > 0 {
			if st := s.v41State(); st.activeStepRound == nil && !s.M.v41EPRequested() && v41ActivationTraceEnvPath() == "" && v41SuffixRefoldEligible(len(st.history), len(ids)) {
				return s.prefillV41Refold(st, len(st.history), ids, wantLogits)
			}
			if logits, ok := s.prefillV41SuffixBatched(ids, wantLogits); ok {
				return logits
			}
			return s.prefillV41Suffix(ids, wantLogits)
		}
		priorRows := len(s.v41State().history)
		var act *Activations
		var err error
		func() {
			endBatch := s.v41BeginStepBatch()
			bodyComplete := false
			defer func() {
				v41FinishStepBatch(endBatch, &err, bodyComplete)
				if err != nil {
					act = nil
				}
			}()
			act, err = s.M.forwardV41WithHeadMode(ids, s.v41State(), true, wantLogits)
			bodyComplete = true
		}()
		if err != nil {
			panic(err)
		}
		route := v41WorkloadCold
		if priorRows > 0 {
			route = v41WorkloadSuffixRefold
		}
		s.M.v41NoteWorkload(route, len(s.v41State().history), len(ids))
		s.M.v41NoteExpertFaultToken(len(ids))
		return lastLogits(act)
	})
}

const v41SuffixRefoldMaxHistoryEnv = "FAK_V41_SUFFIX_REFOLD_MAX_HISTORY"

const v41SuffixRefoldMinRows = v41ProjPanelRowChunk

func v41SuffixRefoldEligible(historyLen, suffixLen int) bool {
	if historyLen <= 0 || suffixLen < v41SuffixRefoldMinRows {
		return false
	}
	maxHistory, err := strconv.Atoi(os.Getenv(v41SuffixRefoldMaxHistoryEnv))
	return err == nil && historyLen <= maxHistory
}

var v41PrefillStepProbe func()

func (s *Session) prefillV41Suffix(ids []int, wantLogits bool) []float32 {
	st := s.v41State()
	startLen := len(st.history)
	scratch := &v41ProjScratch{}
	var logits []float32
	for i, id := range ids {
		var got []float32
		var err error
		func() {
			endBatch := s.v41BeginStepBatch()
			bodyComplete := false
			defer func() {
				v41FinishStepBatch(endBatch, &err, bodyComplete)
				if err != nil {
					got = nil
				}
			}()
			got, _, err = s.M.forwardV41StepCore(id, st, scratch, false, wantLogits && i == len(ids)-1)
			bodyComplete = true
		}()
		if err != nil {
			if v41SuffixFailureIsSelected(s.M, err) {
				panic(err)
			}
			return s.prefillV41Refold(st, startLen, ids, wantLogits)
		}
		s.M.v41NoteWorkload(v41WorkloadSuffixSerial, 1, 1)
		if v41PrefillStepProbe != nil {
			v41PrefillStepProbe()
		}
		if i == len(ids)-1 {
			logits = got
		}
	}
	s.M.v41NoteExpertFaultToken(len(ids))
	return logits
}

func v41SuffixFailureIsSelected(m *Model, err error) bool {
	var closedBackend *BackendForwardOperationError
	var selectedExpert *V41ExpertOperationError
	var batchErr *v41StepBatchError
	var selectedRoPE *V41TailRoPEOperationError
	var selectedAttention *V41SharedAttentionOperationError
	var selectedScore *V41IndexerScoreOperationError
	var selectedMHC *V41MHCOperationError
	return errors.As(err, &closedBackend) || errors.As(err, &selectedExpert) || errors.As(err, &batchErr) || errors.As(err, &selectedRoPE) || errors.As(err, &selectedAttention) || errors.As(err, &selectedScore) || errors.As(err, &selectedMHC) || errors.Is(err, ErrV41BF16BoundaryOperation) || errors.Is(err, ErrV41LogitScaleOperation) || errors.Is(err, ErrV41IndexWeightScaleOperation) || errors.Is(err, ErrV41QueryPrefixOperation) || m.v41EPRequested() || errors.Is(err, ErrV41ExpertParallel) || !errors.Is(err, ErrV41ForwardStage)
}

func (s *Session) prefillV41Refold(st *v41ForwardState, startLen int, ids []int, wantLogits bool) []float32 {
	var act *Activations
	var ferr error
	complete := false
	defer func() {
		if complete || s.halClosed {
			return
		}
		s.halClosed = true
		if s.halFailure == nil {
			cause := ferr
			if cause == nil {
				cause = errors.New("v41 suffix refold did not complete")
			}
			failure := &BackendForwardOperationError{
				Forward: ForwardPathKind("deepseek41"), Path: "v41-suffix-refold",
				Layer: -1, Stage: "rebuild", Cause: cause,
			}
			s.halFailure = failure
			suppressBackendCleanupPanic(func() {
				defer s.closeBackendOwned()
				if s.Backend != nil {
					failure.Backend = s.Backend.Name()
				}
			})
		} else {
			suppressBackendCleanupPanic(s.closeBackendOwned)
		}
	}()
	st.history = st.history[:startLen]
	func() {
		endBatch := s.v41BeginStepBatch()
		bodyComplete := false
		defer func() {
			v41FinishStepBatch(endBatch, &ferr, bodyComplete)
			if ferr != nil {
				act = nil
			}
		}()
		act, ferr = s.M.forwardV41WithHeadMode(ids, st, true, wantLogits)
		bodyComplete = true
	}()
	if ferr != nil {
		panic(ferr)
	}
	s.M.v41NoteWorkload(v41WorkloadSuffixRefold, len(st.history), len(ids))
	s.M.v41NoteExpertFaultToken(len(ids))
	logits := lastLogits(act)
	complete = true
	return logits
}

var v41IncrementalStepProbe func()

func (s *Session) v41IncrementalEligible() bool {
	st := s.v41Forward
	if st == nil {
		return false
	}
	cfg := s.M.Cfg
	roles := s.M.v41AttentionRolesCached()
	for l := 0; l < cfg.NumLayers; l++ {
		if st.layerState(l) == nil {
			return false
		}
		plan, err := v41AttentionPlanFor(cfg, l, roles)
		if err != nil {
			return false
		}
		if plan.Role != V41AttentionRolePerLayer && plan.Ratio <= 1 && plan.KVSourceLayer < 0 {
			return false
		}
	}
	return true
}

func (s *Session) stepV41(id int) []float32 {
	s.ensureOpenBackendSession()
	return s.v41IndexerScoreRecovering(func() []float32 {
		if err := s.M.v41ForwardAdmitted(); err != nil {
			panic(err)
		}
		s.M.v41SetExpertFaultPhase(V41PhaseDecode)
		defer s.M.v41SetExpertFaultPhase(V41PhaseUnknown)
		if s.v41IncrementalEligible() {
			var logits []float32
			var err error
			func() {
				defer s.v41BeginResidentInputs()()
				endBatch := s.v41BeginStepBatch()
				bodyComplete := false
				defer func() {
					v41FinishStepBatch(endBatch, &err, bodyComplete)
					if err != nil {
						logits = nil
					}
				}()
				s.expertHostDecodeStep = true
				defer func() { s.expertHostDecodeStep = false }()
				logits, _, err = s.M.forwardV41StepAdmitted(id, s.v41State(), &v41ProjScratch{})
				bodyComplete = true
			}()
			if err == nil {
				s.M.v41NoteWorkload(v41WorkloadDecode, 1, 1)
				s.M.v41NoteExpertFaultToken(1)
				if v41IncrementalStepProbe != nil {
					v41IncrementalStepProbe()
				}
				return logits
			}
			if s.v41State().engramLookAheadContext != nil {
				panic(err)
			}
			var batchErr *v41StepBatchError
			var selectedRoPE *V41TailRoPEOperationError
			var selectedAttention *V41SharedAttentionOperationError
			var selectedScore *V41IndexerScoreOperationError
			var selectedMHC *V41MHCOperationError
			if errors.As(err, &batchErr) || errors.As(err, &selectedRoPE) || errors.As(err, &selectedAttention) || errors.As(err, &selectedScore) || errors.As(err, &selectedMHC) || errors.Is(err, ErrV41BF16BoundaryOperation) || errors.Is(err, ErrV41LogitScaleOperation) || errors.Is(err, ErrV41IndexWeightScaleOperation) || errors.Is(err, ErrV41QueryPrefixOperation) || s.M.v41EPRequested() || errors.Is(err, ErrV41ExpertParallel) || !errors.Is(err, ErrV41ForwardStage) {
				panic(err)
			}
		}
		act, err := s.M.forwardV41([]int{id}, s.v41State())
		if err != nil {
			panic(err)
		}
		s.M.v41NoteWorkload(v41WorkloadDecodeRefold, len(s.v41State().history), 1)
		s.M.v41NoteExpertFaultToken(1)
		return lastLogits(act)
	})
}

func (s *Session) v41State() *v41ForwardState {
	if s.v41Forward == nil {
		s.v41Forward = &v41ForwardState{}
	}
	if s.v41Forward.callbackOwner != s {
		s.v41Forward.expertGateUp = s.v41ExpertGateUpFunc()
		s.v41Forward.expertDown = s.v41ExpertDownFunc()
		s.v41Forward.routedExpert = s.v41RoutedExpertFunc()
		s.v41Forward.routedLayer = s.v41RoutedLayerFunc()
		s.v41Forward.routedPrefill = nil
		s.v41InstallPrefillRouted(s.v41Forward)
		s.v41Forward.bindCanonicalDense(s.v41BindDenseProjection())
		s.v41Forward.groupedOutput = s.v41BindGroupedOutput()
		s.v41Forward.engramProjection = s.v41EngramProjectionFunc()
		s.v41Forward.mhcProjection = s.v41MHCProjectionFunc()
		s.v41Forward.mhcFFNProjection = s.v41MHCProjectionFuncNamed("mhc.ffn_mixes.weight")
		s.v41Forward.headNorm = &v41FinalNormBinding{normalize: s.v41FinalNormFunc(), round: s.v41FinalNormBF16CheckedFunc()}
		s.v41Forward.bindCanonicalLogitScale(s)
		s.v41Forward.attentionNormBinding = s.v41BindAttentionNorm()
		s.v41Forward.queryPrefix = s.v41QueryPrefixFunc()
		s.v41Forward.compressorNorm = s.v41CompressorNormFunc()
		s.v41Forward.indexKeyNorm = s.v41IndexKeyNormFunc()
		s.v41Forward.bindCanonicalIndexerScore(s.v41BindIndexerScore())
		s.v41Forward.indexScoreHealth = s.v41IndexerScoreHealthFunc()
		s.v41Forward.sharedActivation = s.v41SharedActivationFunc()
		s.v41Forward.tailRoPE = s.v41TailRoPEFunc()
		s.v41Forward.bindCanonicalSharedAttention(s.v41BindSharedAttention())
		s.v41Forward.bindCanonicalRouter(s.v41BindRouterTopK())
		s.v41Forward.routedSumBinding = s.v41CanonicalRoutedSumBinding()
		s.v41Forward.sharedAdd = s.v41SharedAddFunc()
		s.v41Forward.gatherOps = s.v41DeviceGatherOpsFunc()
		s.v41Forward.expertPanel = s.v41ExpertPanelFunc()
		s.v41Forward.kvNorm = s.v41BindKVNorm()
		s.v41Forward.queryNorm = s.v41BindQueryNorm()
		s.v41Forward.ffnNorm = s.v41BindFFNNorm()
		s.v41Forward.headNorm = s.v41BindFinalNorm(s.v41Forward.headNorm)
		s.v41Forward.mhcDevice = s.v41MHCDeviceSeam()
		if s.executionPolicy == ExecutionPolicyDeviceOnly {
			s.v41BindDeviceOnlyDeclineRefusals(s.v41Forward)
		} else if s.hostPathBypass != "" {
			s.v41Forward.setDenseProjection(s.v41ObserveDenseHost(s.v41Forward.denseProjection()))
		}
		s.v41Forward.cpuMiss = s.v41CPUMissArmFor(s.v41Forward)
		s.v41Forward.exactRoutedLayer = nil
		if s.v41Forward.routedLayer == nil && s.v41Forward.cpuMiss == nil {
			s.v41Forward.exactRoutedLayer = s.v41ExactRoutedLayerFunc()
		}
		s.v41Forward.callbackOwner = s
		s.bindV41ExpertParallel(s.v41Forward)
	}
	return s.v41Forward
}
