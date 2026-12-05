package model

import (
	"context"
	"errors"
	"fmt"
	"os"
)

var ErrV41ForwardStage = errors.New("model: DeepSeek V4.1 forward stage is not implemented")

type v41ForwardStage string

const (
	v41StageEmbedding v41ForwardStage = "embedding"
	v41StageLayer     v41ForwardStage = "layer"
	v41StageMHC       v41ForwardStage = "mhc"
	v41StageAttention v41ForwardStage = "attention"
	v41StageMoE       v41ForwardStage = "moe"
	v41StageEngram    v41ForwardStage = "engram"
	v41StageFinalNorm v41ForwardStage = "final_norm"
	v41StageHead      v41ForwardStage = "head"
	v41StageCompress  v41ForwardStage = "compress"
	v41StageIndexer   v41ForwardStage = "indexer"
)

type V41ForwardError struct {
	Stage v41ForwardStage
	Layer int
	Err   error
}

func (e *V41ForwardError) Error() string {
	if e == nil {
		return "model: nil V4.1 forward error"
	}
	where := ""
	if e.Layer >= 0 {
		where = fmt.Sprintf(" layer=%d", e.Layer)
	}
	if e.Err != nil {
		return fmt.Sprintf("model: V4.1 forward stage %s%s: %v", e.Stage, where, e.Err)
	}
	return fmt.Sprintf("model: V4.1 forward stage %s%s failed", e.Stage, where)
}

func (e *V41ForwardError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Err
}

func v41StageErr(stage v41ForwardStage, layer int, err error) error {
	if err == nil {
		err = ErrV41ForwardStage
	}
	return &V41ForwardError{Stage: stage, Layer: layer, Err: err}
}

type v41ForwardState struct {
	engramLookAheadContext context.Context
	history                []int
	attn                   *V41AttentionState
	layers                 []*V41AttentionState
	candidate              *v41CandidatePublication
	forwardCoverage        *NativeForwardCoverage
	activationCapture      V41ActivationCaptureReceipt
	activeStepRound        *v41StepRound
	dsparkCapture          *v41DSparkCapture
	attentionInputRun      *v41AttentionInputRun

	indexKeyMemo  map[int][]v41IndexKeyMemoRow
	indexKeyPrior map[int][]v41IndexKeyMemoRow

	expertGateUp v41ExpertGateUpFunc

	expertDown           v41ExpertDownFunc
	projectionRoute      *v41ProjectionRouteBinding
	groupedOutput        v41GroupedOutputRoute
	engramProjection     v41EngramProjectionFunc
	mhcProjection        v41MHCProjectionFunc
	mhcFFNProjection     v41MHCProjectionFunc
	headNorm             *v41FinalNormBinding
	logitScaleBinding    *v41LogitScaleBinding
	attentionNormBinding *v41AttentionNormBinding
	queryNorm            *v41QueryNormBinding
	queryPrefix          v41QueryPrefixFunc
	kvNorm               *v41KVNormBinding
	ffnNorm              *v41FFNNormBinding
	compressorNorm       v41CompressorNormFunc
	indexKeyNorm         v41IndexKeyNormFunc
	indexerScoreBinding  *v41IndexerScoreBinding
	indexScoreHealth     v41IndexerScoreHealthFunc
	sharedActivation     v41SharedActivationFunc
	tailRoPE             v41TailRoPEFunc

	sharedAttentionBinding *v41SharedAttentionBinding

	routedSumBinding    *v41RoutedSumBinding
	sharedAdd           v41SharedAddFunc
	gatherOps           *v41DeviceGatherOps
	routedExpert        v41RoutedExpertFunc
	routedLayer         v41RoutedLayerFunc
	exactRoutedLayer    v41ExactRoutedLayerFunc
	routedPrefill       v41RoutedPrefillFunc
	expertPanel         v41ExpertPanelFunc
	cpuMiss             *v41CPUMissArm
	mhcDevice           *v41MHCDevice
	callbackOwner       *Session
	prefillRoutedSource *v41PrefillRoutedSource
	prefillRouted       *v41PrefillRoutedStats
	prefillPipe         *v41PrefillRoutedPipeline
}

func (m *Model) v41ColdIndexerRoute(st *v41ForwardState) bool {
	if st == nil || st.gatherOps.indexSelectFunc() != nil {
		return false
	}
	d41 := m.Cfg.DeepSeekV41
	if d41 == nil || !indexSourceAt(d41, d41.CandidateSourceLayerID) {
		return false
	}
	return st.indexerScoreBinding == nil || st.indexerScoreBinding.native.core == nil
}

func (st *v41ForwardState) attentionState(headDim, ratioCap int, indexHeadDim ...int) (*V41AttentionState, error) {
	if st.attn != nil {
		return st.attn, nil
	}
	state, err := NewV41AttentionState(headDim, ratioCap)
	if err != nil {
		return nil, err
	}
	if len(indexHeadDim) > 0 && indexHeadDim[0] > 0 {
		state.indexHeadDim = indexHeadDim[0]
	}
	st.attn = state
	return state, nil
}

func (st *v41ForwardState) layerState(layer int) *V41AttentionState {
	if st == nil || layer < 0 || layer >= len(st.layers) {
		return nil
	}
	return st.layers[layer]
}

func (st *v41ForwardState) setLayerState(layer, count int, state *V41AttentionState) {
	if len(st.layers) != count {
		st.layers = make([]*V41AttentionState, count)
	}
	st.layers[layer] = state
}

func (st *v41ForwardState) retainedCopyCount() int {
	if st == nil {
		return 0
	}
	total := 0
	for _, layer := range st.layers {
		if layer != nil {
			total += layer.retainedCopies
		}
	}
	return total
}

func (m *Model) forwardV41(ids []int, st *v41ForwardState) (act *Activations, err error) {
	return m.forwardV41WithHeadSelection(ids, st, false)
}

func (m *Model) forwardV41WithHeadSelection(ids []int, st *v41ForwardState, lastHeadOnly bool) (act *Activations, err error) {
	return m.forwardV41WithHeadMode(ids, st, lastHeadOnly, true)
}

func (m *Model) forwardV41WithHeadMode(ids []int, st *v41ForwardState, lastHeadOnly, wantLogits bool) (*Activations, error) {
	if st != nil && st.dsparkCapture != nil {
		return st.dsparkCapture.runCold(func() (*Activations, error) {
			return m.forwardV41WithHeadModeCore(ids, st, lastHeadOnly, wantLogits)
		})
	}
	return m.forwardV41WithHeadModeCore(ids, st, lastHeadOnly, wantLogits)
}

func (m *Model) forwardV41WithHeadModeCore(ids []int, st *v41ForwardState, lastHeadOnly, wantLogits bool) (act *Activations, err error) {
	return m.forwardV41WithHeadModeCoreYield(ids, st, lastHeadOnly, wantLogits, nil)
}

func (m *Model) forwardV41WithHeadModeCoreYield(ids []int, st *v41ForwardState, lastHeadOnly, wantLogits bool, yield func(int) bool) (act *Activations, err error) {
	if st != nil && st.activeStepRound != nil {
		return nil, errV41StepRoundState
	}
	if m.v41EPRequested() && (st == nil || st.callbackOwner == nil || st.routedLayer == nil || st.routedPrefill == nil) {
		return nil, fmt.Errorf("%w: requires the bound Session forward", ErrV41ExpertParallel)
	}
	if st != nil {
		st.forwardCoverage = nil
	}
	if err := m.v41ForwardAdmitted(); err != nil {
		return nil, err
	}
	cfg := m.Cfg
	seq := ids
	runState := st
	committed := false
	if st != nil {
		historyLen := len(st.history)
		st.history = append(st.history, ids...)
		seq = st.history
		runState = &v41ForwardState{history: seq, expertGateUp: st.expertGateUp, expertDown: st.expertDown, projectionRoute: st.projectionRoute, groupedOutput: st.groupedOutput, engramProjection: st.engramProjection, mhcProjection: st.mhcProjection, mhcFFNProjection: st.mhcFFNProjection, headNorm: st.headNorm, logitScaleBinding: st.logitScaleBinding, attentionNormBinding: st.attentionNormBinding, queryNorm: st.queryNorm, queryPrefix: st.queryPrefix, kvNorm: st.kvNorm, ffnNorm: st.ffnNorm, compressorNorm: st.compressorNorm, indexKeyNorm: st.indexKeyNorm, indexerScoreBinding: st.indexerScoreBinding, indexScoreHealth: st.indexScoreHealth, sharedActivation: st.sharedActivation, tailRoPE: st.tailRoPE, gatherOps: st.gatherOps, routedSumBinding: st.routedSumBinding, sharedAdd: st.sharedAdd, routedExpert: st.routedExpert, routedLayer: st.routedLayer, exactRoutedLayer: st.exactRoutedLayer, cpuMiss: st.cpuMiss, routedPrefill: st.routedPrefill, expertPanel: st.expertPanel, mhcDevice: st.mhcDevice, callbackOwner: st.callbackOwner, prefillRoutedSource: st.prefillRoutedSource, prefillRouted: st.prefillRouted}
		runState.copySharedAttentionFrom(st)
		inputRun := st.beginAttentionInputRun(runState)
		defer inputRun.close()
		runState.indexKeyPrior = st.indexKeyMemo
		runState.indexKeyMemo = map[int][]v41IndexKeyMemoRow{}
		defer func() {
			if !committed {
				st.history = st.history[:historyLen]
			}
		}()
		if capture := st.dsparkCapture; capture != nil {
			if err := capture.bindCold(runState); err != nil {
				return nil, err
			}
		}
	}
	if runState == nil && m.v41RoleSchedule() {
		runState = &v41ForwardState{}
	}
	if len(seq) == 0 {
		if st != nil {
			committed = true
		}
		return &Activations{}, nil
	}
	full, mhcDevice, err := m.validateV41ForwardInputs(seq, runState)
	if err != nil {
		return nil, err
	}

	stages := runState.coldStageRecorder()
	stages.enter(V41ColdStageEmbedding)
	defer stages.leave()
	x, streams, resident, err := m.initV41Streams(seq, full, cfg.HiddenSize, mhcDevice, runState.deviceGatherOps())
	if err != nil {
		return nil, err
	}
	if resident != nil {
		defer resident.free()
	}

	H, hd, nH := cfg.HiddenSize, cfg.HeadDim, cfg.NumHeads
	eps := float32(cfg.RMSNormEps)
	hcIters, hcEps := v41HCParams(cfg)
	routeCfg, err := v41RouterConfigFullGeometry(cfg)
	if err != nil {
		return nil, err
	}

	act = &Activations{Seq: len(seq)}
	if !lastHeadOnly || full && cfg.NumLayers <= 0 {
		act.Hidden = [][]float32{flatten(x)}
	}
	scratch := &v41ProjScratch{}
	if full {
		scratch.mhcCarry = newV41MHCCarry(len(seq))
		scratch.mhcCarry.device = mhcDevice
		scratch.mhcCarry.resident = resident
		if os.Getenv("FAK_MODEL_PRE_MIX_OVERLAP") == "1" {
			scratch.mhcCarry.EnablePreMixOverlap()
		}
	}
	if err := v41VerifyTwoPairFromEnv(cfg); err != nil {
		return nil, err
	}
	if finish := m.v41ActivationTraceFromEnv(seq); finish != nil {
		defer func() { err = finish(err) }()
	}
	trace := m.v41ActivationTracer(seq)
	executedLayers := 0
	defer func() {
		if derr := runState.drainPrefillRouted(); derr != nil && err == nil {
			act, err = nil, derr
		}
	}()
	for l := 0; l < cfg.NumLayers; l++ {
		if err := m.v41Layer(l, seq, x, streams, full, hd, nH, H, eps, hcIters, hcEps, routeCfg, runState, scratch, trace); err != nil {
			return nil, err
		}
		executedLayers++
		stages.enter(V41ColdStageLayerHidden)
		if err := m.retainV41LayerHidden(l, seq, x, streams, full, lastHeadOnly, H, resident, scratch, trace, act); err != nil {
			return nil, err
		}
		if yield != nil && !yield(l) {
			return nil, errV41ColdCohortStopped
		}
	}

	stages.enter(V41ColdStageHead)
	if err := m.runV41ForwardHead(seq, x, full, lastHeadOnly, wantLogits, H, runState, trace, act); err != nil {
		return nil, err
	}
	stages.leave()
	if err := m.commitV41ForwardState(st, runState, cfg, executedLayers, wantLogits); err != nil {
		return nil, err
	}
	if st != nil {
		committed = true
	}
	return act, nil
}

func (m *Model) validateV41ForwardInputs(seq []int, runState *v41ForwardState) (bool, *v41MHCDevice, error) {
	cfg := m.Cfg
	if !m.v41ColdIndexerRoute(runState) {
		if err := v41CandidatePoolCovers(cfg, len(seq)); err != nil {
			return false, nil, err
		}
	}
	for _, id := range seq {
		if id < 0 || id >= cfg.VocabSize {
			return false, nil, v41StageErr(v41StageEmbedding, -1,
				fmt.Errorf("%w: token id %d out of range [0,%d)", ErrV41ForwardStage, id, cfg.VocabSize))
		}
	}
	full, err := v41ForwardGeometry(cfg)
	if err != nil {
		return false, nil, err
	}
	var mhcDevice *v41MHCDevice
	if runState != nil {
		mhcDevice = runState.mhcDevice
	}
	if !full {
		if err := mhcDevice.refuseReduced(); err != nil {
			return false, nil, err
		}
	}
	return full, mhcDevice, nil
}

func v41HCParams(cfg Config) (int, float32) {
	hcIters := 1
	hcEps := float32(1e-6)
	if cfg.DeepSeekV41 != nil {
		if cfg.DeepSeekV41.HCSinkhornIters > 0 {
			hcIters = cfg.DeepSeekV41.HCSinkhornIters
		}
		if cfg.DeepSeekV41.HCEps > 0 {
			hcEps = float32(cfg.DeepSeekV41.HCEps)
		}
	}
	return hcIters, hcEps
}

func (m *Model) initV41Streams(seq []int, full bool, H int, mhcDevice *v41MHCDevice, gatherOps *v41DeviceGatherOps) ([][]float32, [][][]float32, *v41MHCResident, error) {
	embedded, err := m.v41EmbeddingPanelOn(seq, gatherOps)
	if err != nil {
		return nil, nil, nil, err
	}
	x := make([][]float32, len(seq))
	for t := range seq {
		x[t] = embedded[t*H : (t+1)*H : (t+1)*H]
	}
	streams := make([][][]float32, len(seq))
	var resident *v41MHCResident
	if full && mhcDevice.resident() {
		if resident, err = mhcDevice.newResident(x); err != nil {
			return nil, nil, nil, err
		}
		zero, err := resident.streamZero()
		if err != nil {
			resident.free()
			return nil, nil, nil, err
		}
		for t := range x {
			copy(x[t], zero[t])
		}
		return x, streams, resident, nil
	}
	for t := range streams {
		if full {
			streams[t], err = v41FullInitialStreamsOn(mhcDevice, x[t])
			if err != nil {
				return nil, nil, nil, err
			}
			copy(x[t], streams[t][0])
		} else {
			streams[t] = [][]float32{x[t], make([]float32, H), make([]float32, H), make([]float32, H)}
		}
	}
	return x, streams, nil, nil
}

func (m *Model) retainV41LayerHidden(l int, seq []int, x [][]float32, streams [][][]float32, full, lastHeadOnly bool, H int, resident *v41MHCResident, scratch *v41ProjScratch, trace *v41ActivationTraceState, act *Activations) error {
	if err := trace.recordLayerStreams(l, streams, resident); err != nil {
		return err
	}
	retainHidden := !lastHeadOnly || l == m.Cfg.NumLayers-1
	var hidden []float32
	if resident != nil {
		if retainHidden {
			rows, err := resident.hiddenRows(l)
			if err != nil {
				return err
			}
			hidden = make([]float32, 0, len(seq)*H)
			for _, row := range rows {
				hidden = append(hidden, row...)
			}
		} else if err := resident.checkHiddenRows(l); err != nil {
			return err
		}
	} else if full {
		if retainHidden {
			hidden = make([]float32, 0, len(seq)*H)
		}
		for t := range streams {
			row, err := v41MHCPreBF16On(scratch.mhcCarry.device, l, streams[t], scratch.mhcCarry.pre[t])
			if err != nil {
				return err
			}
			if retainHidden {
				hidden = append(hidden, row...)
			}
		}
	} else if !lastHeadOnly {
		hidden = flatten(x)
	}
	if !lastHeadOnly {
		act.Hidden = append(act.Hidden, hidden)
	} else if full && l == m.Cfg.NumLayers-1 {
		act.Hidden = [][]float32{hidden}
	}
	return nil
}

func (m *Model) runV41ForwardHead(seq []int, x [][]float32, full, lastHeadOnly, wantLogits bool, H int, runState *v41ForwardState, trace *v41ActivationTraceState, act *Activations) error {
	var headProjection v41DenseProjectionFunc
	var headNorm *v41FinalNormBinding
	var logitScale v41LogitScaleFunc
	var logitRefusal v41LogitHostRefusal
	if runState != nil {
		headProjection = runState.denseProjection()
		headNorm = runState.headNorm
		logitScale = runState.logitScale()
		logitRefusal = runState.logitHostRefusal()
	}
	headState := runState
	if trace != nil {
		headState = nil
	}
	act.Logits = make([][]float32, len(seq))
	for t := 0; t < len(seq); t++ {
		headInput := x[t]
		if full {
			headInput = act.Hidden[len(act.Hidden)-1][t*H : (t+1)*H]
		}
		if !wantLogits || (lastHeadOnly && t != len(seq)-1) {
			row, err := m.v41PrepareHeadInputBound(headInput, headNorm, headState)
			if err != nil {
				return err
			}
			if err := v41ValidateDiscardedHeadInput(row); err != nil {
				return err
			}
			continue
		}
		logits, err := m.v41HeadWithLogitScaleBound(headInput, headProjection, headNorm, headState, logitScale, logitRefusal)
		if err != nil {
			return err
		}
		act.Logits[t] = logits
	}
	return nil
}

func (m *Model) commitV41ForwardState(st, runState *v41ForwardState, cfg Config, executedLayers int, wantLogits bool) error {
	if st == nil {
		return nil
	}
	if st.dsparkCapture != nil {
		if err := st.dsparkCapture.beforeCommit(-1); err != nil {
			return err
		}
	}
	st.layers = runState.layers
	st.indexKeyMemo = runState.indexKeyMemo
	if m.v41RoleSchedule() {
		st.attn = runState.attn
	} else {
		st.attn = nil
	}
	if wantLogits {
		st.forwardCoverage = newNativeV41ForwardCoverage(cfg, executedLayers, NativeForwardLogitsSourceV41Full)
	}
	return nil
}

func newNativeV41ForwardCoverage(cfg Config, executedLayers int, source NativeForwardLogitsSource) *NativeForwardCoverage {
	return &NativeForwardCoverage{
		Schema:           NativeForwardCoverageSchemaV1,
		ModelType:        cfg.ModelType,
		ConfiguredLayers: cfg.NumLayers,
		HeadDim:          cfg.HeadDim,
		ExecutedLayers:   executedLayers,
		FullDepth:        executedLayers == cfg.NumLayers,
		Complete:         true,
		LogitsSource:     source,
	}
}
