package model

import (
	"errors"
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func (m *Model) v41LayerStep(l int, x []float32, streams [][]float32, pos int, layerState *V41AttentionState, scratch *v41ProjScratch) error {
	return m.v41LayerStepWithRegistry(l, x, streams, pos, layerState, nil, scratch)
}

func (m *Model) v41LayerStepWithRegistry(l int, x []float32, streams [][]float32, pos int, layerState, registry *V41AttentionState, scratch *v41ProjScratch) error {
	work, err := m.prepareV41LayerStepWithRegistry(l, x, streams, pos, layerState, registry, scratch)
	if err != nil {
		return err
	}
	return work.complete(nil)
}

func (m *Model) prepareV41LayerStepWithRegistry(l int, x []float32, streams [][]float32, pos int, layerState, registry *V41AttentionState, scratch *v41ProjScratch) (*v41LayerStepWork, error) {
	cfg := m.Cfg
	if scratch == nil {
		scratch = &v41ProjScratch{}
	}
	if err := v41CheckLayerStepRows(cfg, l, x, streams); err != nil {
		return nil, err
	}
	plan, err := v41AttentionPlanFor(cfg, l, m.v41AttentionRolesCached())
	if err != nil {
		return nil, err
	}
	if layerState == nil {
		return nil, v41StageErr(v41StageAttention, l,
			fmt.Errorf("%w: layer %d step requires retained decode state", ErrV41ForwardStage, l))
	}
	if plan.Role != V41AttentionRolePerLayer || plan.Ratio > 0 {
		return m.prepareV41LayerStepRole(l, plan, x, streams, pos, layerState, registry, scratch)
	}
	if pos != layerState.nextWindowPos {
		return nil, v41StageErr(v41StageAttention, l,
			fmt.Errorf("%w: layer %d step position %d is not the next retained position %d",
				ErrV41ForwardStage, l, pos, layerState.nextWindowPos))
	}
	return m.prepareV41PlainLayerStep(l, x, streams, pos, layerState, scratch)
}

func v41CheckLayerStepRows(cfg Config, l int, x []float32, streams [][]float32) error {
	if len(x) != cfg.HiddenSize {
		return v41StageErr(v41StageAttention, l,
			fmt.Errorf("%w: layer step hidden row has %d values, want %d", ErrV41ForwardStage, len(x), cfg.HiddenSize))
	}
	if len(streams) != 4 {
		return v41StageErr(v41StageMHC, l,
			fmt.Errorf("%w: layer step carries %d mHC streams, want 4", ErrV41ForwardStage, len(streams)))
	}
	for s := range streams {
		if len(streams[s]) != cfg.HiddenSize {
			return v41StageErr(v41StageMHC, l,
				fmt.Errorf("%w: layer step stream %d has %d values, want %d", ErrV41ForwardStage, s, len(streams[s]), cfg.HiddenSize))
		}
	}
	return nil
}

func (m *Model) v41LayerStepRole(l int, plan V41AttentionPlan, x []float32, streams [][]float32, pos int, layerState, registry *V41AttentionState, scratch *v41ProjScratch) error {
	work, err := m.prepareV41LayerStepRole(l, plan, x, streams, pos, layerState, registry, scratch)
	if err != nil {
		return err
	}
	return work.complete(nil)
}

func (m *Model) prepareV41LayerStepRole(l int, plan V41AttentionPlan, x []float32, streams [][]float32, pos int, layerState, registry *V41AttentionState, scratch *v41ProjScratch) (work *v41LayerStepWork, err error) {
	attention, err := m.prepareV41RoleAttention(l, plan, x, streams, pos, layerState, registry, scratch)
	if err != nil {
		return nil, err
	}
	defer func() {
		if work == nil {
			attention.close()
		}
	}()
	projected, err := attention.project(attention.input)
	if err != nil {
		return nil, v41StageErr(v41StageAttention, l, err)
	}
	return attention.resumeProjected(projected, false)
}

type v41RoleAttentionContinuation struct {
	m        *Model
	l, pos   int
	x        []float32
	streams  [][]float32
	mix      v41MHCMix
	scratch  *v41ProjScratch
	resident *v41MHCResident
	input    []float32
	project  func([]float32) ([]float32, error)
	work     *v41LayerStepWork
}

type v41RoleAttentionState uint8

const (
	v41RoleAttentionPending v41RoleAttentionState = iota
	v41RoleAttentionResuming
	v41RoleAttentionTransferred
	v41RoleAttentionClosed
)

func (a *v41RoleAttentionContinuation) close() {
	if a == nil || a.work == nil || a.work.roleAttentionState == v41RoleAttentionTransferred || a.work.roleAttentionState == v41RoleAttentionClosed {
		return
	}
	a.work.roleAttentionState = v41RoleAttentionClosed
	if a.resident != nil {
		a.resident.abort()
	}
}

func (a *v41RoleAttentionContinuation) resume(projected []float32) (*v41LayerStepWork, error) {
	return a.resumeProjected(projected, true)
}

func (a *v41RoleAttentionContinuation) resumeProjected(projected []float32, validate bool) (work *v41LayerStepWork, err error) {
	if a == nil || a.work == nil || a.work.roleAttentionState != v41RoleAttentionPending {
		return nil, fmt.Errorf("%w: role attention continuation is not pending", ErrV41ForwardStage)
	}
	a.work.roleAttentionState = v41RoleAttentionResuming
	defer func() {
		if work == nil {
			a.close()
		}
	}()
	m, l, pos, scratch := a.m, a.l, a.pos, a.scratch
	x, streams, mix, resident := a.x, a.streams, a.mix, a.resident
	if validate && len(projected) != m.Cfg.HiddenSize {
		return nil, v41StageErr(v41StageAttention, l, errV41ProjectionResult)
	}
	scratch.activationTrace.record(l, pos, v41TraceStageAttnOut, projected)
	work, err = m.prepareV41LayerStepRoleFinishInto(l, pos, x, streams, mix, projected, scratch, a.work)
	if err != nil {
		return nil, err
	}
	commitWindow := a.work.publishKV
	finish := work.finish
	work.finish = func(routed []float32) error {
		if err := finish(routed); err != nil {
			return err
		}
		return commitWindow()
	}
	work.publishKV = commitWindow
	if resident != nil {
		work.cleanup = resident.abort
	}
	a.work.roleAttentionState = v41RoleAttentionTransferred
	return work, nil
}

func (m *Model) validateV41RoleAttentionInputs(l int, x []float32, streams [][]float32, pos int, layerState, registry *V41AttentionState) (int, error) {
	cfg := m.Cfg
	if len(x) != cfg.HiddenSize {
		return 0, v41StageErr(v41StageAttention, l,
			fmt.Errorf("%w: layer role step hidden row has %d values, want %d", ErrV41ForwardStage, len(x), cfg.HiddenSize))
	}
	if len(streams) != 4 {
		return 0, v41StageErr(v41StageMHC, l,
			fmt.Errorf("%w: layer role step carries %d mHC streams, want 4", ErrV41ForwardStage, len(streams)))
	}
	for s := range streams {
		if len(streams[s]) != cfg.HiddenSize {
			return 0, v41StageErr(v41StageMHC, l,
				fmt.Errorf("%w: layer role step stream %d has %d values, want %d", ErrV41ForwardStage, s, len(streams[s]), cfg.HiddenSize))
		}
	}
	if registry == nil {
		return 0, v41StageErr(v41StageAttention, l,
			fmt.Errorf("%w: layer %d role step requires the shared source registry", ErrV41ForwardStage, l))
	}
	if pos != layerState.nextWindowPos {
		return 0, v41StageErr(v41StageAttention, l,
			fmt.Errorf("%w: layer %d role step position %d is not the next retained position %d",
				ErrV41ForwardStage, l, pos, layerState.nextWindowPos))
	}
	if pos < 0 || pos == int(^uint(0)>>1) || layerState.windowSize <= 0 ||
		len(layerState.window) != layerState.windowSize || layerState.headDim != cfg.HeadDim ||
		layerState.retainedWindowRows < 0 || layerState.retainedWindowRows > min(pos, layerState.windowSize) ||
		len(layerState.window[pos%layerState.windowSize]) != cfg.HeadDim {
		return 0, v41StageErr(v41StageAttention, l, fmt.Errorf("%w: role window state has invalid geometry", ErrV41ForwardStage))
	}
	windowStart := 0
	if window := cfg.windowForLayer(l); window > 0 {
		windowStart = max(0, pos-window+1)
	}
	if windowStart < pos-layerState.retainedWindowRows {
		return 0, v41StageErr(v41StageAttention, l, fmt.Errorf("%w: role window is not fully retained", ErrV41ForwardStage))
	}
	full, err := v41ForwardGeometry(cfg)
	if err != nil {
		return 0, err
	}
	if !full {
		return 0, v41StageErr(v41StageAttention, l,
			fmt.Errorf("%w: layer %d role step requires the full V4.1 geometry", ErrV41ForwardStage, l))
	}
	return windowStart, nil
}

func (m *Model) prepareV41RoleMHCAndCollapse(l int, streams [][]float32, eps float32, mhcDevice *v41MHCDevice, resident *v41MHCResident, scratch *v41ProjScratch) (v41MHCMix, []float32, error) {
	cfg := m.Cfg
	H := cfg.HiddenSize
	mixBase := m.v41LeafTensor(l, v41LeafMHCBase)
	mixScale := m.v41LeafTensor(l, v41LeafMHCScale)
	mhcFlat, mhcTransposed, mhcOK := m.v41MHCWeightLayout(l)
	if !mhcOK {
		return v41MHCMix{}, nil, v41StageErr(v41StageMHC, l,
			fmt.Errorf("%w: mHC mix weight holds no admitted geometry", ErrV41ForwardStage))
	}
	if resident != nil {
		rows, rerr := resident.beginLayer(l, hcItersOrDefault(cfg), hcEpsOrDefault(cfg), eps)
		if rerr != nil {
			return v41MHCMix{}, nil, rerr
		}
		return v41MHCMix{}, rows[0], nil
	}
	if stagedMix, stagedCollapsed, ok := scratch.mhcCarry.takeStagedAttention(l); ok {
		return stagedMix, stagedCollapsed, nil
	}
	var input []float32
	if mhcFlat {
		width, ok := checkedMulInt(4, H)
		if !ok || len(streams) != 4 {
			return v41MHCMix{}, nil, v41StageErr(v41StageMHC, l, errV41ProjectionResult)
		}
		input = make([]float32, 0, width)
		for _, stream := range streams {
			if len(stream) != H {
				return v41MHCMix{}, nil, v41StageErr(v41StageMHC, l, errV41ProjectionResult)
			}
			input = append(input, stream...)
		}
	}
	projectMHC := m.v41MHCProjectorObserved(l, H, eps, mhcFlat, mhcTransposed, scratch, scratch.v41StepMHCObserver())
	mixes, err := projectMHC(input)
	if err != nil {
		return v41MHCMix{}, nil, err
	}
	mix, err := v41MHCSplitOnObserved(mhcDevice, l, mixes, mixScale, mixBase, 4, hcItersOrDefault(cfg), hcEpsOrDefault(cfg), scratch.v41StepMHCObserver())
	if err != nil {
		return v41MHCMix{}, nil, err
	}
	var collapsed []float32
	if mhcDevice != nil {
		collapsed, err = v41MHCPreBF16OnObserved(mhcDevice, l, streams, scratch.mhcCarry.pre[0], scratch.v41StepMHCObserver())
		if err != nil {
			return v41MHCMix{}, nil, err
		}
	} else {
		collapsed, err = v41MHCPreObserved(streams, scratch.mhcCarry.pre[0], scratch.v41StepMHCObserver())
		if err != nil {
			return v41MHCMix{}, nil, v41StageErr(v41StageMHC, l, err)
		}
	}
	return mix, collapsed, nil
}

func (m *Model) prepareV41RoleQueriesAndKV(l, pos int, collapsed []float32, eps float32, scratch *v41ProjScratch) (q, kv, qLat, collapsedOut []float32, err error) {
	cfg := m.Cfg
	H, hd, nH := cfg.HiddenSize, cfg.HeadDim, cfg.NumHeads
	prefixHandled := false
	if scratch.queryPrefix != nil {
		var nextCollapsed []float32
		nextCollapsed, qLat, prefixHandled, err = scratch.queryPrefix(l, collapsed)
		if err != nil {
			return nil, nil, nil, nil, err
		}
		if prefixHandled {
			collapsed = nextCollapsed
		}
	}
	if !prefixHandled {
		collapsed, err = m.v41AttentionInputNormWithPublications(l, collapsed, eps, scratch.attentionNormFunc(), scratch.attentionBF16Func())
		if err != nil {
			return nil, nil, nil, nil, err
		}
	}
	ropeDim := cfg.QKRopeHeadDim
	if ropeDim <= 0 || ropeDim%2 != 0 || ropeDim > hd {
		return nil, nil, nil, nil, v41StageErr(v41StageAttention, l,
			fmt.Errorf("%w: attention qk_rope_head_dim must be a positive even value <= head_dim %d, got %d", ErrV41ForwardStage, hd, ropeDim))
	}
	if !prefixHandled {
		qLat, err = m.v41ProjMatRowsWithProjection(l, "attn.wq_a.weight", collapsed, cfg.QLoraRank, H, scratch.denseProjection())
		if err != nil {
			return nil, nil, nil, nil, err
		}
		if err := m.v41QueryNormInPlaceWithPublish(l, qLat, eps, scratch.queryNorm.normFunc(), scratch.gatherOps.bf16PublishFunc()); err != nil {
			return nil, nil, nil, nil, err
		}
	}
	scratch.activationTrace.record(l, pos, v41TraceStageQLatent, qLat)
	q, err = m.v41ProjMatRowsWithProjection(l, "attn.wq_b.weight", qLat, nH*hd, cfg.QLoraRank, scratch.denseProjection())
	if err != nil {
		return nil, nil, nil, nil, err
	}
	if hd > v41KVLoraRank {
		return nil, nil, nil, nil, v41StageErr(v41StageAttention, l,
			fmt.Errorf("%w: attention head_dim %d exceeds full KV latent rank %d", ErrV41ForwardStage, hd, v41KVLoraRank))
	}
	kvFull, err := m.v41ProjMatRowsWithProjection(l, "attn.wkv.weight", collapsed, v41KVLoraRank, H, scratch.denseProjection())
	if err != nil {
		return nil, nil, nil, nil, err
	}
	kv = kvFull[:hd]
	if err := m.v41KVNormWithBinding(l, kv, eps, scratch.kvNorm, scratch.gatherOps); err != nil {
		return nil, nil, nil, nil, err
	}
	cos, sin := v41RopeTableForLayer(cfg, l, pos)
	scratch.activationTrace.record(l, pos, v41TraceStageKVLatent, kv)
	q, kv, err = v41AttentionQKRoPEWithPublish(cfg, l, q, kv, cos, sin, nH, hd, ropeDim, scratch.tailRoPE, scratch.gatherOps.bf16PublishFunc())
	if err != nil {
		return nil, nil, nil, nil, err
	}
	return q, kv, qLat, collapsed, nil
}

func (m *Model) prepareV41RoleAttention(l int, plan V41AttentionPlan, x []float32, streams [][]float32, pos int, layerState, registry *V41AttentionState, scratch *v41ProjScratch) (attention v41RoleAttentionContinuation, err error) {
	cfg := m.Cfg
	attentionContinuation := newV41SharedAttentionContinuation(m, l, pos, plan, layerState, registry, scratch)
	if scratch == nil {
		scratch = &v41ProjScratch{}
	}
	windowStart, err := m.validateV41RoleAttentionInputs(l, x, streams, pos, layerState, registry)
	if err != nil {
		return v41RoleAttentionContinuation{}, err
	}
	H, hd, nH := cfg.HiddenSize, cfg.HeadDim, cfg.NumHeads
	eps := float32(cfg.RMSNormEps)
	if err := scratch.mhcCarry.validate(l, 1); err != nil {
		return v41RoleAttentionContinuation{}, err
	}
	if err := m.v41AdmitMHC(l); err != nil {
		return v41RoleAttentionContinuation{}, err
	}
	resident := scratch.mhcCarry.resident
	if resident != nil {
		defer func() {
			if attention.work == nil {
				resident.abort()
			}
		}()
	}
	projectOutput := m.v41GroupedOutputProjector(l, nH, hd, cfg.OGroups, cfg.OLoraRank, H, scratch)

	mix, collapsed, err := m.prepareV41RoleMHCAndCollapse(l, streams, eps, scratch.mhcCarry.device, resident, scratch)
	if err != nil {
		return v41RoleAttentionContinuation{}, err
	}
	q, kv, qLat, collapsed, err := m.prepareV41RoleQueriesAndKV(l, pos, collapsed, eps, scratch)
	if err != nil {
		return v41RoleAttentionContinuation{}, err
	}
	window := make([][]float32, 0, pos-windowStart+1)
	for key := windowStart; key < pos; key++ {
		window = append(window, layerState.window[key%layerState.windowSize])
	}
	window = append(window, kv)

	var sharedKV, indexKeys [][]float32
	var sourceIdx, sourceRows []int32
	var indexView *v41IndexerKeyView
	if scratch.indexerScore() != nil && scratch.gatherOps != nil && scratch.gatherOps.indexerKeyBudgetBytes > 0 {
		indexView = &v41IndexerKeyView{owner: registry, source: plan.KVSourceLayer}
	}
	if v41OwnsCompressedRows(plan) {
		if indexView != nil {
			indexView.owner, indexView.source = layerState, l
		}
		width := v41CompressorWidth(cfg)
		normWeight := m.v41LeafTensor(l, v41LeafCompressorNorm)
		pool, perr := NewV41CompressorPool(plan.Ratio, width)
		if perr != nil {
			return v41RoleAttentionContinuation{}, v41StageErr(v41StageCompress, l, perr)
		}
		if normalize := scratch.compressorNorm; normalize != nil {
			pool.normalize = func(pooled, gain []float32, eps float32) ([]float32, error) {
				return normalize(l, pooled, gain, eps)
			}
		}
		pool.bindGatedPool(l, scratch.gatherOps.compressorPoolFunc())
		projectKV := func(in []float32) ([]float32, error) {
			return m.v41ProjMatRowsWithProjection(l, "attn.compressor.wkv.weight", in, width, H, scratch.denseProjection())
		}
		projectScore := func(in []float32) ([]float32, error) {
			return m.v41ProjMatRowsWithProjection(l, "attn.compressor.wgate.weight", in, width, H, scratch.denseProjection())
		}
		var indexPub bool
		var projectIndex func([]float32) ([]float32, error)
		if indexSourceAt(cfg.DeepSeekV41, l) {
			indexPub = true
			projectIndex = func(row []float32) ([]float32, error) {
				keys, err := m.v41IndexKeysPublished(l, [][]float32{row}, scratch.denseProjection(), scratch.indexKeyNorm, scratch.gatherOps.bf16PublishFunc())
				if err != nil {
					return nil, err
				}
				return keys[0], nil
			}
		}
		var observe func(string)
		if scratch.gatherOps != nil {
			observe = scratch.gatherOps.owner.observeHostArm
		}
		_, _, _, _, _, err = layerState.appendCompressorSourcePublicationObserved(
			l, plan.Ratio, pos, collapsed, pool, projectKV, projectScore, normWeight, eps,
			v41CompressorPublication{
				projectIndex: projectIndex,
				finalize: func(start int, latent, key []float32) error {
					return m.v41CompressedPublicationRoPEWithDevice(l, start, latent, key, scratch.gatherOps.compressedPublicationRoPEFunc())
				},
				registry: registry,
				ref:      V41AttentionStateRef{LayerID: l, Ratio: plan.Ratio, IsKVSource: plan.KVSourceLayer == l, IsIndexSource: indexPub},
				ring:     scratch.gatherOps.compressorRingStep(m, l, plan.Ratio, scratch),
			}, observe)
		if err != nil {
			return v41RoleAttentionContinuation{}, v41StageErr(v41StageCompress, l, err)
		}
		sharedKV, _ = layerState.borrowKVSourceRows(l)
		if indexPub {
			var ok bool
			indexKeys, ok = layerState.borrowIndexKeys(l)
			if len(sharedKV) != len(indexKeys) || (len(sharedKV) > 0 && !ok) {
				return v41RoleAttentionContinuation{}, v41StageErr(v41StageIndexer, l, fmt.Errorf("%w: own index history is incomplete", ErrV41ForwardStage))
			}
		}
	} else {
		sharedKV, indexKeys, err = m.v41CompressedReaderStepRows(plan, registry, pos+1)
		if err != nil {
			return v41RoleAttentionContinuation{}, err
		}
	}
	if indexSourceAt(cfg.DeepSeekV41, l) {
		sourceIdx, err = m.v41IndexRowsWithPreparedProjection(l, pos, qLat, collapsed, indexKeys, scratch.denseProjection(), scratch.indexerScoreBinding, scratch.indexScoreHealth, scratch.gatherOps, nil, nil, scratch.projectionRoute, indexView)
		if err != nil {
			return v41RoleAttentionContinuation{}, err
		}
		sourceRows, err = m.v41RoleStepNormalizeIndex(l, plan, sourceIdx, len(indexKeys))
		if err != nil {
			return v41RoleAttentionContinuation{}, err
		}
		if err := registry.PublishTopK(plan.Ratio, [][]int32{sourceRows}); err != nil {
			return v41RoleAttentionContinuation{}, err
		}
	}
	var ids []int32
	if plan.TopKWidth > 0 {
		if indexSourceAt(cfg.DeepSeekV41, l) {
			ids = sourceRows
		} else {
			ids, err = m.v41RoleStepIndex(registry, l, pos, plan, qLat, collapsed, len(sharedKV))
		}
		if err != nil {
			return v41RoleAttentionContinuation{}, err
		}
		if ids == nil {
			ids, err = m.v41RoleStepNormalizeIndex(l, plan, nil, len(sharedKV))
			if err != nil {
				return v41RoleAttentionContinuation{}, err
			}
		}
	}
	if ids == nil {
		ids = make([]int32, len(sharedKV))
		for group := range ids {
			ids[group] = int32(group)
		}
	}
	attentionOpened := m.v41NowNanos()
	o, err := v41CombinedAttentionValidated(l, pos, plan.kvGroupSize(cfg), nH, hd, q, m.v41LeafTensor(l, v41LeafAttnSink), window, sharedKV, ids, cfg.attnScale(), &v41ResidentKVView{
		owner: layerState, pos: pos, ringRows: layerState.windowSize, firstKey: windowStart,
		windowRows: len(window), compressedRows: len(sharedKV), sinkKey: m.v41LeafName(l, v41LeafAttnSink),
	}, scratch.sharedAttentionFunc(), attentionContinuation, &layerState.validatedPrefix)
	m.v41NoteAttentionContraction(attentionOpened)
	if err != nil {
		return v41RoleAttentionContinuation{}, v41StageErr(v41StageAttention, l, err)
	}
	o, err = v41RotatedOutputForProjection(cfg, l, pos, o, nH, hd, scratch.gatherOps)
	if err != nil {
		return v41RoleAttentionContinuation{}, err
	}
	windowCommitted := false
	commitWindow := func() error {
		if windowCommitted {
			return nil
		}
		copy(layerState.window[pos%layerState.windowSize], kv)
		layerState.nextWindowPos, layerState.nextCompressRow = pos+1, pos+1
		retained := min(layerState.retainedWindowRows+1, layerState.windowSize)
		if configured := cfg.windowForLayer(l); configured > 0 {
			retained = min(retained, configured)
		}
		layerState.retainedCopies += retained - layerState.retainedWindowRows
		layerState.retainedWindowRows = retained
		windowCommitted = true
		return nil
	}
	return v41RoleAttentionContinuation{
		m: m, l: l, pos: pos, x: x, streams: streams, mix: mix,
		scratch: scratch, resident: resident, input: o, project: projectOutput,
		work: &v41LayerStepWork{publishKV: commitWindow},
	}, nil
}

func (m *Model) prepareV41LayerStepRoleFinish(l, pos int, x []float32, streams [][]float32, mix v41MHCMix, attnOut []float32, scratch *v41ProjScratch) (work *v41LayerStepWork, err error) {
	return m.prepareV41LayerStepRoleFinishInto(l, pos, x, streams, mix, attnOut, scratch, nil)
}

func (m *Model) prepareV41LayerStepRoleFinishInto(l, pos int, x []float32, streams [][]float32, mix v41MHCMix, attnOut []float32, scratch *v41ProjScratch, into *v41LayerStepWork) (work *v41LayerStepWork, err error) {
	cfg := m.Cfg
	H := cfg.HiddenSize
	projectFFN, err := m.v41FFNMHCProjector(l, scratch)
	if err != nil {
		return nil, err
	}
	resident := scratch.mhcCarry.resident
	var ffnResidual [][]float32
	var ffnMix v41MHCMix
	var ffnX []float32
	if resident != nil {
		rows, rerr := resident.ffnInput(l, [][]float32{attnOut}, hcItersOrDefault(cfg), hcEpsOrDefault(cfg), float32(cfg.RMSNormEps))
		if rerr != nil {
			return nil, rerr
		}
		ffnX, err = m.v41FFNNormWithPublish(l, rows[0], float32(cfg.RMSNormEps), scratch.ffnNorm.normFunc(), scratch.gatherOps.bf16PublishFunc())
	} else {
		ffnResidual, ffnMix, ffnX, err = m.v41FullFFNInput(l, streams, mix, attnOut, projectFFN, scratch)
	}
	if err != nil {
		return nil, err
	}
	routeCfg, err := v41RouterConfigFullGeometry(cfg)
	if err != nil {
		return nil, err
	}
	picks, err := m.v41RouterPicksForStep(l, ffnX, H, routeCfg, true, scratch, func() []float32 {
		return m.v41LeafTensor(l, v41LeafGateBias)
	})
	if err != nil {
		return nil, err
	}
	m.emitExpertRouteAt(l, pos, picks)
	if into == nil {
		work = &v41LayerStepWork{layer: l, input: ffnX, picks: picks, full: true, scratch: scratch}
	} else {
		work = into
		work.layer, work.input, work.picks, work.full, work.scratch = l, ffnX, picks, true, scratch
	}
	w := work
	w.spill = nil
	work.scalar = func() ([]float32, error) {
		routed, batched, err := m.v41RoutedLayerStep(l, picks, ffnX, scratch)
		if err != nil {
			return nil, err
		}
		if !batched {
			if w.spill = m.v41StartSpillOverlap(l, picks, ffnX, scratch); w.spill != nil {
				return nil, nil
			}
			fullOutputs := make([][]float32, len(picks))
			for slot, pick := range picks {
				stem := "ffn.experts." + itoa(pick.expert)
				y, err := m.v41IncrementalExpert(l, stem, ffnX, pick.weight, scratch)
				if err != nil {
					return nil, err
				}
				fullOutputs[slot] = y
			}
			routed, err = v41FullRoutedSumWith(l, picks, fullOutputs, H, scratch.routedSumFunc())
			if err != nil {
				return nil, err
			}
		}

		return routed, nil
	}
	work.finish = func(routed []float32) error {
		pending := w.spill
		w.spill = nil
		defer pending.settle()
		posted := false
		var owner *Session
		var post func(compute.Tensor) error
		if resident != nil {
			owner = resident.d.s
			post = func(sum compute.Tensor) error {
				if err := resident.finishLayerChecked(l, sum); err != nil {
					return err
				}
				posted = true
				return nil
			}
		}
		var moe []float32
		var err error
		if pending != nil {
			moe, err = m.v41SpillOverlapSharedAdd(pending, l, ffnX, cfg, routeCfg, scratch)
		} else {
			moe, err = m.v41SharedExpertAddThenForStep(l, ffnX, routed, cfg, routeCfg, scratch, owner, post)
		}
		if err != nil {
			return err
		}
		scratch.activationTrace.record(l, pos, v41TraceStageMoESum, moe)
		if resident != nil {
			if !posted {
				if err := resident.finishLayer(l, [][]float32{moe}); err != nil {
					return err
				}
			}
			if err := resident.publish(l); err != nil {
				return err
			}
			scratch.mhcCarry.nextLayer++
			return nil
		}
		next, err := v41MHCPostBF16OnObserved(scratch.mhcCarry.device, l, moe, ffnResidual, ffnMix, scratch.v41StepMHCObserver())
		if err != nil {
			return v41StageErr(v41StageMHC, l, err)
		}
		for h := 0; h < 4; h++ {
			copy(streams[h], next[h])
		}
		copy(x, next[0])
		scratch.mhcCarry.pre[0] = ffnMix.pre
		scratch.mhcCarry.nextLayer++
		return m.v41MHCStageNextAttention(l, l+1, streams, scratch)
	}
	return work, nil
}

func (m *Model) v41RoleStepIndex(state *V41AttentionState, l, pos int, plan V41AttentionPlan, qLat, hidden []float32, groups int) ([]int32, error) {
	if plan.TopKWidth <= 0 || groups <= 0 {
		return nil, nil
	}
	if indexSourceAt(m.Cfg.DeepSeekV41, l) {
		rows, ok := state.IndexKeys(l)
		if !ok || len(rows) == 0 {
			return nil, nil
		}
		idx, err := m.v41IndexRowsProjected(l, pos, qLat, hidden, rows, nil)
		if err != nil {
			return nil, err
		}
		return m.v41RoleStepNormalizeIndex(l, plan, idx, groups)
	}
	if state == nil || !state.topkSet || len(state.topk) == 0 {
		return nil, v41StageErr(v41StageIndexer, l,
			fmt.Errorf("%w: layer %d reads index source %d but no top-k selection was published", ErrV41ForwardStage, l, plan.IndexSourceLayer))
	}
	return m.v41RoleStepNormalizeIndex(l, plan, state.topk[len(state.topk)-1], groups)
}

func (m *Model) v41RoleStepNormalizeIndex(l int, plan V41AttentionPlan, row []int32, groups int) ([]int32, error) {
	if len(row) > plan.TopKWidth {
		return nil, v41StageErr(v41StageIndexer, l,
			fmt.Errorf("%w: layer %d index row width %d exceeds stride %d", ErrV41ForwardStage, l, len(row), plan.TopKWidth))
	}
	normalized := make([]int32, plan.TopKWidth)
	for i := range normalized {
		normalized[i] = -1
	}
	for i, id := range row {
		if id < -1 || int(id) >= groups {
			return nil, v41StageErr(v41StageIndexer, l,
				fmt.Errorf("%w: layer %d index row %d out of range for %d groups", ErrV41ForwardStage, l, id, groups))
		}
		normalized[i] = id
	}
	return normalized, nil
}

// hcItersOrDefault / hcEpsOrDefault mirror v41Layer's per-forward mHC Sinkhorn
// parameters so a step and a full forward resolve the same constants from the
// same config.
func hcItersOrDefault(cfg Config) int {
	if cfg.DeepSeekV41 != nil && cfg.DeepSeekV41.HCSinkhornIters > 0 {
		return cfg.DeepSeekV41.HCSinkhornIters
	}
	return 1
}

func (s *V41AttentionState) retainedTailRows() [][]float32 {
	if s == nil || s.nextWindowPos == 0 || s.windowSize <= 0 {
		return nil
	}
	tail := s.nextWindowPos
	if tail > s.windowSize {
		tail = s.windowSize
	}
	start := s.nextWindowPos - tail
	out := make([][]float32, tail)
	for i := 0; i < tail; i++ {
		out[i] = append([]float32(nil), s.window[(start+i)%s.windowSize]...)
	}
	return out
}

func (s *V41AttentionState) retainedTailRowCount() int {
	if s == nil || s.nextWindowPos == 0 || s.windowSize <= 0 {
		return 0
	}
	return min(s.nextWindowPos, s.windowSize)
}

func (s *V41AttentionState) stepWindowKV(layer, pos int, visibleKeys []int32, kv []float32) ([]float32, error) {
	tail := s.retainedTailRowCount()
	retainedLo := pos - tail
	flat := make([]float32, 0, len(visibleKeys)*len(kv))
	for _, key := range visibleKeys {
		if int(key) == pos {
			flat = append(flat, kv...)
			continue
		}
		rowIdx := int(key) - retainedLo
		if rowIdx < 0 || rowIdx >= tail {
			return nil, v41StageErr(v41StageAttention, layer,
				fmt.Errorf("%w: layer %d step key %d is outside retained window [%d,%d)",
					ErrV41ForwardStage, layer, key, retainedLo, pos))
		}
		flat = append(flat, s.window[(s.nextWindowPos-tail+rowIdx)%s.windowSize]...)
	}
	return flat, nil
}

func (m *Model) v41IndexReaderStep(layer, sourceLayer, pos int, state *V41AttentionState) ([]float32, error) {
	if state == nil {
		return nil, fmt.Errorf("%w: index reader layer %d has no attention state", ErrV41ForwardStage, layer)
	}
	if layer < 0 {
		return nil, fmt.Errorf("%w: index reader layer %d is negative", ErrV41ForwardStage, layer)
	}
	if sourceLayer < 0 {
		return nil, fmt.Errorf("%w: index reader layer %d names no index source", ErrV41ForwardStage, layer)
	}
	if pos < 0 {
		return nil, fmt.Errorf("%w: index reader layer %d position %d is negative", ErrV41ForwardStage, layer, pos)
	}

	plan, err := m.v41AttentionPlan(layer)
	if err != nil {
		return nil, err
	}
	if plan.IndexSourceLayer < 0 {
		return nil, fmt.Errorf("%w: index reader layer %d resolves no index source", ErrV41ForwardStage, layer)
	}
	if sourceLayer != plan.IndexSourceLayer {
		return nil, fmt.Errorf("%w: index reader layer %d declares index source %d, not %d", ErrV41ForwardStage, layer, plan.IndexSourceLayer, sourceLayer)
	}

	ratio := plan.Ratio
	if ratio <= 1 {
		return nil, fmt.Errorf("%w: index reader layer %d declares ratio %d, not a compressed regime", ErrV41ForwardStage, layer, ratio)
	}
	if (pos+1)%ratio != 0 {
		return nil, fmt.Errorf("%w: index reader layer %d position %d does not close a ratio-%d group", ErrV41ForwardStage, layer, pos, ratio)
	}

	group := (pos + 1) / ratio
	start := group - 1
	end := group
	if end < 1 {
		return nil, fmt.Errorf("%w: index reader layer %d position %d has no preceding group", ErrV41ForwardStage, layer, pos)
	}
	publishedEnd := state.indexPublishedEnd[sourceLayer]
	if publishedEnd == 0 {
		return nil, fmt.Errorf("%w: index reader layer %d has no committed index publication from source %d", ErrV41ForwardStage, layer, sourceLayer)
	}
	if publishedEnd < end {
		return nil, fmt.Errorf("%w: index reader layer %d position %d is stale: source %d published %d row(s), need %d", ErrV41ForwardStage, layer, pos, sourceLayer, publishedEnd, end)
	}

	key := v41AttentionPublicationKey{sourceLayer: sourceLayer, start: start, end: end}
	row, ok := state.indexPublication(key)
	if !ok {
		return nil, fmt.Errorf("%w: index reader layer %d position %d: no publication for group [%d,%d)", ErrV41ForwardStage, layer, pos, start, end)
	}
	for i := 0; i < end; i++ {
		if _, present := state.indexPublication(v41AttentionPublicationKey{sourceLayer: sourceLayer, start: i, end: i + 1}); !present {
			return nil, fmt.Errorf("%w: index reader layer %d position %d: publication set has a hole at row %d", ErrV41ForwardStage, layer, pos, i)
		}
	}
	if len(row) != state.indexWidth() {
		return nil, fmt.Errorf("%w: index reader layer %d position %d: published row width %d, want %d", ErrV41ForwardStage, layer, pos, len(row), state.indexWidth())
	}

	return append([]float32(nil), row...), nil
}

func (m *Model) v41AttentionPlan(layer int) (V41AttentionPlan, error) {
	if m == nil {
		return V41AttentionPlan{}, fmt.Errorf("%w: nil model", ErrV41ForwardStage)
	}
	if m.Cfg.DeepSeekV41 == nil {
		return V41AttentionPlan{}, fmt.Errorf("%w: layer %d has no V4.1 attention schedule", ErrV41ForwardStage, layer)
	}
	return v41AttentionPlanFor(m.Cfg, layer, m.v41AttentionRolesCached())
}

func hcEpsOrDefault(cfg Config) float32 {
	if cfg.DeepSeekV41 != nil && cfg.DeepSeekV41.HCEps > 0 {
		return float32(cfg.DeepSeekV41.HCEps)
	}
	return float32(1e-6)
}

var errV41ExpertResult = errors.New("model: invalid selected V4.1 expert result")

type V41ExpertOperationError struct {
	Layer int
	Stage string
	Cause error
}

func (e *V41ExpertOperationError) Error() string {
	return fmt.Sprintf("model: selected V4.1 expert operation %s failed at layer %d: %v", e.Stage, e.Layer, e.Cause)
}

func (e *V41ExpertOperationError) Unwrap() error { return e.Cause }

func (e *V41ExpertOperationError) SelectedExpertOperation() bool { return true }

func v41ExpertOperationErr(l int, stage string, cause error) error {
	if cause == nil {
		cause = errV41ExpertResult
	}
	return &V41ExpertOperationError{Layer: l, Stage: stage, Cause: v41StageErr(v41StageMoE, l, cause)}
}

func (m *Model) v41IncrementalExpert(l int, stem string, xn []float32, weight float32, scratch *v41ProjScratch) (out []float32, resultErr error) {
	cfg := m.Cfg
	var dispatchOpen int64
	var dispatchActive, gateUp bool
	var primary any
	complete := false
	func() {
		defer func() { primary = recover() }()
		out, resultErr = func() ([]float32, error) {
			full, geometryErr := v41ForwardGeometry(cfg)
			if geometryErr != nil {
				return nil, geometryErr
			}
			if full {
				var routedCallback v41RoutedExpertFunc
				var gateCallback v41ExpertGateUpFunc
				var downCallback v41ExpertDownFunc
				if scratch.routedExpert != nil {
					routedCallback = func(layer int, name string, x []float32, w float32) ([]float32, v41RoutedExpertOutcome, error) {
						dispatchOpen, dispatchActive, gateUp = m.v41NowNanos(), true, true
						values, outcome, cause := scratch.routedExpert(layer, name, x, w)
						dispatchActive = false
						if outcome == v41RoutedExpertHandled || outcome == v41RoutedExpertError {
							m.v41NoteIncrementalDeviceDispatch(true, dispatchOpen)
							m.v41NoteIncrementalDeviceDispatch(false, 0)
						}
						return values, outcome, cause
					}
				}
				if scratch.expertGateUp != nil {
					gateCallback = func(layer int, name string, x []float32) ([]float32, v41ExpertGateUpOutcome, error) {
						dispatchOpen, dispatchActive, gateUp = m.v41NowNanos(), true, true
						values, outcome, cause := scratch.expertGateUp(layer, name, x)
						dispatchActive = false
						if outcome == v41GateUpHandled || outcome == v41GateUpError {
							m.v41NoteIncrementalDeviceDispatch(true, dispatchOpen)
						}
						return values, outcome, cause
					}
				}
				if scratch.expertDown != nil {
					downCallback = func(layer int, name string, x []float32) ([]float32, v41ExpertDownOutcome, error) {
						dispatchOpen, dispatchActive, gateUp = m.v41NowNanos(), true, false
						values, outcome, cause := scratch.expertDown(layer, name, x)
						dispatchActive = false
						if outcome == v41DownHandled || outcome == v41DownError {
							m.v41NoteIncrementalDeviceDispatch(false, dispatchOpen)
						}
						return values, outcome, cause
					}
				}
				triple, hostProjection := m.v41DecodeHostTriple(l, stem, scratch)
				return m.v41FullRoutedExpertProjected(l, stem, xn, weight, cfg, routedCallback, gateCallback, downCallback,
					triple, func() ([]float32, error) { return m.hostExpertDown(l, stem, scratch) }, false, scratch.gatherOps.bf16PublishFunc(), hostProjection)
			}
			if scratch.expertGateUp != nil {
				dispatchOpen, dispatchActive, gateUp = m.v41NowNanos(), true, true
				h, outcome, err := scratch.expertGateUp(l, stem, xn)
				dispatchActive = false
				if outcome == v41GateUpHandled || outcome == v41GateUpError {
					m.v41NoteIncrementalDeviceDispatch(true, dispatchOpen)
				}
				switch outcome {
				case v41GateUpError:
					return nil, v41ExpertOperationErr(l, "gate/up", err)
				case v41GateUpHandled:
					if err != nil {
						return nil, v41ExpertOperationErr(l, "gate/up", err)
					}
					if len(h) != cfg.MoEIntermediateSize {
						return nil, v41ExpertOperationErr(l, "gate/up", fmt.Errorf("%w: intermediate width %d, want %d", errV41ExpertResult, len(h), cfg.MoEIntermediateSize))
					}
					if scratch.expertDown != nil {
						dispatchOpen, dispatchActive, gateUp = m.v41NowNanos(), true, false
						y, downOutcome, downErr := scratch.expertDown(l, stem, h)
						dispatchActive = false
						if downOutcome == v41DownHandled || downOutcome == v41DownError {
							m.v41NoteIncrementalDeviceDispatch(false, dispatchOpen)
						}
						switch downOutcome {
						case v41DownError:
							return nil, v41ExpertOperationErr(l, "down", downErr)
						case v41DownHandled:
							if downErr != nil {
								return nil, v41ExpertOperationErr(l, "down", downErr)
							}
							if len(y) != cfg.HiddenSize {
								return nil, v41ExpertOperationErr(l, "down", fmt.Errorf("%w: output width %d, want %d", errV41ExpertResult, len(y), cfg.HiddenSize))
							}
							m.v41NoteExpertContraction()
							return y, nil
						case v41DownDeclined:
						default:
							return nil, v41ExpertOperationErr(l, "down", errV41ExpertResult)
						}
					}
					w2, err := m.hostExpertDown(l, stem, scratch)
					if err != nil {
						return nil, err
					}
					contractOpen := m.v41NowNanos()
					y := matRows(w2, h, cfg.HiddenSize, cfg.MoEIntermediateSize)
					if contractOpen != 0 {
						m.v41NoteExpertContractionNanos(m.v41NowNanos() - contractOpen)
					} else {
						m.v41NoteExpertContraction()
					}
					return y, nil
				case v41GateUpDeclined:
				default:
					return nil, v41ExpertOperationErr(l, "gate/up", errV41ExpertResult)
				}
			}
			w1, w3, w2, err := m.v41ExpertTripleInto(l, stem, scratch, true)
			if err != nil {
				return nil, err
			}
			contractOpen := m.v41NowNanos()
			y := v41SwiGLU(w1, w3, w2, xn, cfg.MoEIntermediateSize, cfg.HiddenSize, cfg)
			if contractOpen != 0 {
				m.v41NoteExpertContractionNanos(m.v41NowNanos() - contractOpen)
			} else {
				m.v41NoteExpertContraction()
			}
			return y, nil
		}()
		complete = true
	}()
	if !complete {
		r := primary
		if cause, ok := r.(error); ok && dispatchActive {
			var expertOperation *V41ExpertOperationError
			if errors.As(cause, &expertOperation) {
				m.v41NoteIncrementalDeviceDispatch(gateUp, dispatchOpen)
				out, resultErr = nil, cause
				return
			}
			var operation *BackendForwardOperationError
			if errors.As(cause, &operation) {
				m.v41NoteIncrementalDeviceDispatch(gateUp, dispatchOpen)
				panic(r)
			}
			var backendError *compute.BackendError
			if errors.As(cause, &backendError) {
				m.v41NoteIncrementalDeviceDispatch(gateUp, dispatchOpen)
				stage := "down"
				if gateUp {
					stage = "gate/up"
				}
				out, resultErr = nil, v41ExpertOperationErr(l, stage, cause)
				return
			}
		}
		panic(r)
	}
	return
}
