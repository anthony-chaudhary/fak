package model

import (
	"context"
	"errors"
	"fmt"
	"math"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type Qwen35GDNSequenceOperationError struct {
	Layer int
	Stage string
	Cause error
}

func (e *Qwen35GDNSequenceOperationError) Error() string {
	return fmt.Sprintf("model: admitted Qwen GDN sequence failed closed at layer %d (%s): %v; auxiliary state released, no host retry", e.Layer, e.Stage, e.Cause)
}

func (e *Qwen35GDNSequenceOperationError) Unwrap() error { return e.Cause }

func (s *Session) qwen35GDNSequenceGeometry() Qwen35GDNSequenceGeometry {
	nK, nV, kHd, vHd, _, _, _ := s.M.Cfg.linearAttnDims()
	return Qwen35GDNSequenceGeometry{
		NumKeyHeads: nK, NumValueHeads: nV,
		KeyHeadDim: kHd, ValueHeadDim: vHd,
		ConvKernel: s.M.Cfg.LinearConvKernelDim,
	}
}

func (s *Session) initQwen35GDNPreprojectedSequence(candidate any) (bool, error) {
	backend, advertised, err := qwen35GDNPreprojectedSequenceBackend(candidate)
	if err != nil || !advertised {
		return advertised, err
	}
	if s == nil || s.M == nil || !s.M.Cfg.IsQwen35Hybrid() {
		return true, &UnsupportedGDNPreprojectedSequenceError{Path: Qwen35GDNPreprojectedSequencePath, Reason: "session is not a Qwen hybrid"}
	}
	if s.qwen35HAL != nil && s.qwen35HAL.sequenceBackend != nil {
		return true, &UnsupportedGDNPreprojectedSequenceError{Path: Qwen35GDNPreprojectedSequencePath, Reason: "session already owns sequence auxiliary state"}
	}
	state := &qwen35HALState{sequenceBackend: backend, sequenceLayers: make([]Qwen35GDNAuxState, s.M.Cfg.NumLayers), sequenceAccepted: true}
	seen := make(map[Qwen35GDNAuxHandle]struct{})
	geometry := s.qwen35GDNSequenceGeometry()
	for layer := 0; layer < s.M.Cfg.NumLayers; layer++ {
		if !s.M.Cfg.isLinearAttnLayer(layer) {
			continue
		}
		aux, allocErr := backend.NewQwen35GDNAuxState(layer, geometry)
		if allocErr != nil || !aux.valid() {
			if aux.present() {
				_ = backend.FreeQwen35GDNAuxState(aux)
			}
			state.freeSequence()
			if allocErr == nil {
				allocErr = fmt.Errorf("backend returned absent or aliased auxiliary handles")
			}
			return true, &Qwen35GDNSequenceOperationError{Layer: layer, Stage: "allocate auxiliary state", Cause: allocErr}
		}
		if _, duplicate := seen[aux.Convolution]; duplicate {
			_ = backend.FreeQwen35GDNAuxState(aux)
			state.freeSequence()
			return true, &Qwen35GDNSequenceOperationError{Layer: layer, Stage: "allocate auxiliary state", Cause: fmt.Errorf("backend reused convolution handle %d", aux.Convolution)}
		}
		if _, duplicate := seen[aux.Recurrent]; duplicate {
			_ = backend.FreeQwen35GDNAuxState(aux)
			state.freeSequence()
			return true, &Qwen35GDNSequenceOperationError{Layer: layer, Stage: "allocate auxiliary state", Cause: fmt.Errorf("backend reused recurrent handle %d", aux.Recurrent)}
		}
		seen[aux.Convolution] = struct{}{}
		seen[aux.Recurrent] = struct{}{}
		state.sequenceLayers[layer] = aux
	}
	if s.qwen35HAL == nil {
		s.qwen35HAL = state
	} else {
		s.qwen35HAL.sequenceBackend = state.sequenceBackend
		s.qwen35HAL.sequenceLayers = state.sequenceLayers
		s.qwen35HAL.sequenceAccepted = true
		s.qwen35HAL.sequenceFailure = nil
	}
	return true, nil
}

func (s *Session) failQwen35GDNSequence(layer int, stage string, cause error) error {
	if cause == nil {
		cause = fmt.Errorf("unknown sequence operation failure")
	}
	err := &Qwen35GDNSequenceOperationError{Layer: layer, Stage: stage, Cause: cause}
	if s != nil && s.qwen35HAL != nil {
		s.qwen35HAL.freeSequence()
		s.qwen35HAL.sequenceAccepted = true
		s.qwen35HAL.decodeAccepted = false
		s.qwen35HAL.sequenceFailure = err
	}
	return err
}

func (s *Session) tryQwen35GDNPreprojectedSequence(req Qwen35GDNPreprojectedSequenceRequest) (Qwen35GDNPreprojectedSequenceResult, bool, error) {
	if s == nil || s.qwen35HAL == nil || !s.qwen35HAL.sequenceAccepted {
		return Qwen35GDNPreprojectedSequenceResult{}, false, nil
	}
	if s.qwen35HAL.sequenceFailure != nil {
		return Qwen35GDNPreprojectedSequenceResult{}, true, s.qwen35HAL.sequenceFailure
	}
	if s.qwen35HAL.sequenceBackend == nil {
		return Qwen35GDNPreprojectedSequenceResult{}, true, s.failQwen35GDNSequence(req.Layer, "validate state", fmt.Errorf("admitted backend is missing"))
	}
	if req.Layer < 0 || req.Layer >= len(s.qwen35HAL.sequenceLayers) || !s.M.Cfg.isLinearAttnLayer(req.Layer) {
		return Qwen35GDNPreprojectedSequenceResult{}, true, s.failQwen35GDNSequence(req.Layer, "validate request", fmt.Errorf("unsupported linear-attention layer"))
	}
	if req.Tokens < 1 {
		return Qwen35GDNPreprojectedSequenceResult{}, true, s.failQwen35GDNSequence(req.Layer, "validate request", fmt.Errorf("token count must be positive"))
	}
	state := s.qwen35HAL.sequenceLayers[req.Layer]
	if !state.valid() {
		return Qwen35GDNPreprojectedSequenceResult{}, true, s.failQwen35GDNSequence(req.Layer, "validate state", fmt.Errorf("missing auxiliary state"))
	}
	req.State = state
	req.Geometry = s.qwen35GDNSequenceGeometry()
	result, err := s.qwen35HAL.sequenceBackend.Qwen35GDNPreprojectedSequence(req)
	if err != nil {
		return Qwen35GDNPreprojectedSequenceResult{}, true, s.failQwen35GDNSequence(req.Layer, "Qwen35GDNPreprojectedSequence", err)
	}
	if result.State != state {
		if result.State.present() {
			_ = s.qwen35HAL.sequenceBackend.FreeQwen35GDNAuxState(result.State)
		}
		return Qwen35GDNPreprojectedSequenceResult{}, true, s.failQwen35GDNSequence(req.Layer, "state identity", fmt.Errorf("backend replaced persistent in-place state"))
	}
	wantCore := req.Tokens * req.Geometry.NumValueHeads * req.Geometry.ValueHeadDim
	if req.Geometry.NumValueHeads <= 0 || req.Geometry.ValueHeadDim <= 0 || wantCore/req.Tokens/req.Geometry.NumValueHeads != req.Geometry.ValueHeadDim || len(result.Core) != wantCore {
		return Qwen35GDNPreprojectedSequenceResult{}, true, s.failQwen35GDNSequence(req.Layer, "result shape", fmt.Errorf("core elements=%d, want %d", len(result.Core), wantCore))
	}
	return result, true, nil
}

func (s *Session) failBackendForward(layer int, stage string, cause error) {
	if cause == nil {
		cause = fmt.Errorf("unknown backend operation failure")
	}
	path := Qwen35GDNCUDAPath
	backendName := ""
	if s != nil && s.Backend != nil {
		backendName = s.Backend.Name()
		if marker, ok := s.Backend.(qwen35GDNPathMarker); ok && marker.Qwen35GDNPath() != "" {
			path = marker.Qwen35GDNPath()
		} else if strings.EqualFold(backendName, "vulkan") {
			path = Qwen35GDNVulkanPath
		}
	}
	err := &BackendForwardOperationError{
		Backend: backendName, Forward: ForwardQwen35GDN, Path: path,
		Layer: layer, Stage: stage, Cause: cause,
	}
	s.halFailure = err
	s.closeBackendOwned()
	panic(err)
}

func (s *Session) ensureOpenBackendSession() {
	if s == nil || !s.halClosed {
		return
	}
	if s.halFailure != nil {
		panic(s.halFailure)
	}
	panic(fmt.Errorf("model: backend session is closed"))
}

func (s *Session) qwen35LinearHAL(layer int, residual compute.Tensor, eps float32) {
	if s.qwen35HAL == nil || s.qwen35HAL.backend == nil {
		s.failBackendForward(layer, "admission", fmt.Errorf("validated Qwen35 GDN backend state is missing"))
	}
	cfg := s.M.Cfg
	nK, nV, kHd, vHd, _, _, _ := cfg.linearAttnDims()
	p := func(suffix string) string { return layerName(layer, suffix) }
	xn := s.Backend.RMSNorm(residual, s.normWeightHAL(p("input_layernorm.weight")), eps)
	decode := s.qwen35HAL.backend.Qwen35GDNDecode
	if s.M.Qwen35OutProjTiled(p("linear_attn.out_proj.weight")) {
		tiled, ok := s.qwen35HAL.backend.(compute.Qwen35GDNTiledOutBackend)
		if !ok {
			s.failBackendForward(layer, "admission", fmt.Errorf("out_proj is held in tiled input-column order but the backend cannot tile the GDN core"))
		}
		decode = tiled.Qwen35GDNDecodeTiledOut
	}
	output, nextConv, nextRecurrent, err := s.qwen35HAL.mutateLayer(s.Backend, layer, func(oldConv, oldRecurrent compute.Tensor) (compute.Tensor, compute.Tensor, compute.Tensor, error) {
		return decode(
			xn,
			s.matWeightHAL(p("linear_attn.in_proj_qkv.weight")),
			s.matWeightHAL(p("linear_attn.in_proj_z.weight")),
			s.matWeightHAL(p("linear_attn.in_proj_b.weight")),
			s.matWeightHAL(p("linear_attn.in_proj_a.weight")),
			s.weightHAL(p("linear_attn.conv1d.weight")),
			s.weightHAL(p("linear_attn.A_log")),
			s.weightHAL(p("linear_attn.dt_bias")),
			s.weightHAL(p("linear_attn.norm.weight")),
			s.matWeightHAL(p("linear_attn.out_proj.weight")),
			oldConv, oldRecurrent,
			nK, nV, kHd, vHd, cfg.LinearConvKernelDim, eps,
		)
	})
	if err != nil {
		s.failBackendForward(layer, "Qwen35GDNDecode", err)
	}
	if output.Buf() == nil || !output.Ready() || nextConv.Buf() == nil || !nextConv.Ready() || nextRecurrent.Buf() == nil || !nextRecurrent.Ready() {
		s.failBackendForward(layer, "Qwen35GDNDecode result", fmt.Errorf("backend returned an absent or unready output/state tensor"))
	}
	state := s.qwen35HAL.layers[layer]
	if nextConv.Buf() != state.conv.Buf() || nextRecurrent.Buf() != state.recurrent.Buf() {
		if nextConv.Buf() != nil && nextConv.Buf() != state.conv.Buf() {
			s.Backend.Free(nextConv)
		}
		if nextRecurrent.Buf() != nil && nextRecurrent.Buf() != state.recurrent.Buf() {
			s.Backend.Free(nextRecurrent)
		}
		s.failBackendForward(layer, "Qwen35GDNDecode state identity", fmt.Errorf("backend replaced persistent in-place state"))
	}
	s.Backend.AddInPlace(residual, output)
}

func (s *Session) normWeightHAL(name string) compute.Tensor {
	if !s.M.Cfg.NormGain1p {
		return s.weightHAL(name)
	}
	key := name + "#norm-gain-1p"
	stage := func() compute.Tensor {
		meta, ok := s.M.manifest[name]
		if !ok {
			panic("model: missing tensor " + name)
		}
		data := append([]float32(nil), s.M.tensor(name)...)
		for i := range data {
			data[i]++
		}
		return s.uploadHostF32(meta.Shape, data, compute.MemoryWeights, "hal-weight "+key)
	}
	return s.cachedImmutableWeight(key, "f32:"+key, stage)
}

func (s *Session) derivedWeightHAL(key string, shape []int, data []float32) compute.Tensor {
	return s.cachedImmutableWeight(key, "f32:"+key, func() compute.Tensor {
		return s.uploadHostF32(shape, data, compute.MemoryWeights, "hal-weight "+key)
	})
}

func (s *Session) tokenEmbeddingHAL() compute.Tensor {
	if s.M != nil && s.M.Q2KEmbedding != nil {
		panic(ErrPackedEmbeddingWholeTableRefused)
	}
	return s.weightHAL("model.embed_tokens.weight")
}

func splitQwen35HeadInterleavedRows(src []float32, nHeads, headDim, rowWidth int) (query, gate []float32) {
	rows := nHeads * headDim
	query = make([]float32, rows*rowWidth)
	gate = make([]float32, rows*rowWidth)
	for h := 0; h < nHeads; h++ {
		qSrc := (h * 2 * headDim) * rowWidth
		gSrc := (h*2*headDim + headDim) * rowWidth
		dst := h * headDim * rowWidth
		copy(query[dst:dst+headDim*rowWidth], src[qSrc:qSrc+headDim*rowWidth])
		copy(gate[dst:dst+headDim*rowWidth], src[gSrc:gSrc+headDim*rowWidth])
	}
	return query, gate
}

func dequantQ8Tensor(qt *q8Tensor) []float32 {
	out := make([]float32, qt.out*qt.in)
	for row := 0; row < qt.out; row++ {
		for col := 0; col < qt.in; col++ {
			out[row*qt.in+col] = float32(qt.q[row*qt.in+col]) * qt.d[row*qt.nblk+col/qBlk]
		}
	}
	return out
}

func (s *Session) qwen35QueryWeightsHAL(layer int) (query, gate compute.Tensor) {
	cfg := s.M.Cfg
	name := layerName(layer, "self_attn.q_proj.weight")
	var src []float32
	switch {
	case s.M.has(name):
		src = s.M.tensor(name)
	case s.M.q8w[name] != nil:
		src = dequantQ8Tensor(s.M.q8w[name])
	default:
		panic("model: missing tensor " + name)
	}
	q, g := splitQwen35HeadInterleavedRows(src, cfg.NumHeads, cfg.HeadDim, cfg.HiddenSize)
	rows := cfg.NumHeads * cfg.HeadDim
	return s.derivedWeightHAL(name+"#query", []int{rows, cfg.HiddenSize}, q),
		s.derivedWeightHAL(name+"#gate", []int{rows, cfg.HiddenSize}, g)
}

func (s *Session) qwen35QueryBiasHAL(layer int) (query, gate compute.Tensor) {
	cfg := s.M.Cfg
	name := layerName(layer, "self_attn.q_proj.bias")
	q, g := splitQwen35HeadInterleavedRows(s.M.tensor(name), cfg.NumHeads, cfg.HeadDim, 1)
	rows := cfg.NumHeads * cfg.HeadDim
	return s.derivedWeightHAL(name+"#query", []int{rows}, q),
		s.derivedWeightHAL(name+"#gate", []int{rows}, g)
}

func (s *Session) readQwen35FullAttention(layer int, label string, tensor compute.Tensor) []float32 {
	if capturer, ok := s.Backend.(interface{ IsCapturing() bool }); ok && capturer.IsCapturing() {
		s.failBackendForward(layer, label, fmt.Errorf("cannot read tensor to host while graph capture is open"))
	}
	data := s.Backend.Read(tensor)
	if data == nil {
		s.failBackendForward(layer, label, fmt.Errorf("backend returned an unreadable tensor"))
	}
	return append([]float32(nil), data...)
}

func (s *Session) qwen35ResidentQKNorm(layer int, q, k compute.Tensor) (compute.Tensor, compute.Tensor, error) {
	if s == nil || s.M == nil || s.Backend == nil {
		return compute.Tensor{}, compute.Tensor{}, &Qwen35QKNormResidencyError{Layer: layer, Reason: "missing model session or backend"}
	}
	cfg := s.M.Cfg
	p := func(suffix string) string { return layerName(layer, suffix) }
	if cfg.LayerNorm {
		return compute.Tensor{}, compute.Tensor{}, &Qwen35QKNormResidencyError{Layer: layer, Reason: "mean-subtracting LayerNorm requires a separate device capability"}
	}
	if cfg.QKNormPerHeadWeight {
		return compute.Tensor{}, compute.Tensor{}, &Qwen35QKNormResidencyError{Layer: layer, Reason: "per-head gain rows require a separate device capability"}
	}
	qName, kName := p("self_attn.q_norm.weight"), p("self_attn.k_norm.weight")
	if !s.M.hasWeight(qName) || !s.M.hasWeight(kName) {
		return compute.Tensor{}, compute.Tensor{}, &Qwen35QKNormResidencyError{Layer: layer, Reason: "missing q_norm or k_norm weight"}
	}
	hd, nH, nKV := cfg.HeadDim, cfg.NumHeads, cfg.NumKVHeads
	qWeight, kWeight := s.normWeightHAL(qName), s.normWeightHAL(kName)
	if hd <= 0 || q.Numel() != nH*hd || k.Numel() != nKV*hd || qWeight.Numel() != hd || kWeight.Numel() != hd {
		return compute.Tensor{}, compute.Tensor{}, &Qwen35QKNormResidencyError{
			Layer: layer,
			Reason: fmt.Sprintf("unsupported geometry q=%d k=%d q_weight=%d k_weight=%d; want %d, %d, %d, %d",
				q.Numel(), k.Numel(), qWeight.Numel(), kWeight.Numel(), nH*hd, nKV*hd, hd, hd),
		}
	}
	qNorm := s.Backend.RMSNorm(q, qWeight, cfg.qkNormEps())
	if qNorm.Buf() == nil {
		return compute.Tensor{}, compute.Tensor{}, &Qwen35QKNormResidencyError{Layer: layer, Reason: "backend returned no resident query result"}
	}
	kNorm := s.Backend.RMSNorm(k, kWeight, cfg.qkNormEps())
	if kNorm.Buf() == nil {
		s.Backend.Free(qNorm)
		return compute.Tensor{}, compute.Tensor{}, &Qwen35QKNormResidencyError{Layer: layer, Reason: "backend returned no resident key result"}
	}
	return qNorm, kNorm, nil
}

func qwen35HALKVLayer(cfg Config, layer int) int {
	if !cfg.IsQwen35Hybrid() {
		return layer
	}
	n := 0
	for l := 0; l < layer; l++ {
		if !cfg.isLinearAttnLayer(l) {
			n++
		}
	}
	return n
}

func (s *Session) LastQSABlockSelectionReceipt() (compute.QSABlockSelectionReceipt, bool) {
	if s == nil || s.qwen35HAL == nil || !s.qwen35HAL.qsaGatherTriggered {
		return compute.QSABlockSelectionReceipt{}, false
	}
	return s.qwen35HAL.lastQSAReceipt, true
}

func (s *Session) LastQSAScratchBytes() (int64, bool) {
	if s == nil || s.qwen35HAL == nil || !s.qwen35HAL.qsaGatherTriggered {
		return 0, false
	}
	return s.qwen35HAL.lastQSAScratchBytes, true
}

func (s *Session) ReserveHALKVEpisode(maxNew int) bool {
	if s == nil || maxNew <= 0 || s.Backend == nil || s.halKV == nil || s.M == nil {
		return false
	}
	if !s.M.Cfg.IsQwen35Hybrid() {
		return false
	}
	r, ok := s.Backend.(compute.Qwen35SequenceKVReserveBackend)
	if !ok {
		return false
	}
	return r.Qwen35ReserveSequenceKV(s.halKV, maxNew) == nil
}

func (s *Session) qwen35SequencePrefillRequestWithEmbedding(ids []int, needLogits bool, embedding compute.Tensor, embeddingRows bool, embeddingVocab int) compute.Qwen35SequencePrefillRequest {
	return s.qwen35SequencePrefillRequestWithOutput(ids, needLogits, embedding, embeddingRows, embeddingVocab, true)
}

func (s *Session) qwen35SequencePrefillRequest(ids []int, needLogits bool) compute.Qwen35SequencePrefillRequest {
	return s.qwen35SequencePrefillRequestWithEmbedding(ids, needLogits, s.tokenEmbeddingHAL(), false, 0)
}

func (s *Session) tryQwen35SequencePrefill(ids []int, needLogits bool) (compute.Qwen35SequencePrefillResult, bool, error) {
	if s == nil || s.M == nil || s.Backend == nil || !s.M.Cfg.IsQwen35Hybrid() || len(ids) < 2 {
		return compute.Qwen35SequencePrefillResult{}, false, nil
	}
	if s.splitQwen35PrefillOwnsPrompt(ids) {
		return compute.Qwen35SequencePrefillResult{}, false, nil
	}
	seq, advertised, err := qwen35SequencePrefillBackend(s.Backend)
	if err != nil || !advertised {
		return compute.Qwen35SequencePrefillResult{}, advertised, err
	}
	includeOutput := true
	if !needLogits {
		if headless, ok := s.Backend.(compute.Qwen35SequenceHeadlessPrefixBackend); ok {
			path := headless.Qwen35SequenceHeadlessPrefixPath()
			if path != compute.Qwen35SequenceHeadlessPrefixPath {
				return compute.Qwen35SequencePrefillResult{}, true, &UnsupportedSequencePrefillError{
					Backend: s.Backend.Name(), Path: path, Reason: "wrong headless-prefix capability identity",
				}
			}
			includeOutput = false
		}
	}
	if s.captureTargetHidden {
		raw, ok := s.Backend.(compute.Qwen35SequenceRawHiddenBackend)
		if !ok {
			return compute.Qwen35SequencePrefillResult{}, false, nil
		}
		if raw.Qwen35SequenceRawHiddenPath() != compute.Qwen35SequenceRawHiddenPath {
			return compute.Qwen35SequencePrefillResult{}, true, &UnsupportedSequencePrefillError{
				Backend: s.Backend.Name(), Path: raw.Qwen35SequenceRawHiddenPath(), Reason: "wrong raw-hidden capability identity",
			}
		}
	}
	embedShape := []int{s.M.Cfg.VocabSize, s.M.Cfg.HiddenSize}
	packedRows := s.M.Q2KEmbedding != nil
	if packedRows {
		embedShape = []int{len(ids), s.M.Q2KEmbedding.Hidden()}
	} else if meta, ok := s.M.manifest["model.embed_tokens.weight"]; ok && len(meta.Shape) == 2 {
		embedShape = meta.Shape
	}
	useEmbeddingRows := packedRows || !deviceEmbeddingTableFits(s.Backend, embedShape)
	panelShape := []int{len(ids), s.M.Cfg.HiddenSize}
	panelBytes, validPanelShape := f32TensorBytes(panelShape)
	if useEmbeddingRows && (!validPanelShape || !deviceEmbeddingTableFits(s.Backend, panelShape)) {
		declineReason := Qwen35SequencePrefillDeclineEmbeddingCap
		if !packedRows {
			declineReason = Qwen35SequencePrefillDeclineF32EmbeddingPanelCap
		}
		s.qwen35HAL.prefillRoute = Qwen35SequencePrefillRouteStatus{
			RequestedPath:       compute.Qwen35SequencePrefillPath,
			EffectivePath:       Qwen35SequencePrefillFallbackPath,
			DeclineReason:       declineReason,
			FallbackActive:      true,
			PackedEmbeddingRows: packedRows,
			EmbeddingPanelBytes: panelBytes,
		}
		s.notePrefillFallback(s.qwen35HAL.prefillRoute)
		return compute.Qwen35SequencePrefillResult{}, false, nil
	}
	if includeOutput && useEmbeddingRows && !packedRows && !s.qwen35SequenceOutputHeadFits() {
		s.qwen35HAL.prefillRoute = Qwen35SequencePrefillRouteStatus{
			RequestedPath:       compute.Qwen35SequencePrefillPath,
			EffectivePath:       Qwen35SequencePrefillFallbackPath,
			DeclineReason:       Qwen35SequencePrefillDeclineOutputHeadCap,
			FallbackActive:      true,
			EmbeddingPanelBytes: panelBytes,
		}
		s.notePrefillFallback(s.qwen35HAL.prefillRoute)
		return compute.Qwen35SequencePrefillResult{}, false, nil
	}
	if useEmbeddingRows {
		rows, ok := s.Backend.(compute.Qwen35SequenceEmbeddingRowsBackend)
		if !ok {
			declineReason := Qwen35SequencePrefillDeclineEmbeddingRowsUnsupported
			if !packedRows {
				declineReason = Qwen35SequencePrefillDeclineF32EmbeddingRowsUnsupported
			}
			s.qwen35HAL.prefillRoute = Qwen35SequencePrefillRouteStatus{
				RequestedPath: compute.Qwen35SequencePrefillPath, EffectivePath: Qwen35SequencePrefillFallbackPath,
				DeclineReason: declineReason, FallbackActive: true,
				PackedEmbeddingRows: packedRows, EmbeddingPanelBytes: panelBytes,
			}
			s.notePrefillFallback(s.qwen35HAL.prefillRoute)
			return compute.Qwen35SequencePrefillResult{}, false, nil
		}
		if rows.Qwen35SequenceEmbeddingRowsPath() != compute.Qwen35SequenceEmbeddingRowsPath {
			return compute.Qwen35SequencePrefillResult{}, true, &UnsupportedSequencePrefillError{
				Backend: s.Backend.Name(), Path: rows.Qwen35SequenceEmbeddingRowsPath(), Reason: "wrong embedding-row capability identity",
			}
		}
	}
	if _, isSplit := s.validateDenseGPULayers(); isSplit {
		return compute.Qwen35SequencePrefillResult{}, false, nil
	}
	request := compute.Qwen35SequencePrefillRequest{}
	if useEmbeddingRows {
		data, gatherErr := s.qwen35EmbeddingRows(ids)
		if gatherErr != nil {
			stage := "F32 embedding row gather"
			if packedRows {
				stage = "packed embedding row gather"
			}
			return compute.Qwen35SequencePrefillResult{}, true, &BackendForwardOperationError{Backend: s.Backend.Name(), Forward: ForwardQwen35GDN, Path: compute.Qwen35SequencePrefillPath, Layer: -1, Stage: stage, Cause: gatherErr}
		}
		uploadSite := "qwen35-sequence-f32-embedding-rows"
		if packedRows {
			uploadSite = "qwen35-sequence-q2k-embedding-rows"
		}
		panel := s.uploadHostF32(panelShape, data, compute.MemoryActivation, uploadSite)
		defer s.Backend.Free(panel)
		request = s.qwen35SequencePrefillRequestWithOutput(ids, needLogits, panel, true, s.M.Cfg.VocabSize, includeOutput)
	} else {
		panelBytes = 0
		request = s.qwen35SequencePrefillRequestWithOutput(ids, needLogits, s.tokenEmbeddingHAL(), false, 0, includeOutput)
	}
	startPos := s.halKV.Len()
	finishLineage := s.beginHALTokenLineageWrite(ids)
	defer finishLineage()
	result, err := s.qwen35HAL.mutateSequence(s.Backend, func(states []compute.Qwen35SequenceState) (compute.Qwen35SequencePrefillResult, error) {
		request.States = states
		return seq.Qwen35SequencePrefill(request)
	})
	if err != nil {
		return result, true, &BackendForwardOperationError{Backend: s.Backend.Name(), Forward: ForwardQwen35GDN, Path: compute.Qwen35SequencePrefillPath, Layer: -1, Stage: "sequence prefill", Cause: err}
	}
	if result.Tokens != len(ids) || s.halKV.Len() != startPos+len(ids) || result.LastHidden.Buf() == nil || !result.LastHidden.Ready() || (needLogits && (result.Logits.Buf() == nil || !result.Logits.Ready())) {
		return result, true, &BackendForwardOperationError{Backend: s.Backend.Name(), Forward: ForwardQwen35GDN, Path: compute.Qwen35SequencePrefillPath, Layer: -1, Stage: "sequence result", Cause: fmt.Errorf("malformed result: tokens=%d want=%d kv_len=%d want=%d", result.Tokens, len(ids), s.halKV.Len(), startPos+len(ids))}
	}
	if s.captureTargetHidden {
		if err := s.captureQwen35SequenceRawHidden(ids, startPos, result.RawHiddenRows); err != nil {
			return result, true, &BackendForwardOperationError{Backend: s.Backend.Name(), Forward: ForwardQwen35GDN, Path: compute.Qwen35SequencePrefillPath, Layer: -1, Stage: "sequence raw hidden", Cause: err}
		}
	}
	s.qwen35HAL.prefillRoute = Qwen35SequencePrefillRouteStatus{
		RequestedPath:               compute.Qwen35SequencePrefillPath,
		EffectivePath:               compute.Qwen35SequencePrefillPath,
		NativePerformanceQualifying: true,
		PackedEmbeddingRows:         s.M.Q2KEmbedding != nil,
		EmbeddingPanelBytes:         panelBytes,
	}
	return result, true, nil
}

func (s *Session) captureQwen35SequenceRawHidden(ids []int, startPos int, raw compute.Tensor) error {
	hidden := s.M.Cfg.HiddenSize
	if raw.Buf() == nil || !raw.Ready() || len(raw.Shape) != 2 || raw.Shape[0] != len(ids) || raw.Shape[1] != hidden {
		return fmt.Errorf("malformed raw-hidden result: shape=%v want=[%d %d]", raw.Shape, len(ids), hidden)
	}
	flat := s.Backend.Read(raw)
	if len(flat) != len(ids)*hidden {
		return fmt.Errorf("read %d raw-hidden values, want %d", len(flat), len(ids)*hidden)
	}
	for offset, value := range flat {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			return fmt.Errorf("raw-hidden row %d contains a non-finite value", offset/hidden)
		}
	}
	for row, token := range ids {
		values := flat[row*hidden : (row+1)*hidden]
		s.rememberTargetHidden(startPos+row, token, values)
	}
	return nil
}

type Qwen35MTPDepth4VerificationResult struct {
	DraftDepthK           int                                    `json:"draft_depth_k"`
	AcceptedCount         int                                    `json:"accepted_count"`
	RollbackCount         int                                    `json:"rollback_count"`
	AcceptedTokens        []int                                  `json:"accepted_tokens"`
	NextTokens            []int                                  `json:"next_tokens"` // accepted draft tokens + next verified token
	TreeMask              [4][4]float32                          `json:"tree_mask"`
	Audit                 compute.MTPMicroBatchVerificationAudit `json:"audit"`
	SinglePass            bool                                   `json:"single_pass"`
	ThroughputTokS        float64                                `json:"throughput_tok_s"`
	AcceptanceRate        float64                                `json:"acceptance_rate"`
	ExpectedTokensPerStep float64                                `json:"expected_tokens_per_step"`
	VerificationReceipt   TargetVerificationReceipt              `json:"verification_receipt"`
	Logits                []float32                              `json:"-"`
}

func (s *Session) Qwen35MTPDepth4CausalTreeVerifyResult(ctx context.Context, drafts [4]int) (Qwen35MTPDepth4VerificationResult, error) {
	if err := ctx.Err(); err != nil {
		return Qwen35MTPDepth4VerificationResult{}, err
	}
	if s == nil || s.M == nil {
		return Qwen35MTPDepth4VerificationResult{}, errors.New("model: nil session or model in Qwen35MTPDepth4CausalTreeVerify")
	}

	if len(s.lastLogits) != s.M.Cfg.VocabSize {
		return Qwen35MTPDepth4VerificationResult{}, errors.New("model: Qwen3.8 K=4 compatibility verification requires boundary logits; call SetLastLogits or VerifyGreedyDeviceDraft")
	}
	verified, err := s.VerifyGreedyDeviceDraft(ctx, drafts[:], s.lastLogits)
	if err != nil {
		return Qwen35MTPDepth4VerificationResult{}, err
	}
	s.lastLogits = append(s.lastLogits[:0], verified.NextLogits...)
	nextTokens := append([]int(nil), verified.Accepted...)
	nextTokens = append(nextTokens, verified.Correction)
	accepted := len(verified.Accepted)
	rollback := 4 - accepted
	if verified.Receipt.TargetVerificationOperations == 0 && verified.Receipt.TargetDecodeSteps == 0 {
		rollback = 0
	}
	return Qwen35MTPDepth4VerificationResult{
		DraftDepthK:           4,
		AcceptedCount:         accepted,
		RollbackCount:         rollback,
		AcceptedTokens:        append([]int(nil), drafts[:accepted]...),
		NextTokens:            nextTokens,
		TreeMask:              compute.MTPK4CausalVerificationTreeMask(),
		SinglePass:            false,
		ThroughputTokS:        0,
		AcceptanceRate:        float64(accepted) / 4,
		ExpectedTokensPerStep: 0,
		VerificationReceipt:   verified.Receipt,
		Logits:                append([]float32(nil), verified.NextLogits...),
	}, nil
}

func (s *Session) Qwen35MTPDepth4CausalTreeVerify(ctx context.Context, drafts [4]int) (accepted int, nextTokens []int, err error) {
	res, err := s.Qwen35MTPDepth4CausalTreeVerifyResult(ctx, drafts)
	if err != nil {
		return 0, nil, err
	}
	return res.AcceptedCount, res.NextTokens, nil
}

func (m *Model) Qwen35MTPDepth4CausalTreeVerify(ctx context.Context, s *Session, drafts [4]int) (accepted int, nextTokens []int, err error) {
	if s == nil {
		return 0, nil, errors.New("model: nil session in Qwen35MTPDepth4CausalTreeVerify")
	}
	return s.Qwen35MTPDepth4CausalTreeVerify(ctx, drafts)
}
