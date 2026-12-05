package model

import (
	"fmt"
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

const Qwen35SplitSequencePrefillPath = "qwen35_split_sequence"

const (
	// Qwen35SplitPrefillDeclineNoBackend: no device backend, so there is no device band.
	Qwen35SplitPrefillDeclineNoBackend    = "split_prefill_no_backend"
	Qwen35SplitPrefillDeclineCaptureOrTap = "split_prefill_capture_or_tap"
	Qwen35SplitPrefillDeclineHostKernel   = "split_prefill_host_kernel_not_q4k"
	// Qwen35SplitPrefillDeclineMetalQ4K: the Metal Q4_K session has its own prefill routes.
	Qwen35SplitPrefillDeclineMetalQ4K                 = "split_prefill_metal_q4k"
	Qwen35SplitPrefillDeclineBandPositionSkew         = "split_prefill_band_position_skew"
	Qwen35SplitPrefillDeclineBoundaryUnaligned        = "split_prefill_boundary_not_group_aligned"
	Qwen35SplitPrefillDeclineDeviceBandUnwired        = "split_prefill_device_band_unwired"
	Qwen35SplitPrefillDeclineMoE                      = "split_prefill_moe_unsupported"
	Qwen35SplitPrefillDeclineEmbeddingRowsUnsupported = "split_prefill_embedding_rows_unsupported"
	Qwen35SplitPrefillDeclineEmbeddingPanelCap        = "split_prefill_embedding_panel_cap"
)

var qwen35SplitPrefillOn atomic.Bool

func SetQwen35SplitPrefill(on bool) { qwen35SplitPrefillOn.Store(on) }

// qwen35SplitPrefillEnabled reports whether the split-placement route is switched on.
func qwen35SplitPrefillEnabled() bool { return qwen35SplitPrefillOn.Load() }

func (s *Session) splitQwen35PrefillOwnsPrompt(ids []int) bool {
	if s == nil || s.M == nil || len(ids) == 0 || !qwen35SplitPrefillEnabled() || !s.M.Cfg.IsQwen35Hybrid() {
		return false
	}
	_, isSplit := s.validateDenseGPULayers()
	return isSplit
}

func (s *Session) prefillQwen35SplitRoute(ids []int, wantLogits bool) ([]float32, bool) {
	if !s.splitQwen35PrefillOwnsPrompt(ids) {
		return nil, false
	}
	gpuLayers, _ := s.validateDenseGPULayers()
	if reason := s.qwen35SplitPrefillDecline(gpuLayers, ids); reason != "" {
		s.noteSplitPrefillDecline(reason)
		return nil, false
	}
	panel, err := s.runQwen35SplitDeviceBand(ids, gpuLayers)
	if err != nil {
		s.failBackendForward(-1, "split device band", err)
	}
	logits := s.prefillQwen35SplitHostBand(ids, panel, gpuLayers, wantLogits)
	s.halStep += len(ids)
	if wantLogits {
		s.halLogitsWarm = true
	}
	s.qwen35HAL.prefillRoute = Qwen35SequencePrefillRouteStatus{
		RequestedPath: Qwen35SplitSequencePrefillPath,
		EffectivePath: Qwen35SplitSequencePrefillPath,
	}
	s.retireRequestResources()
	return logits, true
}

func (s *Session) qwen35SplitPrefillDecline(gpuLayers int, ids []int) string {
	switch {
	case s.Backend == nil:
		return Qwen35SplitPrefillDeclineNoBackend
	case s.captureTargetHidden || !s.qwen35HybridPrefillObserversOK():
		return Qwen35SplitPrefillDeclineCaptureOrTap
	case !s.Q4K:
		return Qwen35SplitPrefillDeclineHostKernel
	case s.MetalQ4K:
		return Qwen35SplitPrefillDeclineMetalQ4K
	case s.M.Cfg.IsMoE():
		return Qwen35SplitPrefillDeclineMoE
	case gpuLayers <= 0 || gpuLayers%4 != 0:
		return Qwen35SplitPrefillDeclineBoundaryUnaligned
	case s.halKV == nil || s.qwen35HAL == nil:
		return Qwen35SplitPrefillDeclineDeviceBandUnwired
	case s.halKV.Len() != s.Cache.Len():
		return Qwen35SplitPrefillDeclineBandPositionSkew
	}
	return s.qwen35SplitDeviceBandDecline(ids)
}

func (s *Session) qwen35SplitDeviceBandDecline(ids []int) string {
	if s.Backend.Name() != "cuda" {
		return Qwen35SplitPrefillDeclineDeviceBandUnwired
	}
	if _, advertised, err := qwen35SequencePrefillBackend(s.Backend); err != nil || !advertised {
		return Qwen35SplitPrefillDeclineDeviceBandUnwired
	}
	band, ok := s.Backend.(compute.Qwen35SequenceSplitBandBackend)
	if !ok || band.Qwen35SequenceSplitBandPath() != compute.Qwen35SequenceSplitBandPath {
		return Qwen35SplitPrefillDeclineDeviceBandUnwired
	}
	if rows, _ := s.qwen35SplitEmbeddingRowsMode(ids); rows {
		embedRows, ok := s.Backend.(compute.Qwen35SequenceEmbeddingRowsBackend)
		if !ok || embedRows.Qwen35SequenceEmbeddingRowsPath() != compute.Qwen35SequenceEmbeddingRowsPath {
			return Qwen35SplitPrefillDeclineEmbeddingRowsUnsupported
		}
		panelShape := []int{len(ids), s.M.Cfg.HiddenSize}
		if _, valid := f32TensorBytes(panelShape); !valid || !deviceEmbeddingTableFits(s.Backend, panelShape) {
			return Qwen35SplitPrefillDeclineEmbeddingPanelCap
		}
	}
	return ""
}

func (s *Session) qwen35SplitEmbeddingRowsMode(ids []int) (rows, packed bool) {
	packed = s.M.Q2KEmbedding != nil
	embedShape := []int{s.M.Cfg.VocabSize, s.M.Cfg.HiddenSize}
	if packed {
		embedShape = []int{len(ids), s.M.Q2KEmbedding.Hidden()}
	} else if meta, ok := s.M.manifest["model.embed_tokens.weight"]; ok && len(meta.Shape) == 2 {
		embedShape = meta.Shape
	}
	return packed || !deviceEmbeddingTableFits(s.Backend, embedShape), packed
}

func (s *Session) runQwen35SplitDeviceBand(ids []int, gpuLayers int) ([]float32, error) {
	seq, _, err := qwen35SequencePrefillBackend(s.Backend)
	if err != nil {
		return nil, err
	}
	P, H := len(ids), s.M.Cfg.HiddenSize
	rows, packed := s.qwen35SplitEmbeddingRowsMode(ids)
	var request compute.Qwen35SequencePrefillRequest
	if rows {
		data, gatherErr := s.qwen35EmbeddingRows(ids)
		if gatherErr != nil {
			return nil, gatherErr
		}
		uploadSite := "qwen35-split-f32-embedding-rows"
		if packed {
			uploadSite = "qwen35-split-q2k-embedding-rows"
		}
		panel := s.uploadHostF32([]int{P, H}, data, compute.MemoryActivation, uploadSite)
		defer s.Backend.Free(panel)
		request = s.qwen35SplitDeviceBandRequest(ids, gpuLayers, panel, true, s.M.Cfg.VocabSize)
	} else {
		request = s.qwen35SplitDeviceBandRequest(ids, gpuLayers, s.tokenEmbeddingHAL(), false, 0)
	}

	startPos := s.halKV.Len()
	finishLineage := s.beginHALTokenLineageWrite(ids)
	defer finishLineage()
	result, err := s.qwen35HAL.mutateSequence(s.Backend, func(states []compute.Qwen35SequenceState) (compute.Qwen35SequencePrefillResult, error) {
		if len(states) < gpuLayers {
			return compute.Qwen35SequencePrefillResult{}, fmt.Errorf("split device band: %d recurrent state slots for %d device layers", len(states), gpuLayers)
		}
		request.States = states[:gpuLayers]
		return seq.Qwen35SequencePrefill(request)
	})
	if err != nil {
		return nil, err
	}
	raw := result.RawHiddenRows
	if result.Tokens != P || s.halKV.Len() != startPos+P || raw.Buf() == nil || !raw.Ready() ||
		len(raw.Shape) != 2 || raw.Shape[0] != P || raw.Shape[1] != H {
		return nil, fmt.Errorf("malformed split device band result: tokens=%d want=%d kv_len=%d want=%d raw=%v", result.Tokens, P, s.halKV.Len(), startPos+P, raw.Shape)
	}
	panel := s.Backend.Read(raw)
	if len(panel) != P*H {
		return nil, fmt.Errorf("read %d split device band values, want %d", len(panel), P*H)
	}
	return panel, nil
}

func (s *Session) qwen35SplitDeviceBandRequest(ids []int, gpuLayers int, embedding compute.Tensor, embeddingRows bool, embeddingVocab int) compute.Qwen35SequencePrefillRequest {
	req := s.buildQwen35HostMetadataLayers(gpuLayers)
	req.States = make([]compute.Qwen35SequenceState, gpuLayers)
	req.TokenIDs = append([]int(nil), ids...)
	req.StartPos, req.KV = s.halKV.Len(), s.halKV
	req.TokenEmbedding, req.TokenEmbeddingRows, req.TokenEmbeddingVocab = embedding, embeddingRows, embeddingVocab
	req.CaptureRawHidden, req.SplitBand = true, true
	return req
}

func (s *Session) noteSplitPrefillDecline(reason string) {
	if s.qwen35HAL == nil {
		return
	}
	s.qwen35HAL.prefillRoute = Qwen35SequencePrefillRouteStatus{
		RequestedPath:  Qwen35SplitSequencePrefillPath,
		EffectivePath:  Qwen35SequencePrefillFallbackPath,
		DeclineReason:  reason,
		FallbackActive: true,
	}
	s.notePrefillFallback(s.qwen35HAL.prefillRoute)
}

func (s *Session) prefillQwen35SplitHostBand(ids []int, panel []float32, gpuLayers int, wantLogits bool) []float32 {
	if len(ids) == 0 {
		return nil
	}
	if gpuLayers < 0 || gpuLayers > s.M.Cfg.NumLayers {
		panic(fmt.Sprintf("model: split host band boundary %d out of range for %d layers", gpuLayers, s.M.Cfg.NumLayers))
	}
	base := s.Cache.Len()
	X := s.prefillQwen35HybridQ4KBandRange(ids, panel, gpuLayers, s.M.Cfg.NumLayers, s.newQwen35PrefillNormWorkspace(len(ids)), qwen35GDNHostBuildSelected)
	xf := s.finishQwen35HybridQ4KPanel(ids, X, base)
	s.observeQ4KPrefillGEMM(Qwen35SplitSequencePrefillPath)
	if !wantLogits {
		return nil
	}
	return s.headResident(xf)
}
