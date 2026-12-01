package model

// qwen35_split_prefill.go is the split-placement batched prefill route for a Qwen3.5/3.6
// hybrid session whose layers are partly device-resident (DenseGPULayers = N, 0 < N < L).
//
// Before this route, prefillHALContext ran split sessions one token at a time: the
// whole-sequence CUDA prefill returns used=false under split placement and the per-token
// split step (tokenHALOutput) runs the device band and the host band for every prompt token.
// The route's shape is:
//
//	device band  layers [0,N)   one batched sequence op with raw-hidden capture; device KV
//	                            and GDN state appended for exactly those layers
//	handoff      [P,H] residual after layer N-1, read back once (pre-final-norm)
//	host band    layers [N,L)   batched host walk from the panel, host Cache KV and GDN state
//	finish       cache positions appended, final norm, head on the last row when logits are wanted
//
// The device band is the CUDA sequence op over a layer prefix. RawHiddenRows of that op is
// the residual after the last layer of the request (pre output norm, every row), so a
// prefix request of N layers yields exactly the handoff panel. The request needs N to be a
// whole number of 4-layer groups, which the sequence op requires, so an unaligned boundary
// declines with a typed reason and the token loop runs.
//
// The route is OFF by default and is enabled by SetQwen35SplitPrefill, which the serve
// operator switch --qwen35-split-prefill calls. Every decline is recorded on the session's
// prefill route status and in the prefill fallback counters, so a server log shows why a
// split prefill still ran the token loop instead of falling back silently.

import (
	"fmt"
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// Qwen35SplitSequencePrefillPath names the split-placement batched prefill route in the
// route status and the per-request prefill observation (gemm=qwen35_split_sequence).
const Qwen35SplitSequencePrefillPath = "qwen35_split_sequence"

// Typed decline reasons for the split-placement route. Each one names the precondition that
// sent the request back to the per-token split loop.
const (
	// Qwen35SplitPrefillDeclineNoBackend: no device backend, so there is no device band.
	Qwen35SplitPrefillDeclineNoBackend = "split_prefill_no_backend"
	// Qwen35SplitPrefillDeclineCaptureOrTap: target-hidden capture, a hidden tap, residual
	// hooks, PRISM transforms, packed KV or attention sinks run only inside the token loop.
	Qwen35SplitPrefillDeclineCaptureOrTap = "split_prefill_capture_or_tap"
	// Qwen35SplitPrefillDeclineHostKernel: the host band is implemented for the resident
	// Q4_K hybrid walk only. Q8 and other host kernels keep the token loop.
	Qwen35SplitPrefillDeclineHostKernel = "split_prefill_host_kernel_not_q4k"
	// Qwen35SplitPrefillDeclineMetalQ4K: the Metal Q4_K session has its own prefill routes.
	Qwen35SplitPrefillDeclineMetalQ4K = "split_prefill_metal_q4k"
	// Qwen35SplitPrefillDeclineBandPositionSkew: the device KV and the host cache disagree on
	// how many positions the session holds. A continuation (prefix reuse, a chat turn) is
	// admitted only when both bands resume at the same position; the sequence op appends at
	// halKV.Len() and the host walk at Cache.Len(), so a skew would misplace one band.
	Qwen35SplitPrefillDeclineBandPositionSkew = "split_prefill_band_position_skew"
	// Qwen35SplitPrefillDeclineBoundaryUnaligned: the device band boundary is not a whole
	// number of 4-layer groups (for example 38 of 64), which the CUDA sequence op refuses.
	Qwen35SplitPrefillDeclineBoundaryUnaligned = "split_prefill_boundary_not_group_aligned"
	// Qwen35SplitPrefillDeclineDeviceBandUnwired: no backend advertises the layer-prefix
	// sequence op with raw-hidden capture, so the device band cannot run batched.
	Qwen35SplitPrefillDeclineDeviceBandUnwired = "split_prefill_device_band_unwired"
	// Qwen35SplitPrefillDeclineMoE: the device band's sequence op and its request carry dense
	// FFN weights only. A qwen3_5_moe hybrid keeps the token loop, which runs the expert FFN.
	Qwen35SplitPrefillDeclineMoE = "split_prefill_moe_unsupported"
	// Qwen35SplitPrefillDeclineEmbeddingRowsUnsupported: the prompt's embedding rows are
	// gathered on the host, but the backend has no embedding-row sequence capability.
	Qwen35SplitPrefillDeclineEmbeddingRowsUnsupported = "split_prefill_embedding_rows_unsupported"
	// Qwen35SplitPrefillDeclineEmbeddingPanelCap: the gathered embedding panel does not fit
	// the device.
	Qwen35SplitPrefillDeclineEmbeddingPanelCap = "split_prefill_embedding_panel_cap"
)

// qwen35SplitPrefillOn is the route switch. The default is off, which leaves every split
// prefill on the existing per-token path with no route status change.
var qwen35SplitPrefillOn atomic.Bool

// SetQwen35SplitPrefill enables or disables the split-placement batched prefill route. It is
// a config-surface seam, not an environment read: an environment read would add a new
// admitted entry to the env/config ratchet (internal/envconfiglint), which admits no further
// names. The serve operator switch --qwen35-split-prefill calls it at boot.
func SetQwen35SplitPrefill(on bool) { qwen35SplitPrefillOn.Store(on) }

// qwen35SplitPrefillEnabled reports whether the split-placement route is switched on.
func qwen35SplitPrefillEnabled() bool { return qwen35SplitPrefillOn.Load() }

// splitQwen35PrefillOwnsPrompt reports whether the split-placement route owns this prompt: the
// switch is on, the model is a qwen35 hybrid and the placement is split. The whole-sequence
// route stands aside for an owned prompt so its fallback is not counted a second time. It
// has no effect when the switch is off.
func (s *Session) splitQwen35PrefillOwnsPrompt(ids []int) bool {
	if s == nil || s.M == nil || len(ids) == 0 || !qwen35SplitPrefillEnabled() || !s.M.Cfg.IsQwen35Hybrid() {
		return false
	}
	_, isSplit := s.validateDenseGPULayers()
	return isSplit
}

// prefillQwen35SplitRoute runs the split-placement route for a prompt it owns. It returns the
// logits (nil unless wantLogits) and true when the device band and host band completed the
// prompt. It returns false, with the decline recorded once on the route status and the fallback
// counters, when a precondition misses; the caller then runs the per-token loop. It returns
// false without side effects when the route does not own the prompt.
//
// Bookkeeping matches the per-token split step: halStep advances by P, halKV holds the device
// positions appended by the sequence op with their lineage write, the host Cache holds the
// host positions appended by the host band, and request resources retire afterward.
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

// qwen35SplitPrefillDecline returns the first precondition a split prefill misses, or "" when
// the request is admissible. It reads session state and backend capabilities only; it has no
// side effects.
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

// qwen35SplitDeviceBandDecline checks the device-band capabilities: a CUDA backend that advertises
// the layer-prefix sequence op with raw-hidden capture, and an embedding source the op accepts.
// Only a backend advertising the split-band capability admits the request-scoped raw-hidden
// capture; other backends are not validated for the split device band and decline here.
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

// qwen35SplitEmbeddingRowsMode mirrors the embedding choice of tryQwen35SequencePrefill: the
// packed Q2K table, or a dense table too large for the device, gathers the prompt's rows on
// the host and uploads them as the layer-0 input panel.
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

// runQwen35SplitDeviceBand runs layers [0,gpuLayers) of the prompt as one batched sequence op
// with raw-hidden capture and returns the host copy of the [P,H] residual after layer
// gpuLayers-1. The request carries only the device layers, their states and RoPE thetas, and
// no output head. The op appends device KV for those layers at [start,start+P) and advances the
// GDN states, the same as gpuLayers per-token device steps.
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

// qwen35SplitDeviceBandRequest builds the device-band request over layers [0,gpuLayers) only.
// The whole-model template (qwen35HostMetadataRequest) would stage every layer's weights on
// the device, which is exactly what a split placement cannot hold, so the band builds its own
// prefix template and stages nothing for a host layer. It carries no output head and asks for
// the raw residual rows.
func (s *Session) qwen35SplitDeviceBandRequest(ids []int, gpuLayers int, embedding compute.Tensor, embeddingRows bool, embeddingVocab int) compute.Qwen35SequencePrefillRequest {
	req := s.buildQwen35HostMetadataLayers(gpuLayers)
	req.States = make([]compute.Qwen35SequenceState, gpuLayers)
	req.TokenIDs = append([]int(nil), ids...)
	req.StartPos, req.KV = s.halKV.Len(), s.halKV
	req.TokenEmbedding, req.TokenEmbeddingRows, req.TokenEmbeddingVocab = embedding, embeddingRows, embeddingVocab
	req.CaptureRawHidden, req.SplitBand = true, true
	return req
}

// noteSplitPrefillDecline records a typed split-route decline on the route status and the
// prefill fallback counters, using the same status shape as the other sequence declines.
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

// prefillQwen35SplitHostBand is the host half of the split-placement route. panel is the
// [P,H] residual the device band produced after layer gpuLayers-1, read back once. It runs
// layers [gpuLayers, L) batched against the host Cache, appends the P positions, and returns
// the head logits for the last row when wantLogits is set, nil otherwise. The result matches
// the per-token split step, which runs the same host layers one token at a time.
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
