package model

import "github.com/anthony-chaudhary/fak/internal/compute"

type qwen35HostMetadata struct {
	model   *Model
	backend compute.Backend
	quant   bool
	f16     bool
	q4k     bool
	request compute.Qwen35SequencePrefillRequest
}

func (s *Session) qwen35HostMetadataRequest() compute.Qwen35SequencePrefillRequest {
	q := s.qwen35HAL
	if q == nil {
		return s.buildQwen35HostMetadata()
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	m := q.hostMetadata
	if m == nil || m.model != s.M || m.backend != s.Backend || m.quant != s.Quant || m.f16 != s.F16 || m.q4k != s.Q4K {
		m = &qwen35HostMetadata{
			model: s.M, backend: s.Backend, quant: s.Quant, f16: s.F16, q4k: s.Q4K,
			request: s.buildQwen35HostMetadata(),
		}
		q.hostMetadata = m
	}
	return m.request
}

// qwen35SequencePrefillRequestWithOutput fills the per-request fields of a
// sequence-prefill request over the cached host-metadata template. Output is
// present only for callers that consume the vocabulary head; the advertised
// headless prefix path keeps it absent.
func (s *Session) qwen35SequencePrefillRequestWithOutput(ids []int, needLogits bool, embedding compute.Tensor, embeddingRows bool, embeddingVocab int, includeOutput bool) compute.Qwen35SequencePrefillRequest {
	req := s.qwen35HostMetadataRequest()
	// Backends receive request-owned slices; their writes cannot corrupt the cached template.
	req.Layers = append([]compute.Qwen35SequenceLayer(nil), req.Layers...)
	req.RoPEThetaForLayer = append([]float64(nil), req.RoPEThetaForLayer...)
	req.States = make([]compute.Qwen35SequenceState, len(req.Layers))
	req.TokenIDs = append([]int(nil), ids...)
	req.StartPos, req.KV = s.halKV.Len(), s.halKV
	req.TokenEmbedding, req.TokenEmbeddingRows, req.TokenEmbeddingVocab = embedding, embeddingRows, embeddingVocab
	req.NeedLogits, req.CaptureRawHidden = needLogits, s.captureTargetHidden
	if includeOutput {
		req.Output = s.lmHeadMatHAL()
	}
	return req
}

// buildQwen35HostMetadata builds the stable per-session half of a sequence
// prefill request: weight descriptors and geometry that do not change between
// requests. Per-request fields (tokens, position, KV, embedding, logits,
// capture, output head) are filled by qwen35SequencePrefillRequestWithOutput
// over the cached template.
func (s *Session) buildQwen35HostMetadata() compute.Qwen35SequencePrefillRequest {
	return s.buildQwen35HostMetadataLayers(s.M.Cfg.NumLayers)
}

// buildQwen35HostMetadataLayers builds the request template over layers [0,layers) only, so a
// split placement stages no device weight for a host layer.
func (s *Session) buildQwen35HostMetadataLayers(layers int) compute.Qwen35SequencePrefillRequest {
	cfg := s.M.Cfg
	nK, nV, kHd, vHd, _, _, _ := cfg.linearAttnDims()
	req := compute.Qwen35SequencePrefillRequest{
		Path:       compute.Qwen35SequencePrefillPath,
		OutputNorm: s.normWeightHAL("model.norm.weight"),
		Layers:     make([]compute.Qwen35SequenceLayer, layers),
		Hidden:     cfg.HiddenSize, Intermediate: cfg.IntermediateSize, NumHeads: cfg.NumHeads, NumKVHeads: cfg.NumKVHeads,
		HeadDim: cfg.HeadDim, RotaryDim: cfg.rotaryDim(), NumKeyHeads: nK, NumValueHeads: nV, KeyHeadDim: kHd, ValueHeadDim: vHd,
		ConvKernel: cfg.LinearConvKernelDim, RMSNormEpsilon: float32(cfg.RMSNormEps), RoPEThetaForLayer: make([]float64, layers),
	}
	for l := 0; l < layers; l++ {
		req.RoPEThetaForLayer[l] = cfg.ropeThetaForLayer(l)
		p := func(suffix string) string { return layerName(l, suffix) }
		layer := compute.Qwen35SequenceLayer{InputNorm: s.normWeightHAL(p("input_layernorm.weight")), PostNorm: s.normWeightHAL(p("post_attention_layernorm.weight")), Gate: s.matWeightHAL(p("mlp.gate_proj.weight")), Up: s.matWeightHAL(p("mlp.up_proj.weight")), Down: s.matWeightHAL(p("mlp.down_proj.weight"))}
		if cfg.isLinearAttnLayer(l) {
			layer.Linear = true
			layer.GDNInQKV = s.matWeightHAL(p("linear_attn.in_proj_qkv.weight"))
			layer.GDNInZ = s.matWeightHAL(p("linear_attn.in_proj_z.weight"))
			layer.GDNInB = s.matWeightHAL(p("linear_attn.in_proj_b.weight"))
			layer.GDNInA = s.matWeightHAL(p("linear_attn.in_proj_a.weight"))
			layer.GDNConv = s.weightHAL(p("linear_attn.conv1d.weight"))
			layer.GDNALog = s.weightHAL(p("linear_attn.A_log"))
			layer.GDNDTBias = s.weightHAL(p("linear_attn.dt_bias"))
			layer.GDNNorm = s.weightHAL(p("linear_attn.norm.weight"))
			layer.GDNOut = s.matWeightHAL(p("linear_attn.out_proj.weight"))
			layer.GDNOutTiled = s.M.Qwen35OutProjTiled(p("linear_attn.out_proj.weight"))
		} else {
			layer.Q = s.matWeightHAL(p("self_attn.q_proj.weight"))
			layer.K = s.matWeightHAL(p("self_attn.k_proj.weight"))
			layer.V = s.matWeightHAL(p("self_attn.v_proj.weight"))
			layer.O = s.matWeightHAL(p("self_attn.o_proj.weight"))
			if s.M.hasWeight(p("self_attn.q_norm.weight")) {
				layer.QNorm = s.normWeightHAL(p("self_attn.q_norm.weight"))
			}
			if s.M.hasWeight(p("self_attn.k_norm.weight")) {
				layer.KNorm = s.normWeightHAL(p("self_attn.k_norm.weight"))
			}
		}
		req.Layers[l] = layer
	}
	return req
}
