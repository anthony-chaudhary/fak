package model

import (
	"fmt"
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type promptPanelBackend interface {
	PromptPanelRowExact(dt compute.Dtype) bool
	PromptPanelBegin()
	PromptPanelChunk(rows int)
	PromptPanelEnd()
	// PromptPanelMatMul is MatMul for each of the tokens rows of x.
	PromptPanelMatMul(w, x compute.Tensor, tokens int) compute.Tensor
	// PromptPanelRoPE returns a new tensor with row t rotated at position start+t.
	PromptPanelRoPE(x compute.Tensor, tokens, start, nHeads, headDim int, theta float64) compute.Tensor
	PromptPanelAppendKV(kv compute.KVStore, layer int, kRaw, kRoPE, v compute.Tensor, start, tokens int)
	PromptPanelAttention(q compute.Tensor, kv compute.KVStore, layer, tokens, start, grp int, scale float32) compute.Tensor
	PromptPanelRow(x compute.Tensor, row, width int) compute.Tensor
	PromptPanelSetRow(x compute.Tensor, row, width int, src compute.Tensor)
}

type promptPanelBatchedBackend interface {
	PromptPanelBatched(dt compute.Dtype) bool
}

const promptPanelMaxTokens = 512

var promptPanelChunkOverride int

var promptPanelProjections = [...]string{
	"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
	"self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
}

type promptPanelWitnessReason int

const (
	promptPanelSelected promptPanelWitnessReason = iota
	promptPanelRefusalShortPrompt
	promptPanelRefusalNoBackend
	promptPanelRefusalNoHALKV
	promptPanelRefusalBackendLacksSeam
	promptPanelRefusalArchQ8TokenLoop
	promptPanelRefusalArchDeepSeekV4NonPanel
	promptPanelRefusalArchQKNorm
	promptPanelRefusalArchMLAMoELayout
	promptPanelRefusalArchMiniMaxSparseAttn
	promptPanelRefusalArchGemma4
	promptPanelRefusalCaptureTarget
	promptPanelRefusalQ2KEmbedding
	promptPanelRefusalSplitGPULayers
	promptPanelRefusalDtypeNotRowExact
	promptPanelWitnessReasons
)

// promptPanelReasonNames labels each outcome on the per-request prefill route observation.
var promptPanelReasonNames = [promptPanelWitnessReasons]string{
	promptPanelSelected:                      "selected",
	promptPanelRefusalShortPrompt:            "short_prompt",
	promptPanelRefusalNoBackend:              "no_backend",
	promptPanelRefusalNoHALKV:                "no_hal_kv",
	promptPanelRefusalBackendLacksSeam:       "backend_lacks_seam",
	promptPanelRefusalArchQ8TokenLoop:        "arch_q8_sequential",
	promptPanelRefusalArchDeepSeekV4NonPanel: "arch_deepseek_v4_non_panel",
	promptPanelRefusalArchQKNorm:             "arch_qk_norm",
	promptPanelRefusalArchMLAMoELayout:       "arch_mla_moe",
	promptPanelRefusalArchMiniMaxSparseAttn:  "arch_minimax_sparse",
	promptPanelRefusalArchGemma4:             "arch_gemma4",
	promptPanelRefusalCaptureTarget:          "capture_target",
	promptPanelRefusalQ2KEmbedding:           "q2k_embedding",
	promptPanelRefusalSplitGPULayers:         "split_gpu_layers",
	promptPanelRefusalDtypeNotRowExact:       "dtype_not_row_exact",
}

var promptPanelWitness [promptPanelWitnessReasons]atomic.Int64

var promptPanelSelectedBatched atomic.Int64

func notePromptPanelSelection(r promptPanelWitnessReason) promptPanelWitnessReason {
	promptPanelWitness[r].Add(1)
	return r
}

type PromptPanelSelectionCounts struct {
	Selected               int64
	ShortPrompt            int64
	NoBackend              int64
	NoHALKV                int64
	BackendLacksSeam       int64
	ArchQ8TokenLoop        int64
	ArchDeepSeekV4NonPanel int64
	ArchQKNorm             int64
	ArchMLAMoELayout       int64
	ArchMiniMaxSparseAttn  int64
	ArchGemma4             int64
	CaptureTarget          int64
	Q2KEmbedding           int64
	SplitGPULayers         int64
	DtypeNotRowExact       int64
	SelectedBatched        int64
}

// Total is every counted promptPanelFor outcome, selected or refused.
func (c PromptPanelSelectionCounts) Total() int64 {
	return c.Selected + c.ShortPrompt + c.NoBackend + c.NoHALKV + c.BackendLacksSeam +
		c.ArchQ8TokenLoop + c.ArchDeepSeekV4NonPanel + c.ArchQKNorm + c.ArchMLAMoELayout +
		c.ArchMiniMaxSparseAttn + c.ArchGemma4 + c.CaptureTarget + c.Q2KEmbedding +
		c.SplitGPULayers + c.DtypeNotRowExact
}

func PromptPanelSelectionWitness() PromptPanelSelectionCounts {
	return PromptPanelSelectionCounts{
		Selected:               promptPanelWitness[promptPanelSelected].Load(),
		ShortPrompt:            promptPanelWitness[promptPanelRefusalShortPrompt].Load(),
		NoBackend:              promptPanelWitness[promptPanelRefusalNoBackend].Load(),
		NoHALKV:                promptPanelWitness[promptPanelRefusalNoHALKV].Load(),
		BackendLacksSeam:       promptPanelWitness[promptPanelRefusalBackendLacksSeam].Load(),
		ArchQ8TokenLoop:        promptPanelWitness[promptPanelRefusalArchQ8TokenLoop].Load(),
		ArchDeepSeekV4NonPanel: promptPanelWitness[promptPanelRefusalArchDeepSeekV4NonPanel].Load(),
		ArchQKNorm:             promptPanelWitness[promptPanelRefusalArchQKNorm].Load(),
		ArchMLAMoELayout:       promptPanelWitness[promptPanelRefusalArchMLAMoELayout].Load(),
		ArchMiniMaxSparseAttn:  promptPanelWitness[promptPanelRefusalArchMiniMaxSparseAttn].Load(),
		ArchGemma4:             promptPanelWitness[promptPanelRefusalArchGemma4].Load(),
		CaptureTarget:          promptPanelWitness[promptPanelRefusalCaptureTarget].Load(),
		Q2KEmbedding:           promptPanelWitness[promptPanelRefusalQ2KEmbedding].Load(),
		SplitGPULayers:         promptPanelWitness[promptPanelRefusalSplitGPULayers].Load(),
		DtypeNotRowExact:       promptPanelWitness[promptPanelRefusalDtypeNotRowExact].Load(),
		SelectedBatched:        promptPanelSelectedBatched.Load(),
	}
}

func (s *Session) promptPanelFor(ids []int) (promptPanelBackend, bool) {
	panel, reason := s.promptPanelSelect(ids)
	return panel, reason == promptPanelSelected
}

func (s *Session) promptPanelSelect(ids []int) (promptPanelBackend, promptPanelWitnessReason) {
	switch {
	case len(ids) < 2:
		return nil, notePromptPanelSelection(promptPanelRefusalShortPrompt)
	case s.Backend == nil:
		return nil, notePromptPanelSelection(promptPanelRefusalNoBackend)
	case s.halKV == nil:
		return nil, notePromptPanelSelection(promptPanelRefusalNoHALKV)
	}
	panel, ok := s.Backend.(promptPanelBackend)
	if !ok {
		return nil, notePromptPanelSelection(promptPanelRefusalBackendLacksSeam)
	}
	cfg := s.M.Cfg
	panelMoE := cfg.IsDeepSeekV4() && !cfg.QKNorm && !cfg.DenseMLP && !cfg.Alibi &&
		!cfg.AttnOutputGate && cfg.BlockTopology == PreNorm && !cfg.hasLayerSpecificRopeTheta()
	if !panelMoE {
		switch {
		case q8PrefillNeedsTokenLoop(cfg):
			return nil, notePromptPanelSelection(promptPanelRefusalArchQ8TokenLoop)
		case cfg.IsDeepSeekV4():
			return nil, notePromptPanelSelection(promptPanelRefusalArchDeepSeekV4NonPanel)
		case cfg.QKNorm:
			return nil, notePromptPanelSelection(promptPanelRefusalArchQKNorm)
		case cfg.usesMLAMoELayout():
			return nil, notePromptPanelSelection(promptPanelRefusalArchMLAMoELayout)
		case cfg.isMiniMaxSparseAttn():
			return nil, notePromptPanelSelection(promptPanelRefusalArchMiniMaxSparseAttn)
		case cfg.isGemma4():
			return nil, notePromptPanelSelection(promptPanelRefusalArchGemma4)
		}
	}
	if s.captureTargetHidden || s.qwen35TargetFeatureTxn != nil || s.qwen35TargetLayerCapture != nil {
		return nil, notePromptPanelSelection(promptPanelRefusalCaptureTarget)
	}
	if s.M.Q2KEmbedding != nil {
		return nil, notePromptPanelSelection(promptPanelRefusalQ2KEmbedding)
	}
	if _, split := s.validateDenseGPULayers(); split {
		return nil, notePromptPanelSelection(promptPanelRefusalSplitGPULayers)
	}
	projections := promptPanelProjections[:4]
	if !cfg.IsDeepSeekV4() {
		projections = promptPanelProjections[:]
	}
	batchedBE, _ := panel.(promptPanelBatchedBackend)
	batched := false
	for l := 0; l < cfg.NumLayers; l++ {
		for _, name := range projections {
			switch dt := s.matWeightHAL(layerName(l, name)).Dtype; {
			case panel.PromptPanelRowExact(dt):
			case batchedBE != nil && batchedBE.PromptPanelBatched(dt):
				batched = true
			default:
				return nil, notePromptPanelSelection(promptPanelRefusalDtypeNotRowExact)
			}
		}
	}
	if batched {
		promptPanelSelectedBatched.Add(1)
	}
	return panel, notePromptPanelSelection(promptPanelSelected)
}

func (s *Session) promptPanelChunkTokens() int {
	if promptPanelChunkOverride > 0 {
		return promptPanelChunkOverride
	}
	return compute.PromptPanelChunkTokensWithHeadroom(s.M.promptPanelScratchConfig(), promptPanelMaxTokens, s.PromptPanelHeadroomBytes)
}

func (m *Model) promptPanelScratchConfig() compute.TransformerScratchConfig {
	c := m.Cfg
	return compute.TransformerScratchConfig{
		HiddenSize: c.HiddenSize, IntermediateSize: c.ScratchFFNWidth(), VocabSize: c.VocabSize,
		NumLayers: c.NumLayers, NumHeads: c.NumHeads, NumKVHeads: c.NumKVHeads, HeadDim: c.HeadDim,
		IncludeLogits: true,
	}
}

func (m *Model) PromptPanelHeadroomDemand(be compute.Backend, promptTokens int, availBytes int64) compute.MemoryPlan {
	if m == nil || promptPanelChunkOverride > 0 {
		return nil
	}
	if _, ok := be.(promptPanelBackend); !ok {
		return nil
	}
	return compute.PromptPanelHeadroomDemand(m.promptPanelScratchConfig(), promptPanelMaxTokens, promptTokens, availBytes)
}

func (s *Session) prefillHALPanel(panel promptPanelBackend, ids []int, wantLogits bool) []float32 {
	finishLineage := s.beginHALTokenLineageWrite(ids)
	defer finishLineage()
	be := s.Backend
	H := s.M.Cfg.HiddenSize
	if be.Caps().DeviceMemory {
		compute.CountHostFallback(hostFallbackEmbedRowUpload)
	}
	s.admitHostStage(HostStageEmbeddingRowUpload)

	panel.PromptPanelBegin()
	open := true
	defer func() {
		if open {
			open = false
			defer func() { _ = recover() }()
			panel.PromptPanelEnd()
		}
	}()
	chunk := s.promptPanelChunkTokens()
	var last compute.Tensor
	for off := 0; off < len(ids); off += chunk {
		end := min(off+chunk, len(ids))
		panel.PromptPanelChunk(end - off)
		x := s.promptPanelChunk(panel, ids[off:end])
		if end == len(ids) && wantLogits {
			last = panel.PromptPanelRow(x, end-off-1, H)
		}
		be.Free(x)
	}
	open = false
	panel.PromptPanelEnd()
	s.halStep += len(ids)

	if !wantLogits {
		s.recycleHALToken()
		return nil
	}
	logits, _ := s.halFinalLogits(last, halFullLogits, false, s.useHALQ8Weights(), func() { be.Free(last) })
	s.admitHostStage(HostStageLogitsReadback)
	out := be.Read(logits)
	if out == nil {
		panic(fmt.Sprintf("model: compute backend %s returned unreadable logits", be.Name()))
	}
	s.recycleHALToken()
	return out
}

func (s *Session) promptPanelChunk(panel promptPanelBackend, ids []int) compute.Tensor {
	be := s.Backend
	m, cfg := s.M, s.M.Cfg
	P := len(ids)
	H, hd := cfg.HiddenSize, cfg.HeadDim
	nH, nKV := cfg.NumHeads, cfg.NumKVHeads
	grp := cfg.GroupSize()
	eps := float32(cfg.RMSNormEps)
	scale := cfg.attnScale()
	start := s.halKV.Len()

	embed := m.embedRows()
	rows := make([]float32, P*H)
	for t, id := range ids {
		if id < 0 || (id+1)*H > len(embed) {
			panic(fmt.Sprintf("model: prompt token id %d outside the %d-row embedding table", id, len(embed)/H))
		}
		copy(rows[t*H:(t+1)*H], embed[id*H:(id+1)*H])
	}
	x := s.uploadHostF32([]int{P, H}, rows, compute.MemoryActivation, "hal-prompt-panel-input")
	done := false
	defer func() {
		if !done {
			be.Free(x) // a failed chunk must not strand its residual upload
		}
	}()

	for l := 0; l < cfg.NumLayers; l++ {
		p := func(str string) string { return layerName(l, str) }
		xn := be.RMSNorm(x, s.normWeightHAL(p("input_layernorm.weight")), eps)
		q := panel.PromptPanelMatMul(s.matWeightHAL(p("self_attn.q_proj.weight")), xn, P)
		kRaw := panel.PromptPanelMatMul(s.matWeightHAL(p("self_attn.k_proj.weight")), xn, P)
		v := panel.PromptPanelMatMul(s.matWeightHAL(p("self_attn.v_proj.weight")), xn, P)
		if cfg.AttentionBias {
			be.AddBias(q, s.weightHAL(p("self_attn.q_proj.bias")))
			be.AddBias(kRaw, s.weightHAL(p("self_attn.k_proj.bias")))
			be.AddBias(v, s.weightHAL(p("self_attn.v_proj.bias")))
		}
		qr := panel.PromptPanelRoPE(q, P, start, nH, hd, cfg.RopeTheta)
		kr := panel.PromptPanelRoPE(kRaw, P, start, nKV, hd, cfg.RopeTheta)
		panel.PromptPanelAppendKV(s.halKV, l, kRaw, kr, v, start, P)
		attn := panel.PromptPanelAttention(qr, s.halKV, l, P, start, grp, scale)
		o := panel.PromptPanelMatMul(s.matWeightHAL(p("self_attn.o_proj.weight")), attn, P)
		be.AddInPlace(x, o)

		var xn2, g, u, ff, down compute.Tensor
		if cfg.IsDeepSeekV4() {
			for t := 0; t < P; t++ {
				row := panel.PromptPanelRow(x, t, H)
				if err := s.applyV4ExpertHAL(l, ids[t], row, s.normWeightHAL(p("post_attention_layernorm.weight")), eps); err != nil {
					be.Free(row)
					panic(err)
				}
				panel.PromptPanelSetRow(x, t, H, row)
				be.Free(row)
			}
		} else {
			xn2 = be.RMSNorm(x, s.normWeightHAL(p("post_attention_layernorm.weight")), eps)
			g = panel.PromptPanelMatMul(s.matWeightHAL(p("mlp.gate_proj.weight")), xn2, P)
			u = panel.PromptPanelMatMul(s.matWeightHAL(p("mlp.up_proj.weight")), xn2, P)
			ff = be.SwiGLU(g, u)
			down = panel.PromptPanelMatMul(s.matWeightHAL(p("mlp.down_proj.weight")), ff, P)
			be.AddInPlace(x, down)
		}
		transients := []compute.Tensor{xn, q, kRaw, v, qr, kr, attn, o}
		if !cfg.IsDeepSeekV4() {
			transients = append(transients, xn2, g, u, ff, down)
		}
		for _, t := range transients {
			be.Free(t)
		}
	}
	done = true
	return x
}
