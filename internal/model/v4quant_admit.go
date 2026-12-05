package model

import (
	"fmt"
	"sort"
	"strings"
)

type V4Precision string

const (
	// V4FP4 — 4-bit (NVFP4/E2M1) weights: routed MoE experts and the indexer QK path.
	V4FP4 V4Precision = "FP4"
	V4FP8 V4Precision = "FP8"
	// V4High — kept at bf16/f16/f32: norms, layernorms, embeddings, correction bias.
	V4High V4Precision = "HIGH"
	// V4PrecisionUnknown — an unplaceable dtype. Never admissible; forces fail-closed.
	V4PrecisionUnknown V4Precision = "UNKNOWN"
)

func v4DtypePrecision(dtype string) V4Precision {
	switch strings.ToUpper(strings.TrimSpace(dtype)) {
	case "F8_E4M3", "F8_E5M2", "FP8", "E4M3", "E5M2":
		return V4FP8
	case "F4_E2M1", "E2M1", "FP4", "NVFP4", "MXFP4":
		return V4FP4
	case "BF16", "F16", "F32", "F64", "FP16", "FP32":
		return V4High
	}
	return V4PrecisionUnknown
}

type V4TensorClass string

const (
	V4ClassRoutedExpert V4TensorClass = "routed_expert" // .mlp.experts.<e>.{gate,up,down}_proj.weight → FP4
	V4ClassIndexerQK    V4TensorClass = "indexer_qk"    // .self_attn.indexer.{wq_b,wk,weights_proj}   → FP4
	V4ClassSharedExpert V4TensorClass = "shared_expert" // .mlp.shared_experts.*.weight                → FP8
	V4ClassAttention    V4TensorClass = "attention"     // q/k/v/o + MLA q_a/q_b/kv_a_proj_with_mqa/kv_b→ FP8
	V4ClassRouter       V4TensorClass = "router"        // .mlp.gate.weight                            → FP8
	V4ClassDenseFFN     V4TensorClass = "dense_ffn"     // dense-layer .mlp.{gate,up,down}_proj.weight  → FP8
	V4ClassHead         V4TensorClass = "head"          // lm_head.weight (untied FP8, or tied HIGH)   → FP8/HIGH
	V4ClassEmbedding    V4TensorClass = "embedding"     // *.embed_tokens.weight                       → HIGH
	V4ClassNorm         V4TensorClass = "norm"          // *_norm, *_layernorm, indexer.k_norm, biases → HIGH/FP8
	V4ClassMTP          V4TensorClass = "mtp"           // mtp.* speculative-decode head (dropped)     → SKIP
	V4ClassVision       V4TensorClass = "vision"        // model.visual.* multimodal tower (dropped)   → SKIP
)

func v4ExpectedPrecisions(class V4TensorClass) []V4Precision {
	switch class {
	case V4ClassRoutedExpert, V4ClassIndexerQK:
		return []V4Precision{V4FP4}
	case V4ClassSharedExpert, V4ClassAttention, V4ClassRouter, V4ClassDenseFFN:
		return []V4Precision{V4FP8}
	case V4ClassHead:
		return []V4Precision{V4FP8, V4High}
	case V4ClassNorm:
		return []V4Precision{V4High, V4FP8}
	case V4ClassEmbedding:
		return []V4Precision{V4High}
	case V4ClassMTP:
		return []V4Precision{V4FP8, V4High}
	case V4ClassVision:
		// Vision tower is always dropped at load; its dtype is never asserted.
		return nil
	}
	return nil
}

func classifyV4Tensor(name string) (V4TensorClass, bool) {
	switch {
	case strings.HasPrefix(name, "model.visual."):
		return V4ClassVision, true
	case strings.HasPrefix(name, "mtp."):
		return V4ClassMTP, true

	case strings.Contains(name, ".self_attn.indexer."):
		if strings.Contains(name, "_norm") {
			return V4ClassNorm, true
		}
		return V4ClassIndexerQK, true

	// Routed MoE experts (FP4) — checked before shared_experts and dense FFN.
	case strings.Contains(name, ".mlp.experts."), strings.Contains(name, ".ffn.experts."):
		return V4ClassRoutedExpert, true
	case strings.Contains(name, ".mlp.shared_experts."), strings.Contains(name, ".ffn.shared_experts."):
		return V4ClassSharedExpert, true

	case strings.HasSuffix(name, ".mlp.gate.weight"), strings.HasSuffix(name, ".ffn.gate.weight"):
		return V4ClassRouter, true

	// Dense-layer FFN (the first n_dense_layers) — non-expert gate/up/down (FP8).
	case strings.HasSuffix(name, ".mlp.gate_proj.weight"),
		strings.HasSuffix(name, ".mlp.up_proj.weight"),
		strings.HasSuffix(name, ".mlp.down_proj.weight"):
		return V4ClassDenseFFN, true

	// Attention projections including MLA latents (FP8).
	case strings.HasSuffix(name, ".self_attn.q_proj.weight"),
		strings.HasSuffix(name, ".self_attn.k_proj.weight"),
		strings.HasSuffix(name, ".self_attn.v_proj.weight"),
		strings.HasSuffix(name, ".self_attn.o_proj.weight"),
		strings.HasSuffix(name, ".self_attn.q_a_proj.weight"),
		strings.HasSuffix(name, ".self_attn.q_b_proj.weight"),
		strings.HasSuffix(name, ".self_attn.kv_a_proj_with_mqa.weight"),
		strings.HasSuffix(name, ".self_attn.kv_b_proj.weight"):
		return V4ClassAttention, true

	// LM head (untied FP8, or tied to the embedding at high precision).
	case name == "lm_head.weight", strings.HasSuffix(name, ".lm_head.weight"):
		return V4ClassHead, true

	// Token embedding matrix — kept high precision.
	case strings.HasSuffix(name, "embed_tokens.weight"):
		return V4ClassEmbedding, true

	// Norms, layernorms, and small bias vectors — kept high precision (or FP8).
	case strings.HasSuffix(name, "_norm.weight"),
		strings.HasSuffix(name, "_layernorm.weight"),
		strings.HasSuffix(name, ".norm.weight"),
		strings.HasSuffix(name, "e_score_correction_bias"),
		strings.HasSuffix(name, ".bias"):
		return V4ClassNorm, true
	}
	return "", false
}

type V4TensorMeta struct {
	Name  string `json:"name"`
	Dtype string `json:"dtype"`
	Shape []int  `json:"shape,omitempty"`
}

// V4Disposition is the closed outcome the admission gate returns for one tensor.
type V4Disposition string

const (
	// V4Admit — recognized class whose declared dtype is within the class's allow-set.
	V4Admit V4Disposition = "ADMIT"
	// V4Skip — recognized but intentionally not loaded (the MTP/nextn module).
	V4Skip   V4Disposition = "SKIP"
	V4Refuse V4Disposition = "REFUSE"
)

// V4TensorVerdict is the per-tensor admission result.
type V4TensorVerdict struct {
	Name        string        `json:"name"`
	Class       V4TensorClass `json:"class,omitempty"`
	Precision   V4Precision   `json:"precision"`
	Disposition V4Disposition `json:"disposition"`
	Reason      string        `json:"reason,omitempty"`
}

type UnsupportedFP4TensorError struct {
	// Tensor is the offending tensor name.
	Tensor string
	// Dtype is the precision tag the checkpoint declared for it.
	Dtype string
	// Class is the class it was placed in, or "" if it could not be classified.
	Class V4TensorClass
	Why   string
}

func (e *UnsupportedFP4TensorError) Error() string {
	class := string(e.Class)
	if class == "" {
		class = "<unclassified>"
	}
	return "model: DeepSeek V4 quant admission refused tensor " + e.Tensor +
		" (dtype " + e.Dtype + ", class " + class + "): " + e.Why +
		". Admitting it could silently mis-load a mixed-FP4/FP8 checkpoint, so the loader" +
		" fails closed (issue #3019); see docs/deepseek/v4-fp4-quant-support-plan.md."
}

func admitV4Tensor(t V4TensorMeta) (V4TensorVerdict, *UnsupportedFP4TensorError) {
	prec := v4DtypePrecision(t.Dtype)
	class, ok := classifyV4Tensor(t.Name)
	if !ok {
		why := "unrecognized tensor class"
		if prec == V4FP4 {
			// The exact property the acceptance names: an FP4 tensor we cannot place.
			why = "unrecognized FP4 tensor class"
		}
		err := &UnsupportedFP4TensorError{Tensor: t.Name, Dtype: t.Dtype, Why: why}
		return V4TensorVerdict{Name: t.Name, Precision: prec, Disposition: V4Refuse, Reason: why}, err
	}
	if class == V4ClassVision || (class == V4ClassMTP && !RetainMTP) {
		reason := "MTP speculative-decode head dropped by default (retain via RetainMTP)"
		if class == V4ClassVision {
			reason = "multimodal vision tower dropped (text forward never reads it)"
		}
		return V4TensorVerdict{Name: t.Name, Class: class, Precision: prec, Disposition: V4Skip,
			Reason: reason}, nil
	}
	if prec == V4PrecisionUnknown {
		why := "unknown dtype tag " + v4Quote(t.Dtype)
		err := &UnsupportedFP4TensorError{Tensor: t.Name, Dtype: t.Dtype, Class: class, Why: why}
		return V4TensorVerdict{Name: t.Name, Class: class, Precision: prec, Disposition: V4Refuse, Reason: why}, err
	}
	allowed := v4ExpectedPrecisions(class)
	if !v4PrecisionAllowed(prec, allowed) {
		why := fmt.Sprintf("class %s expects %s, got %s", class, v4JoinPrecisions(allowed), prec)
		err := &UnsupportedFP4TensorError{Tensor: t.Name, Dtype: t.Dtype, Class: class, Why: why}
		return V4TensorVerdict{Name: t.Name, Class: class, Precision: prec, Disposition: V4Refuse, Reason: why}, err
	}
	return V4TensorVerdict{Name: t.Name, Class: class, Precision: prec, Disposition: V4Admit}, nil
}

func v4PrecisionAllowed(p V4Precision, allowed []V4Precision) bool {
	for _, a := range allowed {
		if a == p {
			return true
		}
	}
	return false
}

func v4JoinPrecisions(ps []V4Precision) string {
	if len(ps) == 0 {
		return "(none)"
	}
	parts := make([]string, len(ps))
	for i, p := range ps {
		parts[i] = string(p)
	}
	return strings.Join(parts, "|")
}

func v4Quote(s string) string { return "\"" + s + "\"" }

type V4AdmitReport struct {
	Model        string                     `json:"model,omitempty"`
	TotalTensors int                        `json:"total_tensors"`
	Admitted     int                        `json:"admitted"`
	Skipped      int                        `json:"skipped"`
	ClassCounts  map[V4TensorClass]int      `json:"class_counts"`
	ClassPrec    map[V4TensorClass][]string `json:"class_precisions"`
	OK           bool                       `json:"ok"`
	Refusal      *V4TensorVerdict           `json:"refusal,omitempty"`
}

func AdmitV4Checkpoint(model string, tensors []V4TensorMeta) (V4AdmitReport, error) {
	rep := V4AdmitReport{
		Model:        model,
		TotalTensors: len(tensors),
		ClassCounts:  map[V4TensorClass]int{},
		ClassPrec:    map[V4TensorClass][]string{},
		OK:           true,
	}
	seenPrec := map[V4TensorClass]map[V4Precision]bool{}
	for _, t := range tensors {
		v, err := admitV4Tensor(t)
		if err != nil {
			verdict := v
			rep.OK = false
			rep.Refusal = &verdict
			return rep, err
		}
		switch v.Disposition {
		case V4Skip:
			rep.Skipped++
			rep.ClassCounts[v.Class]++
		case V4Admit:
			rep.Admitted++
			rep.ClassCounts[v.Class]++
			if seenPrec[v.Class] == nil {
				seenPrec[v.Class] = map[V4Precision]bool{}
			}
			seenPrec[v.Class][v.Precision] = true
		}
	}
	for class, precs := range seenPrec {
		list := make([]string, 0, len(precs))
		for p := range precs {
			list = append(list, string(p))
		}
		sort.Strings(list)
		rep.ClassPrec[class] = list
	}
	return rep, nil
}
