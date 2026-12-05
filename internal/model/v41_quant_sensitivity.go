package model

import (
	"fmt"
	"strings"
)

type V41RequantFormat string

const (
	V41FormatFP8     V41RequantFormat = "FP8"     // 8-bit (E4M3/E5M2) â€” the checkpoint's non-expert family
	V41FormatQ8_0    V41RequantFormat = "Q8_0"    // ~8.5 bpw legacy
	V41FormatQ6_K    V41RequantFormat = "Q6_K"    // ~6.6 bpw
	V41FormatQ5_K    V41RequantFormat = "Q5_K"    // ~5.5 bpw
	V41FormatQ4_K    V41RequantFormat = "Q4_K"    // ~4.5 bpw
	V41FormatFP4     V41RequantFormat = "FP4"     // 4-bit (NVFP4/E2M1) â€” the checkpoint's expert family
	V41FormatIQ3_XXS V41RequantFormat = "IQ3_XXS" // ~3.06 bpw
	V41FormatQ3_K    V41RequantFormat = "Q3_K"    // ~3.4 bpw
	V41FormatIQ2_XXS V41RequantFormat = "IQ2_XXS" // ~2.06 bpw
	V41FormatQ2_K    V41RequantFormat = "Q2_K"    // ~2.6 bpw
)

func v41RequantFormatBits(f V41RequantFormat) (float64, bool) {
	switch f {
	case V41FormatQ8_0:
		return 8.5, true
	case V41FormatFP8:
		return 8.0, true
	case V41FormatQ6_K:
		return 6.5625, true
	case V41FormatQ5_K:
		return 5.5, true
	case V41FormatQ4_K:
		return 4.5, true
	case V41FormatFP4:
		return 4.0, true
	case V41FormatQ3_K:
		return 3.4375, true
	case V41FormatIQ3_XXS:
		return 3.0625, true
	case V41FormatQ2_K:
		return 2.5625, true
	case V41FormatIQ2_XXS:
		return 2.0625, true
	}
	return 0, false
}

type v41SensitiveGroup string

const (
	v41GroupEngramTable v41SensitiveGroup = "engram_table" // *.engram.*.table  (n-gram memory written to residual)
	v41GroupEngramGate  v41SensitiveGroup = "engram_gate"  // *.engram.*.gate*  (learned write gate)
	v41GroupHyperConn   v41SensitiveGroup = "hyper_conn"   // *.hc.* / *.hyper* (Sinkhorn residual combine)
	v41GroupVision      v41SensitiveGroup = "vision_tower" // model.visual.*    (ViT tower)
)

// v41Floor is one row of the floor map: the min-safe format and its rationale.
type v41Floor struct {
	Format V41RequantFormat
	Why    string
}

var v41SensitivityFloors = map[v41SensitiveGroup]v41Floor{
	v41GroupEngramTable: {V41FormatFP8, "Engram n-gram memory is written to the residual via a learned gate; low-bit corruption degrades long-context recall"},
	v41GroupEngramGate:  {V41FormatFP8, "learned Engram write gate; a low-bit gate mis-gates memory writes"},
	v41GroupHyperConn:   {V41FormatFP8, "Sinkhorn-normalized 4-way residual combine; low-bit breaks normalization and logit flow"},
	v41GroupVision:      {V41FormatFP8, "ViT tower sensitivity is outside the safe low-bit set; FP8 floor if retained"},
}

// v41ClassFloors maps every V4TensorClass to its min-safe re-quant floor.
func v41ClassFloors(class V4TensorClass) (v41Floor, bool) {
	switch class {
	case V4ClassRoutedExpert:
		return v41Floor{V41FormatIQ3_XXS, "routed-expert up/gate tolerate ~3-bit; never IQ2_XXS"}, true
	case V4ClassIndexerQK:
		return v41Floor{V41FormatFP4, "indexer QK path: best-512 selection corrupts under low-bit, misrouting attention"}, true
	case V4ClassSharedExpert:
		return v41Floor{V41FormatFP8, "always-active shared expert; low-bit degrades every token"}, true
	case V4ClassAttention:
		return v41Floor{V41FormatFP8, "attention projections incl. MLA latents; hybrid-architecture KLD is sensitive"}, true
	case V4ClassRouter:
		return v41Floor{V41FormatFP8, "router/gate weight: routing flips cost more than weight error"}, true
	case V4ClassDenseFFN:
		return v41Floor{V41FormatIQ3_XXS, "dense-FFN floor; never IQ2_XXS"}, true
	case V4ClassHead:
		return v41Floor{V41FormatFP8, "LM head; never low-bit"}, true
	case V4ClassEmbedding:
		return v41Floor{V41FormatFP8, "token embedding; never low-bit"}, true
	case V4ClassNorm:
		return v41Floor{V41FormatFP8, "norms/layernorms and small biases; never low-bit"}, true
	case V4ClassMTP:
		return v41Floor{V41FormatFP8, "retained MTP/DSpark draft head floor; low-bit collapses self-speculation acceptance"}, true
	case V4ClassVision:
		return v41Floor{V41FormatFP8, "ViT tower floor if retained; otherwise SKIP before the floor is consulted"}, true
	}
	return v41Floor{}, false
}

func classifyV41SensitivityGroup(name string) (v41SensitiveGroup, V4TensorClass, bool) {
	lower := strings.ToLower(name)

	// Vision tower â€” the loader's exact prefix (mirrors classifyV4Tensor).
	if strings.HasPrefix(name, "model.visual.") {
		return v41GroupVision, V4ClassVision, true
	}
	if strings.Contains(lower, "engram") {
		if strings.Contains(lower, "gate") {
			return v41GroupEngramGate, V4ClassRoutedExpert, true
		}
		return v41GroupEngramTable, V4ClassRoutedExpert, true
	}
	// Hyper-connection combine matrices (Sinkhorn residual mix).
	if strings.Contains(lower, ".hc.") || strings.Contains(lower, "hyper_conn") || strings.Contains(lower, "hyperconnection") {
		return v41GroupHyperConn, V4ClassAttention, true
	}

	class, ok := classifyV4Tensor(name)
	if !ok {
		return "", "", false
	}
	return v41SensitiveGroup(class), class, true
}

func v41FloorFor(name string) (v41SensitiveGroup, V4TensorClass, v41Floor, bool) {
	group, class, ok := classifyV41SensitivityGroup(name)
	if !ok {
		return "", "", v41Floor{}, false
	}
	if fl, ok := v41SensitivityFloors[group]; ok {
		return group, class, fl, true
	}
	if class == V4ClassRoutedExpert {
		lower := strings.ToLower(name)
		if strings.Contains(lower, "down") {
			return group, class, v41Floor{V41FormatFP4, "routed-expert down-proj: KLD blowup at low bits; never re-quant below trained FP4"}, true
		}
		return group, class, v41Floor{V41FormatIQ3_XXS, "routed-expert up/gate tolerate ~3-bit; never IQ2_XXS"}, true
	}
	fl, ok := v41ClassFloors(class)
	if !ok {
		return group, class, v41Floor{}, false
	}
	return group, class, fl, true
}

func V41SensitivityFloor(group v41SensitiveGroup) (V41RequantFormat, string, bool) {
	if fl, ok := v41SensitivityFloors[group]; ok {
		return fl.Format, fl.Why, true
	}
	if fl, ok := v41ClassFloors(V4TensorClass(group)); ok {
		return fl.Format, fl.Why, true
	}
	return "", "", false
}

type UnsupportedRequantError struct {
	Tensor   string
	Class    V4TensorClass
	Group    v41SensitiveGroup
	Floor    V41RequantFormat
	Proposed V41RequantFormat
	Why      string
}

func (e *UnsupportedRequantError) Error() string {
	group := string(e.Group)
	if group == "" {
		group = "<unclassified>"
	}
	return "model: DeepSeek V4.1 re-quant admission refused tensor " + e.Tensor +
		" (group " + group + ", proposed " + string(e.Proposed) + "): " + e.Why +
		". The class floor is " + string(e.Floor) +
		"; re-quantizing below it could crush an architecturally sensitive group, so the" +
		" guard fails closed (issue #12932); see docs/deepseek/v4-fp4-quant-support-plan.md."
}

// V41RequantVerdict is the per-tensor re-quant admission result.
type V41RequantVerdict struct {
	Name        string            `json:"name"`
	Group       v41SensitiveGroup `json:"group,omitempty"`
	Class       V4TensorClass     `json:"class,omitempty"`
	Floor       V41RequantFormat  `json:"floor,omitempty"`
	Proposed    V41RequantFormat  `json:"proposed"`
	Disposition V4Disposition     `json:"disposition"`
	Reason      string            `json:"reason,omitempty"`
}

func admitRequantTensor(t V4TensorMeta, proposed V41RequantFormat) (V41RequantVerdict, *UnsupportedRequantError) {
	proposedBits, knownFormat := v41RequantFormatBits(proposed)
	if !knownFormat {
		why := "unknown re-quant format tag " + v4Quote(string(proposed))
		err := &UnsupportedRequantError{Tensor: t.Name, Proposed: proposed, Why: why}
		return V41RequantVerdict{Name: t.Name, Proposed: proposed, Disposition: V4Refuse, Reason: why}, err
	}
	group, class, ok := classifyV41SensitivityGroup(t.Name)
	if !ok {
		why := "unrecognized tensor class for re-quant admission"
		err := &UnsupportedRequantError{Tensor: t.Name, Proposed: proposed, Why: why}
		return V41RequantVerdict{Name: t.Name, Proposed: proposed, Disposition: V4Refuse, Reason: why}, err
	}
	if class == V4ClassVision {
		reason := "multimodal vision tower dropped (text forward never reads it)"
		return V41RequantVerdict{Name: t.Name, Group: group, Class: class, Proposed: proposed, Disposition: V4Skip, Reason: reason}, nil
	}
	_, _, fl, ok := v41FloorFor(t.Name)
	if !ok {
		why := "no declared re-quant floor for group " + string(group)
		err := &UnsupportedRequantError{Tensor: t.Name, Class: class, Group: group, Proposed: proposed, Why: why}
		return V41RequantVerdict{Name: t.Name, Group: group, Class: class, Proposed: proposed, Disposition: V4Refuse, Reason: why}, err
	}
	floorBits, _ := v41RequantFormatBits(fl.Format)
	verdict := V41RequantVerdict{Name: t.Name, Group: group, Class: class, Floor: fl.Format, Proposed: proposed}
	if proposedBits < floorBits {
		why := fmt.Sprintf("proposed %s (%.4f bpw) is below the %s floor (%.4f bpw)", proposed, proposedBits, fl.Format, floorBits)
		err := &UnsupportedRequantError{Tensor: t.Name, Class: class, Group: group, Floor: fl.Format, Proposed: proposed, Why: why}
		verdict.Disposition = V4Refuse
		verdict.Reason = why
		return verdict, err
	}
	verdict.Disposition = V4Admit
	return verdict, nil
}
