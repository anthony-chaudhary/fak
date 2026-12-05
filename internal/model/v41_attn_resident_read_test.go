package model

import (
	"math"
	"testing"
)

func v41MoveProjToResidentKQuant(m *Model, l int, leaf string, shape []int, raw []byte, kind kQuantKind) {
	name := layerName(l, leaf)
	delete(m.manifest, name)
	if m.kqw == nil {
		m.kqw = map[string]*kQuantTensor{}
	}
	m.kqw[name] = quantizeKQuantFromRaw(raw, shape[0], shape[1], kind)
}

var v41AttnLeaves = []string{
	"attn.wq_a.weight",
	"attn.wq_b.weight",
	"attn.wkv.weight",
	"attn.wo_a.weight",
	"attn.wo_b.weight",
	"ffn.gate.weight",
	"ffn.shared_experts.w1.weight",
	"ffn.shared_experts.w3.weight",
	"ffn.shared_experts.w2.weight",
}

func v41ProjectionShape(t *testing.T, m *Model, leaf string) []int {
	t.Helper()
	cfg := m.Cfg
	H := cfg.HiddenSize
	qHeadDim := cfg.NumHeads * cfg.HeadDim
	oDim := cfg.OLoraRank * cfg.OGroups
	switch leaf {
	case "attn.wq_a.weight":
		return []int{cfg.QLoraRank, H}
	case "attn.wq_b.weight":
		return []int{qHeadDim, cfg.QLoraRank}
	case "attn.wkv.weight":
		return []int{v41KVLoraRankReduced(cfg), H}
	case "attn.wo_a.weight":
		return []int{cfg.OLoraRank, qHeadDim}
	case "attn.wo_b.weight":
		return []int{H, oDim}
	case "ffn.gate.weight":
		return []int{cfg.NumExperts, H}
	case "ffn.shared_experts.w1.weight", "ffn.shared_experts.w3.weight":
		return []int{cfg.MoEIntermediateSize, H}
	case "ffn.shared_experts.w2.weight":
		return []int{H, cfg.MoEIntermediateSize}
	}
	t.Fatalf("v41ProjectionShape: unknown leaf %s", leaf)
	return nil
}

func TestV41AttnResidentRead(t *testing.T) {
	m := v41ReducedModel(t)

	for _, leaf := range v41AttnLeaves {
		shape := v41ProjectionShape(t, m, leaf)
		raw := v41ResidentQ8Raw(shape[0], shape[1])
		v41MoveProjToResidentKQuant(m, 0, leaf, shape, raw, kindQ8_0)
	}
	for _, leaf := range v41AttnLeaves {
		if m.has(layerName(0, leaf)) {
			t.Fatalf("resident fixture still carries an f32 manifest entry for %s; the read is not exercised", leaf)
		}
	}

	if err := m.v41ForwardAdmitted(); err != nil {
		t.Fatalf("resident-projection admission error = %v, want nil", err)
	}

	act, err := m.forwardV41([]int{1, 3}, nil)
	if err != nil {
		t.Fatalf("resident-projection forward error = %v, want nil", err)
	}
	if len(act.Logits) != 2 {
		t.Fatalf("forward produced %d logit rows, want 2", len(act.Logits))
	}
	for r, row := range act.Logits {
		for i, v := range row {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("logits[%d][%d] = %v, want finite", r, i, v)
			}
		}
	}
}
