package model

import "testing"

func TestV41RoutedExpertTensorClassification(t *testing.T) {
	routed := []string{
		"model.layers.0.ffn.experts.0.w1.weight",
		"model.layers.3.ffn.experts.7.w3.weight",
		"model.layers.1.ffn.experts.2.w2.weight",
		"model.layers.0.mlp.experts.0.gate_proj.weight",
	}
	for _, n := range routed {
		if !isRoutedExpertTensor(n) {
			t.Errorf("isRoutedExpertTensor(%q)=false, want true (must partition as the shardable expert term)", n)
		}
	}
	replicated := []string{
		"model.layers.0.ffn.shared_experts.w1.weight", // always-on shared expert is replicated
		"model.layers.0.ffn.gate.weight",
		"model.layers.0.attn.wq_a.weight",
		"model.embed_tokens.weight",
	}
	for _, n := range replicated {
		if isRoutedExpertTensor(n) {
			t.Errorf("isRoutedExpertTensor(%q)=true, want false (belongs to the replicated remainder)", n)
		}
	}
}

func TestV41RoutedExpertIdentityParses(t *testing.T) {
	cases := []struct {
		name       string
		layer, exp int
	}{
		{"model.layers.0.ffn.experts.0.w1.weight", 0, 0},
		{"model.layers.7.ffn.experts.129.w3.weight", 7, 129},
		{"model.layers.39.ffn.experts.255.w2.weight", 39, 255},
	}
	for _, c := range cases {
		l, e, ok := routedExpertIdentity(c.name)
		if !ok {
			t.Errorf("routedExpertIdentity(%q) ok=false, want (%d,%d)", c.name, c.layer, c.exp)
			continue
		}
		if l != c.layer || e != c.exp {
			t.Errorf("routedExpertIdentity(%q) = (%d,%d), want (%d,%d)", c.name, l, e, c.layer, c.exp)
		}
	}
	if _, _, ok := routedExpertIdentity("model.layers.0.ffn.shared_experts.w1.weight"); ok {
		t.Error("routedExpertIdentity(ffn.shared_experts.w1.weight) ok=true — shared must not parse as routed")
	}
}
