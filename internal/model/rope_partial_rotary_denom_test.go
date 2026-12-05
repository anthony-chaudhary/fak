package model

import (
	"math"
	"testing"
)

func TestInvFreqDenomIsTheRotaryDimForEveryPartialRotaryFamily(t *testing.T) {
	cfg := Config{
		HiddenSize: 64, NumLayers: 2, NumHeads: 4, NumKVHeads: 4, HeadDim: 16,
		RopeTheta: 10000, PartialRotaryFactor: 0.25,
	}
	if cfg.IsQwen35Hybrid() || cfg.isMiniMax() {
		t.Fatal("fixture drifted into the Qwen3.5/MiniMax branch; it must exercise the fall-through")
	}
	if cfg.usesMLAMoELayout() {
		t.Fatal("fixture drifted into the MLA/MoE branch; it must exercise the fall-through")
	}
	if got, want := cfg.rotaryDim(), 4; got != want {
		t.Fatalf("rotaryDim() = %d, want %d", got, want)
	}
	if got, want := cfg.invFreqDenom(), cfg.rotaryDim(); got != want {
		t.Fatalf("invFreqDenom() = %d, want the rotary dim %d (denominating by head_dim %d makes every frequency too high)", got, want, cfg.HeadDim)
	}

	inv := invFreq(cfg, 0)
	if len(inv) != cfg.rotaryDim()/2 {
		t.Fatalf("inv_freq length %d, want rotary_dim/2 = %d", len(inv), cfg.rotaryDim()/2)
	}
	for j := range inv {
		want := 1.0 / math.Pow(cfg.RopeTheta, float64(2*j)/float64(cfg.rotaryDim()))
		if math.Abs(inv[j]-want) > 1e-12 {
			t.Fatalf("inv_freq[%d] = %.17g, want %.17g (HF: 1/theta^(2j/rotary_dim))", j, inv[j], want)
		}
	}
	if len(inv) < 2 {
		t.Fatalf("fixture too small to observe the divergence: %d frequencies", len(inv))
	}
	if headDimTable := 1.0 / math.Pow(cfg.RopeTheta, 2.0/float64(cfg.HeadDim)); math.Abs(inv[1]-headDimTable) < 1e-9 {
		t.Fatalf("inv_freq[1] = %.17g matches the head_dim-denominated table %.17g: invFreqDenom regressed to HeadDim", inv[1], headDimTable)
	}
}

func TestInvFreqDenomIsUnchangedForFullRotary(t *testing.T) {
	for _, prf := range []float64{0, -1, 1, 1.5} {
		cfg := Config{
			HiddenSize: 64, NumLayers: 2, NumHeads: 4, NumKVHeads: 4, HeadDim: 16,
			RopeTheta: 10000, PartialRotaryFactor: prf,
		}
		if got := cfg.invFreqDenom(); got != cfg.HeadDim {
			t.Fatalf("partial_rotary_factor %v: invFreqDenom() = %d, want head_dim %d unchanged", prf, got, cfg.HeadDim)
		}
	}
}

func TestInvFreqDenomKeepsItsBranchOrder(t *testing.T) {
	mla := Config{ModelType: "deepseek2", HeadDim: 24, QKRopeHeadDim: 8, RopeTheta: 10000}
	if !mla.usesMLAMoELayout() {
		t.Fatal("fixture is not an MLA/MoE layout; it cannot exercise the MLA branch")
	}
	if got := mla.invFreqDenom(); got != 8 {
		t.Fatalf("MLA invFreqDenom() = %d, want qk_rope_head_dim 8", got)
	}

	both := Config{
		ModelType: "deepseek2", HeadDim: 24, QKRopeHeadDim: 8, RopeTheta: 10000,
		PartialRotaryFactor: 0.5, LayerTypes: []string{"linear_attention"},
	}
	if !both.IsQwen35Hybrid() || !both.usesMLAMoELayout() {
		t.Fatalf("fixture must satisfy BOTH branches: qwen35=%v mla=%v", both.IsQwen35Hybrid(), both.usesMLAMoELayout())
	}
	if got, want := both.invFreqDenom(), both.rotaryDim(); got != want {
		t.Fatalf("invFreqDenom() = %d, want the rotary dim %d: the Qwen3.5/MiniMax branch must win over the MLA branch", got, want)
	}
	if both.rotaryDim() == both.QKRopeHeadDim {
		t.Fatal("fixture cannot distinguish the two branches: rotary_dim equals qk_rope_head_dim")
	}
}
