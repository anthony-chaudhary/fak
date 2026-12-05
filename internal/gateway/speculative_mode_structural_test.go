package gateway

import (
	"testing"
)

func TestStructuralSpeculativeSelectorReachesDefaultFrontDoor(t *testing.T) {
	t.Run("structural mtp admits eligible Vulkan route without env", func(t *testing.T) {
		t.Setenv("FAK_SPECULATIVE", "")
		t.Setenv("SPECULATIVE", "")
		cfg := gatewayNGramEligibleConfig()
		cfg.SpeculativeMode = "mtp"
		if shouldEnableNGramSpeculative(cfg) {
			t.Fatal("structural mtp wrongly admitted the ngram route")
		}
		ngram := gatewayNGramEligibleConfig()
		ngram.SpeculativeMode = "ngram"
		if !shouldEnableNGramSpeculative(ngram) {
			t.Fatal("structural ngram did not admit the eligible Vulkan Qwen hybrid route without env")
		}
	})

	t.Run("env overrides structural selector", func(t *testing.T) {
		t.Setenv("FAK_SPECULATIVE", "ngram")
		t.Setenv("SPECULATIVE", "")
		cfg := gatewayNGramEligibleConfig()
		cfg.SpeculativeMode = "mtp"
		if !shouldEnableNGramSpeculative(cfg) {
			t.Fatal("FAK_SPECULATIVE=ngram did not override structural mtp")
		}

		t.Setenv("FAK_SPECULATIVE", "mtp")
		cfg = gatewayNGramEligibleConfig()
		cfg.SpeculativeMode = "ngram"
		if shouldEnableNGramSpeculative(cfg) {
			t.Fatal("FAK_SPECULATIVE=mtp did not override structural ngram")
		}
	})

	t.Run("empty structural selector and no env stays ordinary", func(t *testing.T) {
		t.Setenv("FAK_SPECULATIVE", "")
		t.Setenv("SPECULATIVE", "")
		cfg := gatewayNGramEligibleConfig()
		if shouldEnableNGramSpeculative(cfg) {
			t.Fatal("empty selector admitted a route with no env override")
		}
	})

	t.Run("conflicting env preserves the historical OR semantics", func(t *testing.T) {
		t.Setenv("FAK_SPECULATIVE", "mtp")
		t.Setenv("SPECULATIVE", "ngram")
		cfg := gatewayNGramEligibleConfig()
		cfg.SpeculativeMode = "ngram"
		if !shouldEnableNGramSpeculative(cfg) {
			t.Fatal("conflicting env changed the existing ngram OR semantics")
		}
	})
}
