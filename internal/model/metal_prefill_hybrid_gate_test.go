package model

import "testing"

func TestMetalQwen35HybridPrefillOK(t *testing.T) {
	cfg := qwen35HybridQ4KTestCfg() // a real qwen35 hybrid topology the Q8 gate admits

	for _, P := range []int{0, 1, qwen35HybridQBatchMinPrompt - 1, qwen35HybridQBatchMinPrompt, 22, 64} {
		if got, want := metalQwen35HybridPrefillOK(cfg, P), q8Qwen35HybridPrefillOK(cfg, P); got != want {
			t.Errorf("metalQwen35HybridPrefillOK(hybrid, P=%d) = %v, want q8 gate %v", P, got, want)
		}
	}

	if !metalQwen35HybridPrefillOK(cfg, qwen35HybridQBatchMinPrompt) {
		t.Fatalf("hybrid at P=%d should be admitted to the Metal hybrid twin", qwen35HybridQBatchMinPrompt)
	}

	std := cfg
	std.LayerTypes = nil // IsQwen35Hybrid() == false
	if metalQwen35HybridPrefillOK(std, 64) {
		t.Fatalf("non-hybrid model must NOT route to the Metal hybrid twin")
	}
}
