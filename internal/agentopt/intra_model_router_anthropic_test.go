package agentopt

import "testing"

func TestClampAnthropicThinkingBudget(t *testing.T) {
	if got := ClampAnthropicThinkingBudget(0); got != 0 {
		t.Fatalf("ClampAnthropicThinkingBudget(0) = %d, want 0", got)
	}
	if got := ClampAnthropicThinkingBudget(-5); got != 0 {
		t.Fatalf("ClampAnthropicThinkingBudget(-5) = %d, want 0", got)
	}
	if got := ClampAnthropicThinkingBudget(256); got != 1024 {
		t.Fatalf("ClampAnthropicThinkingBudget(256) = %d, want 1024", got)
	}
	if got := ClampAnthropicThinkingBudget(1024); got != 1024 {
		t.Fatalf("ClampAnthropicThinkingBudget(1024) = %d, want 1024", got)
	}
	if got := ClampAnthropicThinkingBudget(2048); got != 2048 {
		t.Fatalf("ClampAnthropicThinkingBudget(2048) = %d, want 2048", got)
	}
}

func TestAdjustAnthropicMaxTokens(t *testing.T) {
	if got := AdjustAnthropicMaxTokens(100, 0); got != 100 {
		t.Fatalf("AdjustAnthropicMaxTokens(100, 0) = %d, want 100", got)
	}
	if got := AdjustAnthropicMaxTokens(100, 256); got != 257 {
		t.Fatalf("AdjustAnthropicMaxTokens(100, 256) = %d, want 257", got)
	}
	if got := AdjustAnthropicMaxTokens(1024, 1024); got != 1025 {
		t.Fatalf("AdjustAnthropicMaxTokens(1024, 1024) = %d, want 1025", got)
	}
	if got := AdjustAnthropicMaxTokens(4096, 1024); got != 4096 {
		t.Fatalf("AdjustAnthropicMaxTokens(4096, 1024) = %d, want 4096", got)
	}
}

func TestAnthropicThinkingBudget(t *testing.T) {
	router := NewIntraModelEffortRouter()
	if got := router.AnthropicThinkingBudget(EffortLow); got != 1024 {
		t.Fatalf("AnthropicThinkingBudget(EffortLow) = %d, want 1024", got)
	}
	if got := router.AnthropicThinkingBudget(EffortMedium); got != 1024 {
		t.Fatalf("AnthropicThinkingBudget(EffortMedium) = %d, want 1024", got)
	}
	if got := router.AnthropicThinkingBudget(EffortHigh); got != 2048 {
		t.Fatalf("AnthropicThinkingBudget(EffortHigh) = %d, want 2048", got)
	}
	if got := router.AnthropicThinkingBudget(EffortNone); got != 0 {
		t.Fatalf("AnthropicThinkingBudget(EffortNone) = %d, want 0", got)
	}
	custom := NewIntraModelEffortRouter(WithCustomBudget(EffortLow, 512))
	if got := custom.AnthropicThinkingBudget(EffortLow); got != 1024 {
		t.Fatalf("custom AnthropicThinkingBudget(EffortLow) = %d, want 1024", got)
	}
}
