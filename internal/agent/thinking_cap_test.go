package agent

import "testing"

func TestThinkingBudgetCapPhases(t *testing.T) {
	routine := []Message{{Role: RoleTool, Name: "grep", Content: "a.go:1"}}
	edit := []Message{{Role: RoleTool, Name: "edit", Content: "ok"}}
	failing := []Message{{Role: RoleTool, Name: "bash", Content: "exit status 1"}}
	for _, tc := range []struct {
		name string
		in   []Message
		want int
	}{
		{"routine", routine, ThinkingCapRoutineBudget},
		{"edit", edit, ThinkingCapWorkBudget},
		{"error", failing, ThinkingCapWorkBudget},
		{"empty", nil, ThinkingCapWorkBudget},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := ThinkingCapBudget(tc.in); got != tc.want {
				t.Fatalf("got %d want %d", got, tc.want)
			}
		})
	}
}

func TestThinkingBudgetCapSampleOpts(t *testing.T) {
	t.Setenv("FAK_THINKING_CAP_MAX_TOKENS", "")
	sp := applySampleOpts(ThinkingCapSampleOpts([]Message{{Role: RoleTool, Name: "read", Content: "x"}})...)
	if sp.ThinkingBudget == nil || *sp.ThinkingBudget != 256 {
		t.Fatalf("budget %v", sp.ThinkingBudget)
	}
	if sp.MaxTokens == nil || *sp.MaxTokens != 1024 {
		t.Fatalf("max tokens %v", sp.MaxTokens)
	}
	t.Setenv("FAK_THINKING_CAP_MAX_TOKENS", "2048")
	sp = applySampleOpts(ThinkingCapSampleOpts(nil)...)
	if *sp.MaxTokens != 2048 || *sp.ThinkingBudget != 512 {
		t.Fatalf("override %v %v", *sp.MaxTokens, *sp.ThinkingBudget)
	}
}

func TestThinkingBudgetCapEnabled(t *testing.T) {
	t.Setenv(ThinkingCapEnv, "")
	if ThinkingCapEnabled() {
		t.Fatal("default must be off")
	}
	t.Setenv(ThinkingCapEnv, "1")
	if !ThinkingCapEnabled() {
		t.Fatal("expected on")
	}
}
