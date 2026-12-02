package agent

import (
	"errors"
	"testing"
)

// TestMaxTokensClampChokePoint is the table over the choke point that every sibling
// site routes through: the stream choke (stream.go), the chat/MaxTokensCap defaults
// (chat.go), the Anthropic and Gemini adapters (via the same ceiling), and the Inkling
// run planner (inkling2_run.go). Each row is one window/prompt/ceiling combination.
func TestMaxTokensClampChokePoint(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name       string
		maxTokens  int
		window     int
		prompt     int
		want       int
		wantSource string
		wantErr    bool
	}{
		{name: "window unknown passes ceiling through", maxTokens: 8192, window: 0, prompt: 5000, want: 8192, wantSource: maxTokensClampWindowUnknown},
		{name: "negative window is unknown", maxTokens: 512, window: -1, prompt: 10, want: 512, wantSource: maxTokensClampWindowUnknown},
		{name: "ceiling fits in room", maxTokens: 1024, window: 8192, prompt: 1000, want: 1024, wantSource: maxTokensClampFits},
		{name: "ceiling exactly fills room", maxTokens: 1000, window: 2000, prompt: 1000, want: 1000, wantSource: maxTokensClampFits},
		{name: "ceiling clamped to room", maxTokens: 32000, window: 8192, prompt: 8000, want: 192, wantSource: maxTokensClampWindow},
		{name: "unset ceiling fits when room is large", maxTokens: 0, window: 8192, prompt: 100, want: 0, wantSource: maxTokensClampFits},
		{name: "unset ceiling bounded by default when room is small", maxTokens: 0, window: 1100, prompt: 1000, want: 100, wantSource: maxTokensClampWindow},
		{name: "negative prompt counts as zero", maxTokens: 4096, window: 2048, prompt: -5, want: 2048, wantSource: maxTokensClampWindow},
		{name: "prompt fills window refuses", maxTokens: 512, window: 4096, prompt: 4096, wantErr: true, wantSource: maxTokensClampWindow},
		{name: "prompt over window refuses", maxTokens: 512, window: 4096, prompt: 5000, wantErr: true, wantSource: maxTokensClampWindow},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got, source, err := clampOutputTokensToWindow(tc.maxTokens, tc.window, tc.prompt)
			if tc.wantErr {
				if !errors.Is(err, ErrContextOverflow) {
					t.Fatalf("err = %v, want ErrContextOverflow", err)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected err: %v", err)
			}
			if got != tc.want || source != tc.wantSource {
				t.Fatalf("clampOutputTokensToWindow(%d,%d,%d) = (%d,%q), want (%d,%q)",
					tc.maxTokens, tc.window, tc.prompt, got, source, tc.want, tc.wantSource)
			}
		})
	}
}

// TestMaxTokensClampPlannerDefaultsUnknownWindow pins that a planner nobody configured
// with a window keeps its historical ceiling and records window_unknown, not a silent fit.
func TestMaxTokensClampPlannerDefaultsUnknownWindow(t *testing.T) {
	t.Parallel()
	p := NewHTTPPlanner("http://127.0.0.1:1", "m", "")
	if p.ContextWindow != 0 {
		t.Fatalf("default ContextWindow = %d, want 0 (unknown)", p.ContextWindow)
	}
	got, source, err := clampOutputTokensToWindow(p.MaxTokens, p.ContextWindow, 100)
	if err != nil || got != p.MaxTokens || source != maxTokensClampWindowUnknown {
		t.Fatalf("got (%d,%q,%v), want (%d,%q,nil)", got, source, err, p.MaxTokens, maxTokensClampWindowUnknown)
	}
}
