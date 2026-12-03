package policy

import "testing"

func TestEvaluateEOSGuard(t *testing.T) {
	tests := []struct {
		name       string
		state      EOSGuardState
		wantAction EOSTokenAction
	}{
		{
			name:       "thinking mode always keeps as text",
			state:      EOSGuardState{InThinking: true, TokensInOpenBlock: 20},
			wantAction: EOSActionKeepAsText,
		},
		{
			name:       "open fence with 4 tokens keeps as text",
			state:      EOSGuardState{OpenFence: true, TokensInOpenBlock: 4},
			wantAction: EOSActionKeepAsText,
		},
		{
			name:       "open tag with 1 token keeps as text",
			state:      EOSGuardState{OpenTag: true, TokensInOpenBlock: 1},
			wantAction: EOSActionKeepAsText,
		},
		{
			name:       "open fence with 5 tokens stops",
			state:      EOSGuardState{OpenFence: true, TokensInOpenBlock: 5},
			wantAction: EOSActionStop,
		},
		{
			name:       "no open fence or tag stops",
			state:      EOSGuardState{TokensInOpenBlock: 2},
			wantAction: EOSActionStop,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := EvaluateEOSGuard(tc.state)
			if got.Action != tc.wantAction {
				t.Fatalf("got action %q (%s), want %q", got.Action, got.Reason, tc.wantAction)
			}
		})
	}
}

func TestHasOpenFenceOrTag(t *testing.T) {
	fence, tag := HasOpenFenceOrTag("```go\nfmt.Println()")
	if !fence || tag {
		t.Fatalf("expected openFence=true, openTag=false; got fence=%v tag=%v", fence, tag)
	}

	fence, tag = HasOpenFenceOrTag("```go\nfmt.Println()\n```\n<tool_call>{\"a\":1}")
	if fence || !tag {
		t.Fatalf("expected openFence=false, openTag=true; got fence=%v tag=%v", fence, tag)
	}

	fence, tag = HasOpenFenceOrTag("<tool_call>ok</tool_call>")
	if fence || tag {
		t.Fatalf("expected both false; got fence=%v tag=%v", fence, tag)
	}
}
