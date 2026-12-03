package agent

import (
	"slices"
	"testing"
)

func TestErgoReasoningParserRegistration(t *testing.T) {
	p, ok := LookupReasoningParser(ReasoningParserErgo)
	if !ok || p == nil {
		t.Fatalf("LookupReasoningParser(%q) = (%v, %v), want found", ReasoningParserErgo, p, ok)
	}
	pUpper, ok := LookupReasoningParser("  ERGO  ")
	if !ok || pUpper == nil {
		t.Fatalf("LookupReasoningParser(\"  ERGO  \") not found")
	}
	if !slices.Contains(ValidReasoningParsers(), ReasoningParserErgo) {
		t.Errorf("ValidReasoningParsers() = %v, want to contain %q", ValidReasoningParsers(), ReasoningParserErgo)
	}

	selected := SelectReasoningParser(ReasoningParserErgo)
	r1, c1 := p("<ctrl1>think<ctrl2>ans")
	r2, c2 := selected("<ctrl1>think<ctrl2>ans")
	if r1 != "think" || c1 != "ans" || r1 != r2 || c1 != c2 {
		t.Errorf("ergo selector mismatch: lookup=(%q,%q), select=(%q,%q)", r1, c1, r2, c2)
	}
}

func TestErgoSplitReasoning(t *testing.T) {
	cases := []struct {
		name          string
		in            string
		wantReasoning string
		wantContent   string
	}{
		{
			name:          "open and close",
			in:            "<ctrl1>the quick<ctrl2>now",
			wantReasoning: "the quick",
			wantContent:   "now",
		},
		{
			name:          "open and close with turn end",
			in:            "<ctrl1>\nstep 1\n<ctrl2>\nfinal answer\n<ctrl100>ignored",
			wantReasoning: "step 1",
			wantContent:   "final answer",
		},
		{
			name:          "close only (pre-seeded ctrl1)",
			in:            "brown fox<ctrl2>jumps over",
			wantReasoning: "brown fox",
			wantContent:   "jumps over",
		},
		{
			name:          "unclosed ctrl1 (streaming)",
			in:            "<ctrl1>still thinking",
			wantReasoning: "still thinking",
			wantContent:   "",
		},
		{
			name:          "unclosed ctrl1 with eos",
			in:            "<ctrl1>cut off<eos>trailing",
			wantReasoning: "cut off",
			wantContent:   "",
		},
		{
			name:          "empty reasoning block",
			in:            "<ctrl1><ctrl2>answer",
			wantReasoning: "",
			wantContent:   "answer",
		},
		{
			name:          "non-ergo passthrough preserves exact bytes",
			in:            "  plain text with <think>tag</think>  ",
			wantReasoning: "",
			wantContent:   "  plain text with <think>tag</think>  ",
		},
		{
			name:          "empty input",
			in:            "",
			wantReasoning: "",
			wantContent:   "",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			gotReasoning, gotContent := splitErgoReasoning(tc.in)
			if gotReasoning != tc.wantReasoning {
				t.Errorf("reasoning = %q, want %q", gotReasoning, tc.wantReasoning)
			}
			if gotContent != tc.wantContent {
				t.Errorf("content = %q, want %q", gotContent, tc.wantContent)
			}
		})
	}
}

func TestErgoToolCallParser(t *testing.T) {
	offered := NewOfferedTools([]ToolDef{
		{Type: "function", Function: ToolDefFunction{Name: "get_weather"}},
		{Type: "function", Function: ToolDefFunction{Name: "search_kb"}},
	})

	t.Run("single tool call", func(t *testing.T) {
		msg := Message{
			Role:    "assistant",
			Content: `Checking now<ctrl3>{"name":"get_weather","arguments":{"city":"Seattle"}}<ctrl4>`,
		}
		got := LiftTextToolCalls(msg, offered)
		if got.Content != "Checking now" {
			t.Errorf("content = %q, want %q", got.Content, "Checking now")
		}
		if len(got.ToolCalls) != 1 {
			t.Fatalf("len(ToolCalls) = %d, want 1", len(got.ToolCalls))
		}
		if got.ToolCalls[0].Function.Name != "get_weather" {
			t.Errorf("name = %q, want get_weather", got.ToolCalls[0].Function.Name)
		}
		if got.ToolCalls[0].Function.Arguments != `{"city":"Seattle"}` {
			t.Errorf("arguments = %q, want %q", got.ToolCalls[0].Function.Arguments, `{"city":"Seattle"}`)
		}
	})

	t.Run("multiple tool calls interleaved with text", func(t *testing.T) {
		msg := Message{
			Role: "assistant",
			Content: `First<ctrl3>{"name":"get_weather","arguments":{"city":"NYC"}}<ctrl4>` +
				` then <ctrl3>{"name":"search_kb","arguments":{"q":"ergo"}}<ctrl4>`,
		}
		got := LiftTextToolCalls(msg, offered)
		if len(got.ToolCalls) != 2 {
			t.Fatalf("len(ToolCalls) = %d, want 2", len(got.ToolCalls))
		}
		if got.ToolCalls[0].Function.Name != "get_weather" || got.ToolCalls[1].Function.Name != "search_kb" {
			t.Errorf("names = (%q, %q), want (get_weather, search_kb)",
				got.ToolCalls[0].Function.Name, got.ToolCalls[1].Function.Name)
		}
		if got.Content != "First then" {
			t.Errorf("content = %q, want %q", got.Content, "First then")
		}
	})

	t.Run("unclosed ctrl3 fails closed", func(t *testing.T) {
		in := `partial <ctrl3>{"name":"get_weather","arguments":{"city":"NY`
		got := LiftTextToolCalls(Message{Role: "assistant", Content: in}, offered)
		if len(got.ToolCalls) != 0 {
			t.Fatalf("len(ToolCalls) = %d, want 0", len(got.ToolCalls))
		}
		if got.Content != in {
			t.Errorf("content = %q, want untouched %q", got.Content, in)
		}
	})

	t.Run("malformed json fails closed", func(t *testing.T) {
		in := `<ctrl3>{"name":"get_weather","arguments":{oops}<ctrl4>`
		got := LiftTextToolCalls(Message{Role: "assistant", Content: in}, offered)
		if len(got.ToolCalls) != 0 {
			t.Fatalf("len(ToolCalls) = %d, want 0", len(got.ToolCalls))
		}
		if got.Content != in {
			t.Errorf("content = %q, want untouched %q", got.Content, in)
		}
	})

	t.Run("framing token inside call fails closed", func(t *testing.T) {
		in := `<ctrl3>{"name":"get_weather","arguments":{"city":"<ctrl100>"}}<ctrl4>`
		got := LiftTextToolCalls(Message{Role: "assistant", Content: in}, offered)
		if len(got.ToolCalls) != 0 {
			t.Fatalf("len(ToolCalls) = %d, want 0", len(got.ToolCalls))
		}
		if got.Content != in {
			t.Errorf("content = %q, want untouched %q", got.Content, in)
		}
	})

	t.Run("non-ergo passthrough", func(t *testing.T) {
		in := "Just a normal response with no tool calls."
		got := LiftTextToolCalls(Message{Role: "assistant", Content: in}, offered)
		if len(got.ToolCalls) != 0 || got.Content != in {
			t.Errorf("got = (%q, %d calls), want (%q, 0 calls)", got.Content, len(got.ToolCalls), in)
		}
	})
}
