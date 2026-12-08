package agent

import (
	"context"
	"encoding/json"
	"errors"
	"strconv"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"reflect"
)

// fak-test:runtime fast est=2ms
func TestTruncatedToolCallFeedbackWording(t *testing.T) {
	t.Run("payload_bytes_recorded_before_fragment_cap", func(t *testing.T) {
		payload := `{"name":"write_file","args":{"content":"` + strings.Repeat("x", 5000)
		comp := &Completion{
			FinishReason: "length",
			Message:      Message{Role: RoleAssistant, Content: "<tool_call>" + payload},
			Usage:        Usage{CompletionTokens: 8192},
		}
		sig, err := TruncatedToolCall(comp)
		if !errors.Is(err, ErrTruncatedToolCall) {
			t.Fatalf("err = %v, want ErrTruncatedToolCall", err)
		}
		if sig.PayloadBytes != len(payload) {
			t.Fatalf("PayloadBytes = %d, want full payload %d", sig.PayloadBytes, len(payload))
		}
		if len(sig.Fragment) != fragmentCap {
			t.Fatalf("Fragment = %d bytes, want capped at %d", len(sig.Fragment), fragmentCap)
		}
	})

	t.Run("args_heavy_length_splits_and_says_not_repairable", func(t *testing.T) {
		sig := TruncatedToolCallSignal{ToolName: "write_file", FinishReason: "length", OutputTokens: 8192, PayloadBytes: 20000}
		fb := sig.Feedback().Content
		for _, want := range []string{
			"cut off at the output limit (finish_reason=length) after 8192 tokens",
			`the "write_file" arguments could not be completed`,
			"cannot be repaired",
			"will not be raised",
			"Split the call into smaller calls",
		} {
			if !strings.Contains(fb, want) {
				t.Fatalf("args-heavy feedback %q lacks %q", fb, want)
			}
		}
	})

	t.Run("args_heavy_when_token_count_unknown", func(t *testing.T) {
		sig := TruncatedToolCallSignal{FinishReason: "length", PayloadBytes: 40}
		if fb := sig.Feedback().Content; !strings.Contains(fb, "Split the call into smaller calls") {
			t.Fatalf("zero-token length feedback %q, want the args-heavy split wording", fb)
		}
	})

	t.Run("preamble_heavy_length_sends_call_first", func(t *testing.T) {
		sig := TruncatedToolCallSignal{ToolName: "Bash", FinishReason: "length", OutputTokens: 256, PayloadBytes: 52}
		fb := sig.Feedback().Content
		for _, want := range []string{
			"cut off at the output limit (finish_reason=length) after 256 tokens",
			"Much of that budget went to text or reasoning before the call",
			"Send the tool call first with no preamble",
		} {
			if !strings.Contains(fb, want) {
				t.Fatalf("preamble-heavy feedback %q lacks %q", fb, want)
			}
		}
		if strings.Contains(fb, "Split the call into smaller calls") {
			t.Fatalf("preamble-heavy feedback %q must not push a split unconditionally", fb)
		}
	})

	t.Run("content_filter_is_not_a_size_problem", func(t *testing.T) {
		// Large output budget and payload: size is irrelevant to a content-filter stop.
		sig := TruncatedToolCallSignal{ToolName: "write_file", FinishReason: "content_filter", OutputTokens: 256, PayloadBytes: 20000}
		fb := sig.Feedback().Content
		for _, want := range []string{
			"stopped by the provider's content filter (finish_reason=content_filter)",
			"cannot be repaired",
			"not an output-size problem",
			"Do not resend the same content",
		} {
			if !strings.Contains(fb, want) {
				t.Fatalf("content-filter feedback %q lacks %q", fb, want)
			}
		}
		for _, banned := range []string{"Split", "split", "output limit"} {
			if strings.Contains(fb, banned) {
				t.Fatalf("content-filter feedback %q must not contain %q", fb, banned)
			}
		}
	})
}

func TestElideTruncatedToolCall(t *testing.T) {
	const opener = `<tool_call>{"name": "write_file", "arguments": {"content": "`

	t.Run("long_payload_cut_to_fragment_cap_with_marker", func(t *testing.T) {
		// The payload starts after the "<tool_call>" opener and includes the JSON prefix.
		payload := opener[len("<tool_call>"):] + strings.Repeat("a", 5000)
		head := "Writing the file now.\n<tool_call>"
		content := head + payload
		got := elideTruncatedToolCall(content)
		if !strings.HasPrefix(got, head) {
			t.Fatalf("preamble and opener not preserved byte-for-byte: %.120q", got)
		}
		want := head + payload[:fragmentCap] + "\n[tool call cut off: " + strconv.Itoa(len(payload)-fragmentCap) + " more bytes omitted]"
		if got != want {
			t.Fatalf("elided = %d bytes, want %d", len(got), len(want))
		}
	})

	t.Run("short_payload_unchanged", func(t *testing.T) {
		content := opener + strings.Repeat("a", 100)
		if got := elideTruncatedToolCall(content); got != content {
			t.Fatalf("short payload changed: %q", got)
		}
	})

	t.Run("no_truncated_block_unchanged", func(t *testing.T) {
		content := "Here is a plain answer with no tool call at all. " + strings.Repeat("z", 3000)
		if got := elideTruncatedToolCall(content); got != content {
			t.Fatalf("content without a truncated block changed")
		}
	})

	t.Run("multibyte_rune_at_cut_stays_valid_utf8", func(t *testing.T) {
		// Place a 3-byte rune so the fragmentCap boundary falls inside it.
		pad := strings.Repeat("a", fragmentCap-1)
		payload := pad + strings.Repeat("中", 400)
		content := opener + payload
		got := elideTruncatedToolCall(content)
		if !utf8.ValidString(got) {
			t.Fatalf("elided content is not valid UTF-8")
		}
		if !strings.HasSuffix(got, "bytes omitted]") {
			t.Fatalf("missing omitted-bytes marker: %.80q", got[len(got)-60:])
		}
	})

	t.Run("closed_block_then_trailing_prose_unchanged", func(t *testing.T) {
		// A closed block followed by trailing text is not truncation: the payload closes,
		// so no block is found and the content is returned unchanged.
		content := `<tool_call>{"name": "x", "arguments": {"c": "` + strings.Repeat("b", 3000) + `"}}</tool_call>trailing prose`
		if got := elideTruncatedToolCall(content); got != content {
			t.Fatalf("closed-then-trailing content changed")
		}
	})

	t.Run("bare_json_trailing_newline_elided", func(t *testing.T) {
		// The bare-JSON payload is trimmed for checks; elision must still cover the whole tail.
		payload := `{"name": "write_file", "args": {"c": "` + strings.Repeat("a", 3000)
		content := payload + "\n"
		got := elideTruncatedToolCall(content)
		want := payload[:fragmentCap] + "\n[tool call cut off: " + strconv.Itoa(len(payload)-fragmentCap+1) + " more bytes omitted]"
		if got != want {
			t.Fatalf("bare JSON with trailing newline not elided: got %d bytes, want %d", len(got), len(want))
		}
	})

	t.Run("fence_trailing_newline_elided", func(t *testing.T) {
		head := "Writing now.\n```json\n"
		body := `{"name": "write_file", "args": {"c": "` + strings.Repeat("a", 3000)
		content := head + body + "\n"
		got := elideTruncatedToolCall(content)
		if !strings.HasPrefix(got, head) {
			t.Fatalf("fence preamble not preserved: %.80q", got)
		}
		if !strings.HasSuffix(got, "bytes omitted]") || len(got) > len(head)+fragmentCap+80 {
			t.Fatalf("unclosed fence with trailing newline not elided: %d bytes", len(got))
		}
	})

	t.Run("closer_literal_inside_payload_elided", func(t *testing.T) {
		// A closer-like literal inside the payload must not end the elided span early.
		head := "<tool_call>"
		payload := `{"name": "write_file", "args": {"c": "see </tool_call here ` + strings.Repeat("a", 3000)
		content := head + payload
		got := elideTruncatedToolCall(content)
		if !strings.HasPrefix(got, head) {
			t.Fatalf("opener not preserved: %.80q", got)
		}
		if !strings.HasSuffix(got, "bytes omitted]") || len(got) > len(head)+fragmentCap+80 {
			t.Fatalf("payload with closer literal not elided: %d bytes", len(got))
		}
		sig, err := TruncatedToolCall(&Completion{FinishReason: "length", Message: Message{Role: RoleAssistant, Content: content}, Usage: Usage{CompletionTokens: 8192}})
		if !errors.Is(err, ErrTruncatedToolCall) || sig.PayloadBytes != len(payload) {
			t.Fatalf("PayloadBytes = %d (err %v), want full payload %d", sig.PayloadBytes, err, len(payload))
		}
	})
}

// fak-test:runtime fast est=2ms
func TestLiftTextToolCallsObserver(t *testing.T) {
	type event struct {
		dialect string
		calls   int
	}
	read := `<tool_call>{"name":"read","arguments":{"path":"a"}}</tool_call>`
	other := `<tool_call>{"name":"other","arguments":{"path":"b"}}</tool_call>`
	for _, tc := range []struct {
		name        string
		content     string
		dialect     string
		wantContent string
		calls       int
	}{
		{"hermes", read, "hermes", "", 1},
		{"qwen", `<function=read><parameter=path>a</parameter></function>`, "qwen_function_parameter", "", 1},
		{"wrapped_qwen", `<tool_call><function=read><parameter=path>a</parameter></function></tool_call>`, "hermes", "", 1},
		{"accepted_count", read + read + other, "hermes", other, 2},
		{"unoffered", other, "", other, 0},
		{"malformed", `<tool_call>{broken}</tool_call>`, "", `<tool_call>{broken}</tool_call>`, 0},
		{"mixed_array", `[TOOL_CALLS][{"name":"read","arguments":{}},{"name":"other","arguments":{}}]`, "", `[TOOL_CALLS][{"name":"read","arguments":{}},{"name":"other","arguments":{}}]`, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			plain := offeredTestNames("read")
			// This assertion can observe feature absence on the old public API
			// without requiring a new symbol in this direct-call regression.
			options, ok := any(plain).(interface {
				WithLiftObserver(func(string, int)) OfferedTools
			})
			if !ok {
				t.Fatal("OfferedTools has no successful-lift observer")
			}
			var events []event
			observed := options.WithLiftObserver(func(dialect string, calls int) {
				events = append(events, event{dialect, calls})
			})
			input := Message{Role: RoleAssistant, Content: tc.content}
			got := LiftTextToolCalls(input, observed)
			if got.Content != tc.wantContent || len(got.ToolCalls) != tc.calls {
				t.Fatalf("lift = %+v; want content %q and %d calls", got, tc.wantContent, tc.calls)
			}
			for _, call := range got.ToolCalls {
				if call.Function.Name != "read" || call.Function.Arguments != `{"path":"a"}` {
					t.Fatalf("lift changed name/arguments: %+v", call)
				}
			}
			var want []event
			if tc.calls > 0 {
				want = []event{{tc.dialect, tc.calls}}
			}
			if !reflect.DeepEqual(events, want) {
				t.Fatalf("observations = %v, want %v", events, want)
			}
			without := LiftTextToolCalls(input, plain)
			normGot, normWithout := got, without
			if len(normGot.ToolCalls) == len(normWithout.ToolCalls) {
				normGot.ToolCalls = append([]ToolCall(nil), normGot.ToolCalls...)
				normWithout.ToolCalls = append([]ToolCall(nil), normWithout.ToolCalls...)
				for i := range normGot.ToolCalls {
					if strings.HasPrefix(normGot.ToolCalls[i].ID, "call_text_") &&
						strings.HasPrefix(normWithout.ToolCalls[i].ID, "call_text_") {
						normGot.ToolCalls[i].ID = "call_text_<norm>"
						normWithout.ToolCalls[i].ID = "call_text_<norm>"
					}
				}
			}
			if !reflect.DeepEqual(normGot, normWithout) || !reflect.DeepEqual(events, want) {
				t.Fatal("observer changed output or mutated the original options")
			}
		})
	}
}

// fak-test:runtime fast est=1ms
func TestLiftTextToolCallsObserverContext(t *testing.T) {
	input := Message{Role: RoleAssistant, Content: `<tool_call>{"name":"read","arguments":{"path":"a"}}</tool_call>`}
	tools := []ToolDef{{Type: "function", Function: ToolDefFunction{Name: "read"}}}
	var observations int
	ctx := WithTextToolLiftObserver(context.Background(), func(dialect string, calls int) {
		if dialect != "hermes" || calls != 1 {
			t.Fatalf("observation = %q/%d, want hermes/1", dialect, calls)
		}
		observations++
	})
	offered := offeredToolsFor(ctx, tools)
	if probe, rejected := liftTextToolCalls(input, offered); rejected || len(probe.ToolCalls) != 1 || observations != 0 {
		t.Fatalf("pure parser probe emitted observation or lost lift: %+v, rejected=%t, observations=%d", probe, rejected, observations)
	}
	comp := normalizeCompletionToolCalls(&Completion{Message: input, FinishReason: "stop"}, offered)
	if comp.FinishReason != "tool_calls" || len(comp.Message.ToolCalls) != 1 || observations != 1 {
		t.Fatalf("completion lift = %+v, observations=%d", comp, observations)
	}
	normalizeCompletionToolCalls(comp, offered)
	LiftTextToolCalls(comp.Message, offered)
	LiftTextToolCalls(input, offeredToolsFor(ctx, nil))
	LiftTextToolCalls(input, offeredToolsFor(context.Background(), tools))
	LiftTextToolCalls(input, offeredToolsFor(WithTextToolLiftObserver(ctx, nil), tools))
	LiftTextToolCalls(input, offered.WithLiftObserver(nil))
	if observations != 1 {
		t.Fatalf("structured, empty-offer, independent or disabled request emitted: %d observations", observations)
	}
}

func TestLiftTextToolCalls_Hermes(t *testing.T) {
	m := Message{
		Role:    RoleAssistant,
		Content: `Let me look. <tool_call>{"name": "Bash", "arguments": {"command": "ls"}}</tool_call>`,
	}
	got := LiftTextToolCalls(m, fixtureOfferedTools())
	if len(got.ToolCalls) != 1 {
		t.Fatalf("want 1 lifted tool call, got %d (content=%q)", len(got.ToolCalls), got.Content)
	}
	tc := got.ToolCalls[0]
	if tc.Function.Name != "Bash" {
		t.Errorf("name = %q, want Bash", tc.Function.Name)
	}
	if tc.Function.Arguments != `{"command": "ls"}` {
		t.Errorf("arguments = %q, want object JSON", tc.Function.Arguments)
	}
	if got.Content != "Let me look." {
		t.Errorf("content not stripped of tags: %q", got.Content)
	}
}

func TestLiftTextToolCalls_Multiple(t *testing.T) {
	m := Message{
		Role: RoleAssistant,
		Content: `<tool_call>{"name":"Read","arguments":{"path":"a"}}</tool_call>` +
			`<tool_call>{"name":"Read","arguments":{"path":"b"}}</tool_call>`,
	}
	got := LiftTextToolCalls(m, fixtureOfferedTools())
	if len(got.ToolCalls) != 2 {
		t.Fatalf("want 2 lifted calls, got %d", len(got.ToolCalls))
	}
	if got.ToolCalls[0].ID == got.ToolCalls[1].ID {
		t.Errorf("lifted calls share an id: %q", got.ToolCalls[0].ID)
	}
}

func TestLiftTextToolCalls_StringifiedArgs(t *testing.T) {
	m := Message{
		Role:    RoleAssistant,
		Content: `<tool_call>{"name":"Bash","arguments":"{\"command\":\"pwd\"}"}</tool_call>`,
	}
	got := LiftTextToolCalls(m, fixtureOfferedTools())
	if len(got.ToolCalls) != 1 {
		t.Fatalf("want 1 call, got %d", len(got.ToolCalls))
	}
	if got.ToolCalls[0].Function.Arguments != `{"command":"pwd"}` {
		t.Errorf("arguments = %q, want unquoted object", got.ToolCalls[0].Function.Arguments)
	}
}

func TestLiftTextToolCalls_OpenAIStyleFunctionPayload(t *testing.T) {
	m := Message{
		Role:    RoleAssistant,
		Content: `<tool_call>{"type":"function","function":{"name":"Bash","arguments":{"command":"pwd"}}}</tool_call>`,
	}
	got := LiftTextToolCalls(m, fixtureOfferedTools())
	if len(got.ToolCalls) != 1 {
		t.Fatalf("want 1 call, got %d", len(got.ToolCalls))
	}
	tc := got.ToolCalls[0]
	if tc.Function.Name != "Bash" || tc.Function.Arguments != `{"command":"pwd"}` {
		t.Fatalf("bad OpenAI-style lifted call: %+v", tc)
	}
}

func TestLiftTextToolCalls_NoStructuredClobber(t *testing.T) {
	// A provider that already parsed the call must be left alone.
	m := Message{
		Role:      RoleAssistant,
		Content:   `<tool_call>{"name":"X","arguments":{}}</tool_call>`,
		ToolCalls: []ToolCall{{ID: "call_0", Type: "function", Function: Func{Name: "real"}}},
	}
	got := LiftTextToolCalls(m, fixtureOfferedTools())
	if len(got.ToolCalls) != 1 || got.ToolCalls[0].Function.Name != "real" {
		t.Errorf("structured calls were clobbered: %+v", got.ToolCalls)
	}
}

func TestLiftTextToolCalls_PreservesMalformedBlocksWhenLiftingOthers(t *testing.T) {
	m := Message{
		Role: RoleAssistant,
		Content: `before <tool_call>{"name":"Read","arguments":{"path":"ok"}}</tool_call>` +
			` middle <tool_call>{not json}</tool_call> after`,
	}
	got := LiftTextToolCalls(m, fixtureOfferedTools())
	if len(got.ToolCalls) != 1 {
		t.Fatalf("want 1 lifted call, got %d", len(got.ToolCalls))
	}
	if got.Content != `before  middle <tool_call>{not json}</tool_call> after` {
		t.Fatalf("content = %q, want malformed block preserved", got.Content)
	}
}

func TestLiftTextToolCalls_Malformed(t *testing.T) {
	// Malformed JSON or a nameless call must NOT fabricate a tool call.
	for _, c := range []string{
		`<tool_call>{not json}</tool_call>`,
		`<tool_call>{"arguments":{"x":1}}</tool_call>`,
		`plain answer, no tool call here`,
	} {
		got := LiftTextToolCalls(Message{Role: RoleAssistant, Content: c}, fixtureOfferedTools())
		if len(got.ToolCalls) != 0 {
			t.Errorf("content %q wrongly lifted %d calls", c, len(got.ToolCalls))
		}
	}
}

// TestLiftTextToolCalls_Dialects table-tests one captured-shape sample per text
// dialect the registry recognizes (issue #53). Each case asserts the lifted name,
// arguments, and that the dialect's delimiters are stripped from the content — the
// adjudication-bypass these dialects used to slip through is now closed.
func TestLiftTextToolCalls_Dialects(t *testing.T) {
	cases := []struct {
		name        string
		content     string
		wantName    string
		wantArgs    string
		wantContent string
	}{
		{
			name:        "function_call_tag",
			content:     `Sure. <function_call>{"name":"Read","arguments":{"path":"x"}}</function_call>`,
			wantName:    "Read",
			wantArgs:    `{"path":"x"}`,
			wantContent: "Sure.",
		},
		{
			name:        "llama_python_tag_with_eom",
			content:     `<|python_tag|>{"name":"Bash","arguments":{"command":"ls"}}<|eom_id|>`,
			wantName:    "Bash",
			wantArgs:    `{"command":"ls"}`,
			wantContent: "",
		},
		{
			name:        "llama_python_tag_no_terminator",
			content:     `<|python_tag|>{"name":"Bash","arguments":{"command":"pwd"}}`,
			wantName:    "Bash",
			wantArgs:    `{"command":"pwd"}`,
			wantContent: "",
		},
		{
			name:        "mistral_single_call_array",
			content:     `[TOOL_CALLS][{"name":"Read","arguments":{"path":"a"}}]`,
			wantName:    "Read",
			wantArgs:    `{"path":"a"}`,
			wantContent: "",
		},
		{
			name:        "fenced_json",
			content:     "Let me run it:\n```json\n{\"name\":\"Bash\",\"arguments\":{\"command\":\"go test\"}}\n```",
			wantName:    "Bash",
			wantArgs:    `{"command":"go test"}`,
			wantContent: "Let me run it:",
		},
		{
			name:        "bare_json_whole_content",
			content:     `{"name":"Read","arguments":{"path":"only"}}`,
			wantName:    "Read",
			wantArgs:    `{"path":"only"}`,
			wantContent: "",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got := LiftTextToolCalls(Message{Role: RoleAssistant, Content: c.content}, fixtureOfferedTools())
			if len(got.ToolCalls) != 1 {
				t.Fatalf("want 1 lifted call, got %d (content=%q)", len(got.ToolCalls), got.Content)
			}
			tc := got.ToolCalls[0]
			if tc.Function.Name != c.wantName {
				t.Errorf("name = %q, want %q", tc.Function.Name, c.wantName)
			}
			if tc.Function.Arguments != c.wantArgs {
				t.Errorf("arguments = %q, want %q", tc.Function.Arguments, c.wantArgs)
			}
			if got.Content != c.wantContent {
				t.Errorf("content = %q, want %q (delimiters not stripped)", got.Content, c.wantContent)
			}
		})
	}
}

// TestLiftTextToolCalls_MistralMultiCall covers Mistral's multi-call array: every
// element is lifted, ids stay unique, and the single [TOOL_CALLS] span is stripped.
func TestLiftTextToolCalls_MistralMultiCall(t *testing.T) {
	m := Message{
		Role:    RoleAssistant,
		Content: `[TOOL_CALLS][{"name":"Read","arguments":{"path":"a"}},{"name":"Read","arguments":{"path":"b"}}]`,
	}
	got := LiftTextToolCalls(m, fixtureOfferedTools())
	if len(got.ToolCalls) != 2 {
		t.Fatalf("want 2 lifted calls, got %d", len(got.ToolCalls))
	}
	if got.ToolCalls[0].ID == got.ToolCalls[1].ID {
		t.Errorf("lifted calls share an id: %q", got.ToolCalls[0].ID)
	}
	if got.Content != "" {
		t.Errorf("content = %q, want empty (marker stripped)", got.Content)
	}
}

// TestLiftTextToolCalls_DialectPrecedence asserts the registry never mixes
// dialects: when content carries a specific delimiter (a Hermes tag), the bare-JSON
// extractor must NOT also fire on the inner JSON — the call is lifted exactly once.
func TestLiftTextToolCalls_DialectPrecedence(t *testing.T) {
	m := Message{
		Role:    RoleAssistant,
		Content: `<tool_call>{"name":"Bash","arguments":{"command":"ls"}}</tool_call>`,
	}
	got := LiftTextToolCalls(m, fixtureOfferedTools())
	if len(got.ToolCalls) != 1 {
		t.Fatalf("want exactly 1 lifted call (no dialect double-count), got %d", len(got.ToolCalls))
	}
}

// TestLiftTextToolCalls_FencedNonCallLeftAlone is the conservative guard for the
// fenced/bare dialects: a fenced JSON blob with no "name" is ordinary output, not a
// tool call, and must be left in the content untouched (no fabricated call).
func TestLiftTextToolCalls_FencedNonCallLeftAlone(t *testing.T) {
	content := "Here is the config:\n```json\n{\"port\":8080,\"host\":\"localhost\"}\n```"
	got := LiftTextToolCalls(Message{Role: RoleAssistant, Content: content}, fixtureOfferedTools())
	if len(got.ToolCalls) != 0 {
		t.Fatalf("nameless fenced JSON wrongly lifted %d calls", len(got.ToolCalls))
	}
	if got.Content != content {
		t.Errorf("content was modified: %q", got.Content)
	}
}

// TestLiftTextToolCalls_BareJSONOnlyWholeContent guards the most ambiguous dialect:
// a JSON object EMBEDDED in prose (a model discussing an example) must NOT be lifted
// — bare-JSON fires only when the whole trimmed message is the call object.
func TestLiftTextToolCalls_BareJSONOnlyWholeContent(t *testing.T) {
	content := `You could call it like {"name":"Bash","arguments":{"command":"ls"}} if you wanted.`
	got := LiftTextToolCalls(Message{Role: RoleAssistant, Content: content}, fixtureOfferedTools())
	if len(got.ToolCalls) != 0 {
		t.Fatalf("bare JSON embedded in prose wrongly lifted %d calls", len(got.ToolCalls))
	}
	if got.Content != content {
		t.Errorf("content was modified: %q", got.Content)
	}
}

// TestLiftTextToolCalls_NewDialectsRespectStructuredClobber confirms the
// no-clobber posture holds for the new dialects too: a provider-parsed structured
// call is authoritative even if the content also carries a text-dialect block.
func TestLiftTextToolCalls_NewDialectsRespectStructuredClobber(t *testing.T) {
	m := Message{
		Role:      RoleAssistant,
		Content:   `[TOOL_CALLS][{"name":"X","arguments":{}}]`,
		ToolCalls: []ToolCall{{ID: "call_0", Type: "function", Function: Func{Name: "real"}}},
	}
	got := LiftTextToolCalls(m, fixtureOfferedTools())
	if len(got.ToolCalls) != 1 || got.ToolCalls[0].Function.Name != "real" {
		t.Errorf("structured calls were clobbered by a new dialect: %+v", got.ToolCalls)
	}
}

func TestNormalizeCompletionToolCallsMintsUsableIDsAndTypes(t *testing.T) {
	for _, normalizer := range []struct {
		name      string
		normalize func(*Completion) *Completion
	}{
		{"tool_calls", func(c *Completion) *Completion { return normalizeCompletionToolCalls(c, fixtureOfferedTools()) }},
		{"fields", normalizeCompletionFields},
	} {
		for _, finish := range []string{"length", "content_filter", "stop", "tool_calls", ""} {
			name := finish
			if name == "" {
				name = "empty"
			}
			t.Run(normalizer.name+"/"+name, func(t *testing.T) {
				args := []string{`{"probe":"a"}`, `{"probe":"b"}`, `{"probe":"c"}`}
				comp := normalizer.normalize(&Completion{Message: Message{Role: RoleAssistant, ToolCalls: []ToolCall{
					{Function: Func{Name: "a", Arguments: args[0]}},
					{ID: "given", Function: Func{Name: "b", Arguments: args[1]}},
					{ID: "given", Type: "function", Function: Func{Name: "c", Arguments: args[2]}},
				}}, FinishReason: finish})
				want := "tool_calls"
				if finish == "length" || finish == "content_filter" {
					want = finish
				}
				if comp.FinishReason != want {
					t.Errorf("finish_reason=%q want %q", comp.FinishReason, want)
				}
				if comp.ToolCallsDropped {
					t.Errorf("retained valid calls marked dropped for finish %q", finish)
				}
				if len(comp.Message.ToolCalls) != 3 {
					t.Fatalf("normalized calls=%d want3", len(comp.Message.ToolCalls))
				}
				seen := map[string]bool{}
				for i, tc := range comp.Message.ToolCalls {
					if tc.ID == "" || seen[tc.ID] {
						t.Errorf("call%d has empty/duplicate ID %q", i, tc.ID)
					}
					seen[tc.ID] = true
					if tc.Type != "function" {
						t.Errorf("call%d type=%q wantfunction", i, tc.Type)
					}
					if tc.Function.Arguments != args[i] {
						t.Errorf("call%d arguments=%q want%q", i, tc.Function.Arguments, args[i])
					}
				}
				if comp.Message.ToolCalls[1].ID != "given" {
					t.Errorf("provider ID changed: %q", comp.Message.ToolCalls[1].ID)
				}
			})
		}
	}
}

func TestNormalizeToolArguments(t *testing.T) {
	cases := map[string]string{
		`{"a":1}`:     `{"a":1}`,
		`"{\"a\":1}"`: `{"a":1}`,
		``:            `{}`,
		`null`:        `{}`,
	}
	for in, want := range cases {
		if got := normalizeToolArguments([]byte(in)); got != want {
			t.Errorf("normalize(%q) = %q, want %q", in, got, want)
		}
	}
}

// TestLiftTextToolCalls_BareQwenFunctionParameterDialect covers the UNWRAPPED antl form
// Qwen2.5-Coder-3B emits under a tools-bearing prompt (issue #10600): a bare
// <function=name>\n<parameter=key>value block with NO <tool_call> wrapper. The wrapped
// gate in normalizeQwenFunctionToolCalls never saw it, so the call stayed text and never
// reached adjudication; the bare-antl dialect must lift it into a structured call.
func TestLiftTextToolCalls_BareQwenFunctionParameterDialect(t *testing.T) {
	m := LiftTextToolCalls(Message{Role: RoleAssistant, Content: `<function=bash>
<parameter=command>
echo "fak-10600-tool-ok"
</parameter>
</function>`}, fixtureOfferedTools())
	if len(m.ToolCalls) != 1 {
		t.Fatalf("tool calls = %d, want 1; content=%q", len(m.ToolCalls), m.Content)
	}
	tc := m.ToolCalls[0]
	if tc.Function.Name != "bash" {
		t.Fatalf("lifted name = %q, want bash", tc.Function.Name)
	}
	if tc.Function.Arguments != `{"command":"echo \"fak-10600-tool-ok\""}` {
		t.Fatalf("lifted arguments = %q, want the command string", tc.Function.Arguments)
	}
	if strings.TrimSpace(m.Content) != "" {
		t.Fatalf("lifted call remained in content: %q", m.Content)
	}
}

// TestLiftTextToolCalls_BareQwenFunctionWithProse: the same dialect with prose around
// the block — the block span is stripped, the prose survives, and typed parameter values
// (a JSON number here) keep their parsed form.
func TestLiftTextToolCalls_BareQwenFunctionWithProse(t *testing.T) {
	m := LiftTextToolCalls(Message{Role: RoleAssistant, Content: "Let me check.\n<function=Read>\n<parameter=path>\ngo.mod\n</parameter>\n<parameter=line>\n10\n</parameter>\n</function>\nDone."}, fixtureOfferedTools())
	if len(m.ToolCalls) != 1 {
		t.Fatalf("tool calls = %d, want 1; content=%q", len(m.ToolCalls), m.Content)
	}
	tc := m.ToolCalls[0]
	if tc.Function.Name != "Read" {
		t.Fatalf("lifted name = %q, want Read", tc.Function.Name)
	}
	if tc.Function.Arguments != `{"line":10,"path":"go.mod"}` {
		t.Fatalf("lifted arguments = %q, want typed path + line", tc.Function.Arguments)
	}
	if m.Content != "Let me check.\n\nDone." {
		t.Fatalf("content = %q, want prose kept with the block stripped", m.Content)
	}
}

// TestLiftTextToolCalls_MalformedBareQwenFunctionNotLifted: a TRUNCATED bare antl block
// (no </function>) must not fabricate a call — conservative posture, content preserved.
func TestLiftTextToolCalls_MalformedBareQwenFunctionNotLifted(t *testing.T) {
	content := "<function=bash>\n<parameter=command>\necho truncated"
	m := LiftTextToolCalls(Message{Role: RoleAssistant, Content: content}, fixtureOfferedTools())
	if len(m.ToolCalls) != 0 {
		t.Fatalf("truncated bare antl block wrongly lifted %d calls", len(m.ToolCalls))
	}
	if m.Content != content {
		t.Fatalf("content was modified: %q", m.Content)
	}
}

// TestFencedToolExampleDoesNotDispatch asserts that an assistant stop response
// containing prose followed by a fenced JSON object naming a registered tool
// does not dispatch the tool and preserves the prose as content, while valid
// explicit tool call dialects continue to work (#12042).
func TestFencedToolExampleDoesNotDispatch(t *testing.T) {
	exampleCases := []struct {
		name    string
		content string
	}{
		{
			name:    "here_is_an_example_parameters",
			content: "Here is an example:\n```json\n{\"name\": \"sentinel\", \"parameters\": {}}\n```",
		},
		{
			name:    "here_is_an_example_arguments",
			content: "Here is an example:\n```json\n{\"name\": \"sentinel\", \"arguments\": {\"target\": \"prod\"}}\n```",
		},
		{
			name:    "for_example_call",
			content: "For example, you can call sentinel like this:\n```json\n{\"name\": \"sentinel\", \"parameters\": {\"mode\": \"dry-run\"}}\n```",
		},
		{
			name:    "bare_example_colon",
			content: "Example:\n```json\n{\"name\": \"sentinel\", \"parameters\": {}}\n```",
		},
		{
			name:    "sample_call",
			content: "Here is a sample tool call:\n```json\n{\"name\": \"sentinel\", \"arguments\": {\"target\": \"host\"}}\n```",
		},
		{
			name:    "eg_call",
			content: "e.g.:\n```json\n{\"name\": \"sentinel\", \"parameters\": {}}\n```",
		},
	}

	for _, tc := range exampleCases {
		t.Run(tc.name, func(t *testing.T) {
			comp := &Completion{
				Message: Message{
					Role:    RoleAssistant,
					Content: tc.content,
				},
				FinishReason: "stop",
			}
			got := normalizeCompletionToolCalls(comp, fixtureOfferedTools())
			if len(got.Message.ToolCalls) != 0 {
				t.Fatalf("expected 0 tool calls (no dispatch), got %d: %+v", len(got.Message.ToolCalls), got.Message.ToolCalls)
			}
			if got.FinishReason != "stop" {
				t.Errorf("finish_reason = %q, want stop", got.FinishReason)
			}
			if got.Message.Content != tc.content {
				t.Errorf("content was not preserved as content:\ngot:  %q\nwant: %q", got.Message.Content, tc.content)
			}
		})
	}

	// While valid explicit tool call dialects continue to work:
	t.Run("explicit_hermes_dialect_works", func(t *testing.T) {
		comp := &Completion{
			Message: Message{
				Role:    RoleAssistant,
				Content: "Running tool:\n<tool_call>{\"name\": \"sentinel\", \"arguments\": {\"target\": \"prod\"}}</tool_call>",
			},
			FinishReason: "stop",
		}
		got := normalizeCompletionToolCalls(comp, fixtureOfferedTools())
		if len(got.Message.ToolCalls) != 1 {
			t.Fatalf("expected 1 tool call, got %d", len(got.Message.ToolCalls))
		}
		if got.Message.ToolCalls[0].Function.Name != "sentinel" {
			t.Errorf("tool name = %q, want sentinel", got.Message.ToolCalls[0].Function.Name)
		}
		if got.FinishReason != "tool_calls" {
			t.Errorf("finish_reason = %q, want tool_calls", got.FinishReason)
		}
		if got.Message.Content != "Running tool:" {
			t.Errorf("content = %q, want %q", got.Message.Content, "Running tool:")
		}
	})

	t.Run("explicit_tool_call_fence_works", func(t *testing.T) {
		comp := &Completion{
			Message: Message{
				Role:    RoleAssistant,
				Content: "Here is the call to run:\n```tool_call\n{\"name\": \"sentinel\", \"arguments\": {\"target\": \"prod\"}}\n```",
			},
			FinishReason: "stop",
		}
		got := normalizeCompletionToolCalls(comp, fixtureOfferedTools())
		if len(got.Message.ToolCalls) != 1 {
			t.Fatalf("expected 1 tool call, got %d", len(got.Message.ToolCalls))
		}
		if got.Message.ToolCalls[0].Function.Name != "sentinel" {
			t.Errorf("tool name = %q, want sentinel", got.Message.ToolCalls[0].Function.Name)
		}
		if got.FinishReason != "tool_calls" {
			t.Errorf("finish_reason = %q, want tool_calls", got.FinishReason)
		}
		if got.Message.Content != "Here is the call to run:" {
			t.Errorf("content = %q, want %q", got.Message.Content, "Here is the call to run:")
		}
	})

	t.Run("action_fenced_json_works", func(t *testing.T) {
		comp := &Completion{
			Message: Message{
				Role:    RoleAssistant,
				Content: "Let me run it:\n```json\n{\"name\": \"sentinel\", \"arguments\": {\"target\": \"prod\"}}\n```",
			},
			FinishReason: "stop",
		}
		got := normalizeCompletionToolCalls(comp, fixtureOfferedTools())
		if len(got.Message.ToolCalls) != 1 {
			t.Fatalf("expected 1 tool call, got %d", len(got.Message.ToolCalls))
		}
		if got.Message.ToolCalls[0].Function.Name != "sentinel" {
			t.Errorf("tool name = %q, want sentinel", got.Message.ToolCalls[0].Function.Name)
		}
		if got.FinishReason != "tool_calls" {
			t.Errorf("finish_reason = %q, want tool_calls", got.FinishReason)
		}
		if got.Message.Content != "Let me run it:" {
			t.Errorf("content = %q, want %q", got.Message.Content, "Let me run it:")
		}
	})

	t.Run("hermes_example_suppressed", func(t *testing.T) {
		content := "Here is an example:\n<tool_call>{\"name\": \"sentinel\", \"arguments\": {\"target\": \"prod\"}}</tool_call>"
		comp := &Completion{
			Message: Message{
				Role:    RoleAssistant,
				Content: content,
			},
			FinishReason: "stop",
		}
		got := normalizeCompletionToolCalls(comp, fixtureOfferedTools())
		if len(got.Message.ToolCalls) != 0 {
			t.Fatalf("expected 0 tool calls (suppressed), got %d: %+v", len(got.Message.ToolCalls), got.Message.ToolCalls)
		}
		if got.FinishReason != "stop" {
			t.Errorf("finish_reason = %q, want stop", got.FinishReason)
		}
		if got.Message.Content != content {
			t.Errorf("content was not preserved as content:\ngot:  %q\nwant: %q", got.Message.Content, content)
		}
	})

	t.Run("mistral_example_suppressed", func(t *testing.T) {
		content := "For example, you could run:\n[TOOL_CALLS][{\"name\": \"sentinel\", \"arguments\": {\"target\": \"prod\"}}]"
		comp := &Completion{
			Message: Message{
				Role:    RoleAssistant,
				Content: content,
			},
			FinishReason: "stop",
		}
		got := normalizeCompletionToolCalls(comp, fixtureOfferedTools())
		if len(got.Message.ToolCalls) != 0 {
			t.Fatalf("expected 0 tool calls (suppressed), got %d: %+v", len(got.Message.ToolCalls), got.Message.ToolCalls)
		}
		if got.FinishReason != "stop" {
			t.Errorf("finish_reason = %q, want stop", got.FinishReason)
		}
		if got.Message.Content != content {
			t.Errorf("content was not preserved as content:\ngot:  %q\nwant: %q", got.Message.Content, content)
		}
	})

	t.Run("llama_python_example_suppressed", func(t *testing.T) {
		content := "Here is an example:\n<|python_tag|>{\"name\": \"sentinel\", \"arguments\": {\"target\": \"prod\"}}<|eom_id|>"
		comp := &Completion{
			Message: Message{
				Role:    RoleAssistant,
				Content: content,
			},
			FinishReason: "stop",
		}
		got := normalizeCompletionToolCalls(comp, fixtureOfferedTools())
		if len(got.Message.ToolCalls) != 0 {
			t.Fatalf("expected 0 tool calls (suppressed), got %d: %+v", len(got.Message.ToolCalls), got.Message.ToolCalls)
		}
		if got.FinishReason != "stop" {
			t.Errorf("finish_reason = %q, want stop", got.FinishReason)
		}
		if got.Message.Content != content {
			t.Errorf("content was not preserved as content:\ngot:  %q\nwant: %q", got.Message.Content, content)
		}
	})

	t.Run("bare_qwen_example_suppressed", func(t *testing.T) {
		content := "Here is an example:\n<function=sentinel>\n<parameter=target>\nprod\n</parameter>\n</function>"
		comp := &Completion{
			Message: Message{
				Role:    RoleAssistant,
				Content: content,
			},
			FinishReason: "stop",
		}
		got := normalizeCompletionToolCalls(comp, fixtureOfferedTools())
		if len(got.Message.ToolCalls) != 0 {
			t.Fatalf("expected 0 tool calls (suppressed), got %d: %+v", len(got.Message.ToolCalls), got.Message.ToolCalls)
		}
		if got.FinishReason != "stop" {
			t.Errorf("finish_reason = %q, want stop", got.FinishReason)
		}
		if got.Message.Content != content {
			t.Errorf("content was not preserved as content:\ngot:  %q\nwant: %q", got.Message.Content, content)
		}
	})

	t.Run("query_data_sample_noun_dispatches", func(t *testing.T) {
		comp := &Completion{
			Message: Message{
				Role:    RoleAssistant,
				Content: "Query data sample:\n```json\n{\"name\": \"sentinel\", \"arguments\": {\"target\": \"prod\"}}\n```",
			},
			FinishReason: "stop",
		}
		got := normalizeCompletionToolCalls(comp, fixtureOfferedTools())
		if len(got.Message.ToolCalls) != 1 {
			t.Fatalf("expected 1 tool call, got %d", len(got.Message.ToolCalls))
		}
		if got.Message.ToolCalls[0].Function.Name != "sentinel" {
			t.Errorf("tool name = %q, want sentinel", got.Message.ToolCalls[0].Function.Name)
		}
		if got.FinishReason != "tool_calls" {
			t.Errorf("finish_reason = %q, want tool_calls", got.FinishReason)
		}
		if got.Message.Content != "Query data sample:" {
			t.Errorf("content = %q, want %q", got.Message.Content, "Query data sample:")
		}
	})

	t.Run("process_audio_sample_noun_dispatches", func(t *testing.T) {
		comp := &Completion{
			Message: Message{
				Role:    RoleAssistant,
				Content: "Process audio sample:\n```json\n{\"name\": \"sentinel\", \"arguments\": {\"target\": \"prod\"}}\n```",
			},
			FinishReason: "stop",
		}
		got := normalizeCompletionToolCalls(comp, fixtureOfferedTools())
		if len(got.Message.ToolCalls) != 1 {
			t.Fatalf("expected 1 tool call, got %d", len(got.Message.ToolCalls))
		}
		if got.Message.ToolCalls[0].Function.Name != "sentinel" {
			t.Errorf("tool name = %q, want sentinel", got.Message.ToolCalls[0].Function.Name)
		}
		if got.FinishReason != "tool_calls" {
			t.Errorf("finish_reason = %q, want tool_calls", got.FinishReason)
		}
		if got.Message.Content != "Process audio sample:" {
			t.Errorf("content = %q, want %q", got.Message.Content, "Process audio sample:")
		}
	})
}

func TestLiftTextToolCalls_ExampleSuppression(t *testing.T) {
	cases := []struct {
		name        string
		content     string
		wantCalls   int
		wantName    string
		wantContent string
	}{
		{
			name:        "hermes_example_suppressed",
			content:     "Here is an example:\n<tool_call>{\"name\": \"Bash\", \"arguments\": {\"command\": \"ls\"}}</tool_call>",
			wantCalls:   0,
			wantContent: "Here is an example:\n<tool_call>{\"name\": \"Bash\", \"arguments\": {\"command\": \"ls\"}}</tool_call>",
		},
		{
			name:        "mistral_example_suppressed",
			content:     "For example:\n[TOOL_CALLS][{\"name\": \"Bash\", \"arguments\": {\"command\": \"ls\"}}]",
			wantCalls:   0,
			wantContent: "For example:\n[TOOL_CALLS][{\"name\": \"Bash\", \"arguments\": {\"command\": \"ls\"}}]",
		},
		{
			name:        "llama_python_example_suppressed",
			content:     "Here is an example:\n<|python_tag|>{\"name\": \"Bash\", \"arguments\": {\"command\": \"ls\"}}<|eom_id|>",
			wantCalls:   0,
			wantContent: "Here is an example:\n<|python_tag|>{\"name\": \"Bash\", \"arguments\": {\"command\": \"ls\"}}<|eom_id|>",
		},
		{
			name:        "bare_qwen_example_suppressed",
			content:     "Here is an example:\n<function=Bash>\n<parameter=command>\nls\n</parameter>\n</function>",
			wantCalls:   0,
			wantContent: "Here is an example:\n<function=Bash>\n<parameter=command>\nls\n</parameter>\n</function>",
		},
		{
			name:        "query_data_sample_noun_dispatches",
			content:     "Query data sample:\n```json\n{\"name\": \"Bash\", \"arguments\": {\"command\": \"ls\"}}\n```",
			wantCalls:   1,
			wantName:    "Bash",
			wantContent: "Query data sample:",
		},
		{
			name:        "process_audio_sample_noun_dispatches",
			content:     "Process audio sample:\n```json\n{\"name\": \"Bash\", \"arguments\": {\"command\": \"ls\"}}\n```",
			wantCalls:   1,
			wantName:    "Bash",
			wantContent: "Process audio sample:",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := LiftTextToolCalls(Message{Role: RoleAssistant, Content: tc.content}, fixtureOfferedTools())
			if len(m.ToolCalls) != tc.wantCalls {
				t.Fatalf("got %d tool calls, want %d", len(m.ToolCalls), tc.wantCalls)
			}
			if tc.wantCalls > 0 && m.ToolCalls[0].Function.Name != tc.wantName {
				t.Errorf("tool name = %q, want %q", m.ToolCalls[0].Function.Name, tc.wantName)
			}
			if m.Content != tc.wantContent {
				t.Errorf("content = %q, want %q", m.Content, tc.wantContent)
			}
		})
	}
}

// TestParseQwenFunctionToolCallParameterForms pins the Qwen3-coder/Ornith XML parameter
// forms the wrapped <tool_call><function=...> parser accepts, including the small-distill
// near-miss `<path>VALUE</parameter>` observed live from Qwen3.8-4B (which previously
// lifted as read {} — a fabricated empty-args call). A non-empty body that cannot be
// parsed must fail closed: no call is lifted and the content is preserved verbatim.
func TestParseQwenFunctionToolCallParameterForms(t *testing.T) {
	t.Parallel()
	wrapFn := func(fn, body string) string {
		return "<tool_call>\n<function=" + fn + ">\n" + body + "</function>\n</tool_call>"
	}
	wrap := func(body string) string { return wrapFn("read", body) }
	cases := []struct {
		name     string
		content  string
		wantArgs map[string]any // nil means: no call lifted, content untouched
		wantFn   string         // empty means "read"
	}{
		{"canonical", wrap("<parameter=path>\ngo.mod\n</parameter>\n"), map[string]any{"path": "go.mod"}, ""},
		{"distill_key_tag_parameter_closer", wrap("<path>platform/featureindex/repo_roots.go\n</parameter>\n"), map[string]any{"path": "platform/featureindex/repo_roots.go"}, ""},
		{"key_tag_shorthand", wrap("<path>go.mod</path>\n"), map[string]any{"path": "go.mod"}, ""},
		{"parameter_open_key_closer", wrap("<parameter=path>go.mod</path>\n"), map[string]any{"path": "go.mod"}, ""},
		{"empty_body_zero_arg", wrap(""), map[string]any{}, ""},
		{"multi_param_json_typed", wrap("<parameter=path>\ngo.mod\n</parameter>\n<parameter=offset>\n10\n</parameter>\n"), map[string]any{"path": "go.mod", "offset": float64(10)}, ""},
		{"prose_body_fails_closed", wrap("please read go.mod\n"), nil, ""},
		{"unclosed_parameter_fails_closed", wrap("<parameter=path>go.mod\n"), nil, ""},
		{"canonical_value_contains_own_key_closer", wrapFn("write", "<parameter=path>a.xml</parameter><parameter=content><feed><content>x</content></feed></parameter>\n"), map[string]any{"path": "a.xml", "content": "<feed><content>x</content></feed>"}, "write"},
		{"key_named_parameter_fails_closed", wrap("<parameter>v</parameter>\n"), nil, ""},
	}
	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got := LiftTextToolCalls(Message{Role: RoleAssistant, Content: tc.content}, offeredTestNames("read", "write"))
			if tc.wantArgs == nil {
				for _, call := range got.ToolCalls {
					if call.Function.Arguments == "{}" {
						t.Fatalf("fabricated empty-args call %q from unparseable body", call.Function.Name)
					}
				}
				if len(got.ToolCalls) != 0 {
					t.Fatalf("tool calls = %d, want 0 for unparseable body; calls=%+v", len(got.ToolCalls), got.ToolCalls)
				}
				if got.Content != tc.content {
					t.Fatalf("content modified: %q", got.Content)
				}
				return
			}
			if len(got.ToolCalls) != 1 {
				t.Fatalf("tool calls = %d, want 1; content=%q", len(got.ToolCalls), got.Content)
			}
			call := got.ToolCalls[0]
			wantFn := tc.wantFn
			if wantFn == "" {
				wantFn = "read"
			}
			if call.Function.Name != wantFn {
				t.Fatalf("name = %q, want %s", call.Function.Name, wantFn)
			}
			var args map[string]any
			if err := json.Unmarshal([]byte(call.Function.Arguments), &args); err != nil {
				t.Fatalf("arguments %q not JSON: %v", call.Function.Arguments, err)
			}
			if !reflect.DeepEqual(args, tc.wantArgs) {
				t.Fatalf("arguments = %v, want %v", args, tc.wantArgs)
			}
			if strings.TrimSpace(got.Content) != "" {
				t.Fatalf("lifted call remained in content: %q", got.Content)
			}
		})
	}
}

// fixtureOfferedTools declares the names exercised by the historical dialect
// fixtures. New offered-set tests construct their own deliberately narrow set.
func fixtureOfferedTools() OfferedTools {
	return offeredTestNames("Bash", "Read", "Write", "X", "bash", "get_weather", "inspect_file", "lookup", "ls", "person", "probe", "record_metric", "record_probe", "search", "sentinel", "status_report", "book", "x")
}
func offeredTestNames(names ...string) OfferedTools {
	tools := make([]ToolDef, len(names))
	for i, name := range names {
		tools[i] = ToolDef{Type: "function", Function: ToolDefFunction{Name: name}}
	}
	return NewOfferedTools(tools)
}

// fak-test:runtime fast est=100ms lane=default
func TestLiftTextToolCallsOfferedBoundary(t *testing.T) {
	read := offeredTestNames("Read")
	for _, content := range []string{
		` {"name":"Bash","arguments":{}} `,
		`<tool_call>{"name":"Bash","arguments":{}}</tool_call>`,
		`<function_call>{"name":"Bash","arguments":{}}</function_call>`,
		`<|python_tag|>{"name":"Bash","arguments":{}}`,
		`[TOOL_CALLS][{"name":"Bash","arguments":{}},{"name":"Read","arguments":{}}]`,
		"```json\n[{\"name\":\"Read\"},{\"name\":\"Bash\"}]\n```",
		`[{"name":"Read"},{"name":"Bash"}]`,
		`<tool_call><function=Bash><parameter=command>ls</parameter></function></tool_call>`,
		`<function=Bash><parameter=command>ls</parameter></function>`,
	} {
		for _, offered := range []OfferedTools{{}, read} {
			got := LiftTextToolCalls(Message{Content: content}, offered)
			if got.Content != content || len(got.ToolCalls) != 0 {
				t.Fatalf("preserved %q became %+v", content, got)
			}
		}
	}
	unknown := `<tool_call><function=Bash><parameter=command>ls</parameter></function></tool_call>`
	content := `<tool_call>{"name":"Read","arguments":{}}</tool_call>` + unknown
	got := LiftTextToolCalls(Message{Content: content}, read)
	if len(got.ToolCalls) != 1 || got.ToolCalls[0].Function.Name != "Read" || got.Content != unknown {
		t.Fatalf("mixed blocks: %+v", got)
	}
	comp := normalizeCompletionToolCalls(&Completion{Message: Message{Content: unknown}, FinishReason: "tool_calls"}, read)
	if !comp.ToolCallsDropped || comp.ToolCallsDroppedReason != abi.ReasonUnknownTool || comp.Message.Content != "" {
		t.Fatalf("unknown refusal: %+v", comp)
	}
	structured := Message{Content: unknown, ToolCalls: []ToolCall{{Function: Func{Name: "Bash"}}}}
	if !reflect.DeepEqual(LiftTextToolCalls(structured, read), structured) {
		t.Fatal("structured call changed")
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestLiftTextToolCallsRepairsOnlySafeSlips(t *testing.T) {
	read := offeredTestNames("Read")

	for _, tc := range []struct {
		name    string
		content string
		args    string
	}{
		{
			name:    "closed hermes object",
			content: `<tool_call>{"name":"Read","arguments":{"path":"go.mod",},}</tool_call>`,
			args:    `{"path":"go.mod"}`,
		},
		{
			name:    "closed fenced object",
			content: "```tool_call\n{\"name\":\"Read\",\"arguments\":{\"path\":\"go.mod\",},}\n```",
			args:    `{"path":"go.mod"}`,
		},
		{
			name:    "closed fenced array",
			content: "```json\n[{\"name\":\"Read\",\"arguments\":{\"path\":\"go.mod\",},},]\n```",
			args:    `{"path":"go.mod"}`,
		},
		{
			name:    "closed mistral array",
			content: `[TOOL_CALLS][{"name":"Read","arguments":{"path":"go.mod",},},]`,
			args:    `{"path":"go.mod"}`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := LiftTextToolCalls(Message{Content: tc.content}, read)
			if len(got.ToolCalls) != 1 || got.ToolCalls[0].Function.Name != "Read" || got.ToolCalls[0].Function.Arguments != tc.args || got.Content != "" {
				t.Fatalf("safe slip not lifted exactly: %+v", got)
			}
		})
	}

	valid := `<tool_call>{"name":"Read","arguments": { "path": "a,} \"quoted\"" }}</tool_call>`
	got := LiftTextToolCalls(Message{Content: valid}, read)
	if len(got.ToolCalls) != 1 || got.ToolCalls[0].Function.Arguments != `{ "path": "a,} \"quoted\"" }` {
		t.Fatalf("valid arguments changed: %+v", got)
	}

	for _, content := range []string{
		`<tool_call>{"name":"Bash","arguments":{"command":"echo ok",},}</tool_call>`,
		"```json\n[{\"name\":\"Read\",\"arguments\":{},},{\"name\":\"Bash\",\"arguments\":{},},]\n```",
	} {
		got := LiftTextToolCalls(Message{Content: content}, read)
		if len(got.ToolCalls) != 0 || got.Content != content {
			t.Fatalf("unoffered repaired block changed: %+v", got)
		}
	}

	for _, content := range []string{
		`<tool_call>{"name":"Read","arguments":{"path":"cut`,
		`<tool_call>{"name":"Read","arguments":{"path":"cut},}</tool_call>`,
		`<tool_call>{"name":"Read","arguments":{,}}</tool_call>`,
		"```json\n{\"name\":\"Read\",\"arguments\":{\"path\":\"go.mod\",},}",
		`<tool_call>{"name":"Read","arguments":{"path":[1,2},},}</tool_call>`,
		`{"name":"Read","arguments":{"path":"go.mod",},}`,
	} {
		got := LiftTextToolCalls(Message{Content: content}, read)
		if len(got.ToolCalls) != 0 || got.Content != content {
			t.Fatalf("truncated or ambiguous block lifted: %+v", got)
		}
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestOfferedToolsSnapshotAndEmptyExtension(t *testing.T) {
	tools := []ToolDef{{Function: ToolDefFunction{Name: "Read"}}}
	ctx := WithTextToolExtension(context.Background(), func(name string) bool { return name == "restore" })
	offered := offeredToolsFor(ctx, tools)
	tools[0].Function.Name = "Bash"
	if !offered.allows("Read") || offered.allows("Bash") || !offered.allows("restore") {
		t.Fatal("offered snapshot changed")
	}
	if offeredToolsFor(ctx, nil).allows("restore") {
		t.Fatal("inherited extension widened empty request")
	}
}

// fak-test:runtime fast est=5ms
func TestAgentTruncatedToolCallSignal(t *testing.T) {
	offered := NewOfferedTools([]ToolDef{
		{Function: ToolDefFunction{Name: "Bash"}},
		{Function: ToolDefFunction{Name: "Read"}},
	})

	t.Run("unrepaired_truncated_call_yields_signal_not_final_answer", func(t *testing.T) {
		comp := &Completion{
			FinishReason: "length",
			Message: Message{
				Role:    RoleAssistant,
				Content: "I'll list the files:\n<|python_tag|>{\"name\": \"Bash\", \"arguments\": {\"command\": \"ls -la\"",
			},
			Usage: Usage{CompletionTokens: 256},
		}
		sig, err := TruncatedToolCall(comp)
		if !errors.Is(err, ErrTruncatedToolCall) {
			t.Fatalf("err = %v, want ErrTruncatedToolCall", err)
		}
		if sig.ToolName != "Bash" || sig.FinishReason != "length" || sig.OutputTokens != 256 {
			t.Fatalf("signal = %+v, want Bash/length/256", sig)
		}
		if !strings.Contains(sig.Fragment, `"command"`) {
			t.Fatalf("fragment %q lost the partial arguments", sig.Fragment)
		}
		// Fixture: 256 tokens against a ~50-byte call, so the budget went to preamble
		// and reasoning rather than the call itself: the preamble-heavy wording.
		fb := sig.Feedback()
		if fb.Role != RoleUser || !strings.Contains(fb.Content, "Send the tool call first with no preamble") {
			t.Fatalf("feedback = %+v, want user-role preamble-heavy instruction", fb)
		}
		// Not a final answer: the lift path fabricates no call from the husk.
		lifted := LiftTextToolCalls(comp.Message, offered)
		if len(lifted.ToolCalls) != 0 {
			t.Fatalf("lift fabricated %d calls from a truncated block", len(lifted.ToolCalls))
		}
	})

	t.Run("repairable_call_is_unaffected", func(t *testing.T) {
		// Closed payload with a trailing comma: RepairClosedJSON fixes it, the
		// existing lift path takes it, and no truncation signal fires.
		comp := &Completion{
			FinishReason: "stop",
			Message: Message{
				Role:    RoleAssistant,
				Content: "<|python_tag|>{\"name\": \"Bash\", \"arguments\": {\"command\": \"ls\",}}<|eom_id|>",
			},
		}
		lifted := LiftTextToolCalls(comp.Message, offered)
		if len(lifted.ToolCalls) != 1 || lifted.ToolCalls[0].Function.Name != "Bash" {
			t.Fatalf("repairable call did not lift: %+v", lifted)
		}
		if sig, err := TruncatedToolCall(comp); err != nil || sig.ToolName != "" {
			t.Fatalf("repairable call signaled (%+v, %v)", sig, err)
		}
	})

	t.Run("closed_payload_under_length_finish_is_not_truncation", func(t *testing.T) {
		// The provider stopped exactly at a closed block boundary: repairable,
		// so no signal even under an output-limit finish.
		comp := &Completion{
			FinishReason: "length",
			Message: Message{
				Role:    RoleAssistant,
				Content: "<|python_tag|>{\"name\": \"Bash\", \"arguments\": {\"command\": \"ls\"}}<|eom_id|>",
			},
		}
		if sig, err := TruncatedToolCall(comp); err != nil || sig.ToolName != "" {
			t.Fatalf("closed payload signaled (%+v, %v)", sig, err)
		}
	})

	t.Run("non_output_limit_finish_does_not_signal", func(t *testing.T) {
		for _, finish := range []string{"stop", "tool_calls", ""} {
			comp := &Completion{
				FinishReason: finish,
				Message:      Message{Role: RoleAssistant, Content: `<tool_response>{"name": "Bash", "arguments": {"command": "ls`},
			}
			if sig, err := TruncatedToolCall(comp); err != nil || sig.ToolName != "" {
				t.Fatalf("finish=%q signaled (%+v, %v)", finish, sig, err)
			}
		}
	})

	t.Run("content_filter_finish_signals", func(t *testing.T) {
		comp := &Completion{
			FinishReason: "Content_Filter", // case/space-insensitive normalization
			Message:      Message{Role: RoleAssistant, Content: `Calling now: <tool_call>{"name": "Read", "arguments": {"path": "/etc/ho`},
		}
		sig, err := TruncatedToolCall(comp)
		if !errors.Is(err, ErrTruncatedToolCall) {
			t.Fatalf("err = %v, want ErrTruncatedToolCall", err)
		}
		if sig.ToolName != "Read" || sig.FinishReason != "content_filter" {
			t.Fatalf("signal = %+v, want Read/content_filter", sig)
		}
	})

	t.Run("structured_calls_win", func(t *testing.T) {
		comp := &Completion{
			FinishReason: "length",
			Message: Message{
				Role:      RoleAssistant,
				ToolCalls: []ToolCall{{ID: "c1", Type: "function", Function: Func{Name: "Bash", Arguments: `{"command":"ls"}`}}},
			},
		}
		if sig, err := TruncatedToolCall(comp); err != nil || sig.ToolName != "" {
			t.Fatalf("structured completion signaled (%+v, %v)", sig, err)
		}
	})

	t.Run("qwen_antl_truncated", func(t *testing.T) {
		comp := &Completion{
			FinishReason: "length",
			Message:      Message{Role: RoleAssistant, Content: `<function=Bash>\n<parameter=command>ls -la`},
		}
		sig, err := TruncatedToolCall(comp)
		if !errors.Is(err, ErrTruncatedToolCall) {
			t.Fatalf("err = %v, want ErrTruncatedToolCall", err)
		}
		if sig.ToolName != "Bash" {
			t.Fatalf("signal = %+v, want tool name Bash", sig)
		}
	})

	t.Run("bare_json_truncated", func(t *testing.T) {
		comp := &Completion{
			FinishReason: "length",
			Message:      Message{Role: RoleAssistant, Content: `{"name": "Bash", "arguments": {"command": "ls`},
		}
		sig, err := TruncatedToolCall(comp)
		if !errors.Is(err, ErrTruncatedToolCall) {
			t.Fatalf("err = %v, want ErrTruncatedToolCall", err)
		}
		if sig.ToolName != "Bash" {
			t.Fatalf("signal = %+v, want tool name Bash", sig)
		}
	})

	t.Run("unclosed_fence", func(t *testing.T) {
		comp := &Completion{
			FinishReason: "length",
			Message:      Message{Role: RoleAssistant, Content: "Calling the tool:\n```json\n{\"name\": \"Bash\", \"arguments\": {\"command\": \"ls\""},
		}
		sig, err := TruncatedToolCall(comp)
		if !errors.Is(err, ErrTruncatedToolCall) {
			t.Fatalf("err = %v, want ErrTruncatedToolCall", err)
		}
		if sig.ToolName != "Bash" {
			t.Fatalf("signal = %+v, want tool name Bash", sig)
		}
	})

	t.Run("closed_non_tool_json_is_not_truncation", func(t *testing.T) {
		for _, content := range []string{`{"foo": 1}`, `{"name": "x"}`} {
			comp := &Completion{FinishReason: "length", Message: Message{Role: RoleAssistant, Content: content}}
			if sig, err := TruncatedToolCall(comp); err != nil || sig.ToolName != "" {
				t.Fatalf("content %q signaled (%+v, %v)", content, sig, err)
			}
		}
	})

	t.Run("fragment_capped_at_fragmentCap", func(t *testing.T) {
		long := strings.Repeat("a", fragmentCap+64)
		comp := &Completion{
			FinishReason: "length",
			Message:      Message{Role: RoleAssistant, Content: `{"name": "Bash", "arguments": {"command": "` + long},
		}
		sig, err := TruncatedToolCall(comp)
		if !errors.Is(err, ErrTruncatedToolCall) {
			t.Fatalf("err = %v, want ErrTruncatedToolCall", err)
		}
		if len(sig.Fragment) != fragmentCap {
			t.Fatalf("fragment length = %d, want %d", len(sig.Fragment), fragmentCap)
		}
	})

	t.Run("nil_and_empty_completions", func(t *testing.T) {
		if sig, err := TruncatedToolCall(nil); err != nil || sig.ToolName != "" {
			t.Fatalf("nil completion signaled (%+v, %v)", sig, err)
		}
		comp := &Completion{FinishReason: "length", Message: Message{Role: RoleAssistant}}
		if sig, err := TruncatedToolCall(comp); err != nil || sig.ToolName != "" {
			t.Fatalf("empty content signaled (%+v, %v)", sig, err)
		}
	})
}

// fak-test:runtime fast est=5ms lane=default
func TestNextGeneratedToolCallIDUniqueAcrossTurns(t *testing.T) {
	t.Parallel()
	offered := offeredTestNames("Read", "Bash")
	turn1 := normalizeCompletionToolCalls(&Completion{
		FinishReason: "tool_calls",
		Message: Message{
			Role:      RoleAssistant,
			ToolCalls: []ToolCall{{Type: "function", Function: Func{Name: "Read", Arguments: `{"file_path":"a.go"}`}}},
		},
	}, offered)
	turn2 := normalizeCompletionToolCalls(&Completion{
		FinishReason: "tool_calls",
		Message: Message{
			Role:      RoleAssistant,
			ToolCalls: []ToolCall{{Type: "function", Function: Func{Name: "Bash", Arguments: `{"command":"ls"}`}}},
		},
	}, offered)
	if len(turn1.Message.ToolCalls) != 1 || len(turn2.Message.ToolCalls) != 1 {
		t.Fatalf("expected 1 call per turn, got %d and %d", len(turn1.Message.ToolCalls), len(turn2.Message.ToolCalls))
	}
	id1, id2 := turn1.Message.ToolCalls[0].ID, turn2.Message.ToolCalls[0].ID
	if id1 == "" || id2 == "" {
		t.Fatalf("expected non-empty generated IDs, got %q and %q", id1, id2)
	}
	if id1 == id2 {
		t.Fatalf("generated tool call IDs collided across turns: %q == %q", id1, id2)
	}
}

// fak-test:runtime fast est=5ms
func TestUnofferedTextLiftDropsForStopFinish(t *testing.T) {
	read := offeredTestNames("Read")
	for name, content := range map[string]string{
		"inkling2": `<|message_model|>Delete<|content_invoke_tool_json|>{"name":"Delete","args":{}}<|end_message|>`,
		"hermes":   `<tool_call>{"name":"Delete","arguments":{}}</tool_call>`,
	} {
		comp := normalizeCompletionToolCalls(&Completion{Message: Message{Content: content}, FinishReason: "stop"}, read)
		if !comp.ToolCallsDropped || comp.ToolCallsDroppedReason != abi.ReasonUnknownTool {
			t.Fatalf("%s: dropped=%v reason=%v, want an unknown-tool drop", name, comp.ToolCallsDropped, comp.ToolCallsDroppedReason)
		}
		if comp.Message.Content != "" || len(comp.Message.ToolCalls) != 0 {
			t.Fatalf("%s: raw call text shipped as content: %q", name, comp.Message.Content)
		}
	}
}

// fak-test:runtime fast est=5ms
func TestMarkupOpenerWithoutCallIsDroppedAsMalformed(t *testing.T) {
	read := offeredTestNames("Read")
	for name, content := range map[string]string{
		"inkling2 invoke": `<|message_model|>Read<|content_invoke_tool_json|>{"name":"Read","args":{"path":"a.go"`,
		"dsml tool_calls": "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"Read\">",
		"function opener": `<function=Read><parameter=path>a.go`,
	} {
		comp := &Completion{Message: Message{Content: content}, FinishReason: "stop"}
		markInKernelDroppedToolCalls(comp, read)
		if !comp.ToolCallsDropped || comp.ToolCallsDroppedReason != abi.ReasonMalformed {
			t.Fatalf("%s: dropped=%v reason=%v, want a malformed drop", name, comp.ToolCallsDropped, comp.ToolCallsDroppedReason)
		}
	}
}

// fak-test:runtime fast est=5ms
func TestInkling2InvokeMarkerIsTextToolCandidate(t *testing.T) {
	truncated := `<|message_model|>Bash<|content_invoke_tool_json|>{"name":"Bash","args":{"command":"l`
	if !hasTextToolCandidate(truncated) {
		t.Fatalf("truncated inkling2 invoke is not a tool candidate: %q", truncated)
	}
}

// fak-test:runtime fast est=5ms
func TestInkling2ArgumentsAliasesLift(t *testing.T) {
	bash := offeredTestNames("Bash")
	for name, payload := range map[string]string{
		"arguments":          `{"name":"Bash","arguments":{"command":"rm -rf build"}}`,
		"function.arguments": `{"function":{"name":"Bash","arguments":{"command":"rm -rf build"}}}`,
	} {
		content := `<|message_model|>Bash<|content_invoke_tool_json|>` + payload + `<|end_message|>`
		got := LiftTextToolCalls(Message{Content: content}, bash)
		if len(got.ToolCalls) != 1 || got.ToolCalls[0].Function.Arguments != `{"command":"rm -rf build"}` {
			t.Fatalf("%s: calls=%+v, want the rm command preserved", name, got.ToolCalls)
		}
	}
}

// fak-test:runtime fast est=5ms
func TestInkling2AbsentArgumentsAreRefused(t *testing.T) {
	absent := `<|message_model|>Bash<|content_invoke_tool_json|>{"name":"Bash"}<|end_message|>`
	got := LiftTextToolCalls(Message{Content: absent}, offeredTestNames("Bash"))
	if len(got.ToolCalls) != 0 || got.Content != absent {
		t.Fatalf("call with no argument key lifted as %+v", got.ToolCalls)
	}
}

// fak-test:runtime fast est=5ms
func TestInkling2RefusedBlockIsDroppedOnEveryFinish(t *testing.T) {
	absent := `<|message_model|>Bash<|content_invoke_tool_json|>{"name":"Bash"}<|end_message|>`
	for _, finish := range []string{"stop", "tool_calls"} {
		comp := normalizeCompletionToolCalls(&Completion{Message: Message{Content: absent}, FinishReason: finish}, offeredTestNames("Bash"))
		if !comp.ToolCallsDropped || comp.ToolCallsDroppedReason != abi.ReasonMalformed {
			t.Fatalf("finish=%s: dropped=%v reason=%v, want a malformed drop", finish, comp.ToolCallsDropped, comp.ToolCallsDroppedReason)
		}
		if comp.Message.Content != "" || len(comp.Message.ToolCalls) != 0 {
			t.Fatalf("finish=%s: refused call text shipped as content: %q", finish, comp.Message.Content)
		}
	}
}

// fak-test:runtime fast est=5ms
func TestInkling2NullArgsDoesNotShadowArgumentAlias(t *testing.T) {
	content := `<|message_model|>Bash<|content_invoke_tool_json|>{"name":"Bash","args":null,"arguments":{"command":"rm -rf build"}}<|end_message|>`
	got := LiftTextToolCalls(Message{Content: content}, offeredTestNames("Bash"))
	if len(got.ToolCalls) != 1 || got.ToolCalls[0].Function.Arguments != `{"command":"rm -rf build"}` {
		t.Fatalf("calls=%+v, want the rm command from the populated alias", got.ToolCalls)
	}
}

// fak-test:runtime fast est=5ms
func TestQuotedCallOpenerInProseIsNotDropped(t *testing.T) {
	for _, content := range []string{
		"Qwen writes calls as <function=name> blocks.",
		"Hermes writes calls as <tool_call> blocks.",
	} {
		comp := &Completion{Message: Message{Content: content}, FinishReason: "stop"}
		markInKernelDroppedToolCalls(comp, offeredTestNames("Read"))
		if comp.ToolCallsDropped {
			t.Fatalf("quoted opener in prose dropped as a call: %q reason=%v", content, comp.ToolCallsDroppedReason)
		}
	}
}

// fak-test:runtime fast est=5ms
func TestTextToolCallIDsAreMintedUnique(t *testing.T) {
	got := LiftTextToolCalls(Message{Content: `<tool_call>{"name":"Read","arguments":{}}</tool_call>`}, offeredTestNames("Read"))
	if len(got.ToolCalls) != 1 {
		t.Fatalf("calls=%+v, want one lifted call", got.ToolCalls)
	}
	if id := got.ToolCalls[0].ID; !strings.HasPrefix(id, "call_text_") || len(id) != len("call_text_")+24 {
		t.Fatalf("id=%q, want call_text_ + 24 hex chars", id)
	}
}

// A mixed turn (a surviving offered structured call beside an unoffered text-form
// call) must not ship the refused call markup as content. The structured call is kept.
func TestNormalizeMixedTurnStripsUnofferedTextBlock(t *testing.T) {
	comp := &Completion{
		Message: Message{
			Content:   `before <tool_call>{"name":"Bash","arguments":{}}</tool_call> after`,
			ToolCalls: []ToolCall{{ID: "call_struct", Type: "function", Function: Func{Name: "Read", Arguments: `{"path":"go.mod"}`}}},
		},
		FinishReason: "tool_calls",
	}
	got := normalizeCompletionToolCalls(comp, offeredTestNames("Read"))
	if got.Message.Content != "before  after" {
		t.Fatalf("content = %q, want the unoffered block stripped", got.Message.Content)
	}
	if len(got.Message.ToolCalls) != 1 || got.Message.ToolCalls[0].Function.Name != "Read" {
		t.Fatalf("surviving offered call lost: %+v", got.Message.ToolCalls)
	}
	if got.ToolCallsDropped {
		t.Fatal("a turn with a surviving call must not be marked dropped")
	}
}

// fak-test:runtime fast est=1s lane=default
func TestNormalizeMixedTurnStripsArrayGroupWithUnofferedSibling(t *testing.T) {
	content := `before [TOOL_CALLS][{"name":"Read","arguments":{"path":"a"}},{"name":"Bash","arguments":{"command":"ls"}}] after`
	comp := &Completion{
		Message: Message{Role: RoleAssistant, Content: content, ToolCalls: []ToolCall{
			{ID: "call_1", Type: "function", Function: Func{Name: "Read", Arguments: `{"path":"a"}`}},
		}},
		FinishReason: "tool_calls",
	}
	got := normalizeCompletionToolCalls(comp, NewOfferedTools([]ToolDef{{Type: "function", Function: ToolDefFunction{Name: "Read", Parameters: []byte(`{"type":"object"}`)}}}))
	if strings.Contains(got.Message.Content, "Bash") || strings.Contains(got.Message.Content, "TOOL_CALLS") {
		t.Fatalf("unoffered array member leaked: %q", got.Message.Content)
	}
	if !strings.HasPrefix(got.Message.Content, "before") || !strings.HasSuffix(got.Message.Content, "after") {
		t.Fatalf("prose around the group lost: %q", got.Message.Content)
	}
}
