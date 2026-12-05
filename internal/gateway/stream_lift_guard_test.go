package gateway

import (
	"fmt"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func feedGuard(t *testing.T, content string, chunkSize int) string {
	t.Helper()
	var live strings.Builder
	g := newLiftGuard(func(s string) error { live.WriteString(s); return nil })
	for i := 0; i < len(content); i += chunkSize {
		end := i + chunkSize
		if end > len(content) {
			end = len(content)
		}
		if err := g.write(content[i:end]); err != nil {
			t.Fatalf("guard.write: %v", err)
		}
	}
	if g.streamed() != live.String() {
		t.Fatalf("streamed() = %q but emitted %q", g.streamed(), live.String())
	}
	return live.String()
}

func TestLiftGuardStreamsPrefixOfLiftedContentAndNeverLeaksDialect(t *testing.T) {
	cases := []struct {
		name    string
		content string
	}{
		{"plain prose", "Let me check the weather for you right now."},
		{"prose ending in lt", "compare a < b and continue"},
		{"hermes call only", `<tool_call>{"name":"get_weather","arguments":{"city":"SF"}}</tool_call>`},
		{"prose then hermes call", `Sure, checking now. <tool_call>{"name":"get_weather","arguments":{"city":"SF"}}</tool_call>`},
		{"function_call tag", `<function_call>{"name":"do_x","arguments":{}}</function_call>`},
		{"llama python tag", `<|python_tag|>{"name":"do_x","arguments":{"a":1}}<|eom_id|>`},
		{"mistral tool calls", `[TOOL_CALLS][{"name":"do_x","arguments":{}}]`},
		{"inkling2 invoke only", `<|message_model|>do_x<|content_invoke_tool_json|>{"name":"do_x","args":{"command":"rm -rf build"}}<|end_message|>`},
		{"prose then inkling2 invoke", `Checking. <|message_model|>do_x<|content_invoke_tool_json|>{"name":"do_x","args":{"a":1}}<|end_message|>`},
		{"deepseek dsml call", "Running it.\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"do_x\">\n<｜DSML｜parameter name=\"a\" string=\"false\">1</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>"},
		{"bare qwen function call", "Let me run it.\n<function=do_x>\n<parameter=a>\n1\n</parameter>\n</function>"},
		{"fenced json call", "```json\n{\"name\":\"do_x\",\"arguments\":{}}\n```"},
		{"fenced bare call no hint", "```\n{\"name\":\"do_x\",\"arguments\":{}}\n```"},
		{"bare json call", `{"name":"do_x","arguments":{"a":1}}`},
		{"bare json call leading ws", `   {"name":"do_x","arguments":{"a":1}}`},
		{"prose then fenced call", "Working on it.\n```json\n{\"name\":\"do_x\",\"arguments\":{}}\n```"},
		{"code fence then json call", "First:\n```python\nprint(1)\n```\nthen:\n```json\n{\"name\":\"do_x\",\"arguments\":{}}\n```"},
		{"code fence not a call", "Here is code:\n```python\nprint('hello world')\n```\nAll done."},
		{"prose inline backticks", "Use the `ls` command to list files in the directory tree."},
		{"json answer not a call", `{"answer":42,"note":"the computed result here"}`},
		{"js fence not a call", "```js\nconst x = {a: 1}\n```"},
	}
	for _, tc := range cases {
		lifted := agent.LiftTextToolCalls(agent.Message{Content: tc.content}, offeredWireNames("get_weather", "do_x"))
		cleaned := lifted.Content
		for _, chunk := range []int{1, 2, 3, 4, 7, 13, 1000} {
			t.Run(fmt.Sprintf("%s/chunk=%d", tc.name, chunk), func(t *testing.T) {
				streamed := feedGuard(t, tc.content, chunk)
				full := streamed + liftRemainder(streamed, cleaned)

				if strings.TrimSpace(full) != strings.TrimSpace(cleaned) {
					t.Fatalf("client content = %q, want %q (streamed=%q)", full, cleaned, streamed)
				}

				if ts := strings.TrimSpace(streamed); ts != "" && !strings.HasPrefix(cleaned, ts) {
					t.Fatalf("live bytes %q are not a prefix of lifted content %q — a stripped span leaked", streamed, cleaned)
				}

				if len(lifted.ToolCalls) > 0 {
					for _, marker := range append(append([]string{}, delimitedToolCallTags...), `"arguments"`, `"name"`) {
						if strings.Contains(streamed, marker) {
							t.Fatalf("buried-call marker %q leaked into live stream: %q", marker, streamed)
						}
					}
				}
			})
		}
	}
}

func TestLiftGuardStreamsCodeBlockLiveNotJustAtFinalize(t *testing.T) {
	content := "Here is the code:\n```python\nfor i in range(10):\n    print(i)\n```\n"
	streamed := feedGuard(t, content, 4)
	if !strings.Contains(streamed, "```python") {
		t.Fatalf("code fence opener was held, not streamed live: %q", streamed)
	}
	if !strings.Contains(streamed, "print(i)") {
		t.Fatalf("code body was held, not streamed live: %q", streamed)
	}
	if len(streamed) < len(content)-len("```")-1 {
		t.Fatalf("withheld more than a trailing partial-fence tail: streamed %d of %d bytes", len(streamed), len(content))
	}
}

func TestLiftGuardHoldsJSONFenceUntilFinalize(t *testing.T) {
	content := "```json\n{\"name\":\"do_x\",\"arguments\":{\"a\":1}}\n```"
	streamed := feedGuard(t, content, 3)
	if streamed != "" {
		t.Fatalf("JSON-bodied fence leaked into the live stream: %q", streamed)
	}
}

func TestLiftGuardWithholdsSplitDialectOpener(t *testing.T) {
	var live strings.Builder
	g := newLiftGuard(func(s string) error { live.WriteString(s); return nil })
	if err := g.write("ok <tool_c"); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(live.String(), "<tool_c") {
		t.Fatalf("partial opener streamed before completion: %q", live.String())
	}
	if live.String() != "ok " {
		t.Fatalf("prose before the split opener = %q, want %q", live.String(), "ok ")
	}
	if err := g.write(`all>{"name":"x","arguments":{}}</tool_call>`); err != nil {
		t.Fatal(err)
	}
	if live.String() != "ok " {
		t.Fatalf("dialect leaked after completion: %q", live.String())
	}
}

func TestFenceDecisionClassifiesBodies(t *testing.T) {
	cases := []struct {
		in   string
		want fenceVerdict
	}{
		{"```json\n{\"a\":1}", fenceHold},
		{"```\n{\"a\":1}", fenceHold},
		{"```[1,2,3]", fenceHold},
		{"```python\nprint(1)", fenceRelease},
		{"```js\nconst x = 1", fenceRelease},
		{"```jsonx\nx", fenceRelease},
		{"```", fencePending},
		{"```j", fencePending},
		{"```js", fencePending},
		{"```jso", fencePending},
		{"```json", fencePending},
		{"```json\n", fencePending},
	}
	for _, c := range cases {
		if got := fenceDecision(c.in); got != c.want {
			t.Errorf("fenceDecision(%q) = %v, want %v", c.in, got, c.want)
		}
	}
}

func TestLiftRemainderReconciliation(t *testing.T) {
	cases := []struct {
		name              string
		streamed, cleaned string
		want              string
	}{
		{"streamed is full prefix", "hello wor", "hello world", "ld"},
		{"streamed all of cleaned", "hello world", "hello world", ""},
		{"nothing streamed", "", "hello world", "hello world"},
		{"leading whitespace trimmed by lift", "  hello", "hello world", " world"},
		{"divergence emits past common prefix", "abXYZ", "abcdef", "cdef"},
	}
	for _, c := range cases {
		if got := liftRemainder(c.streamed, c.cleaned); got != c.want {
			t.Errorf("%s: liftRemainder(%q,%q) = %q, want %q", c.name, c.streamed, c.cleaned, got, c.want)
		}
	}
}

func TestUTF8FragmentBufferJoinsSplitRunes(t *testing.T) {
	var got strings.Builder
	b := newUTF8FragmentBuffer(func(s string) error {
		if !utf8.ValidString(s) {
			t.Fatalf("emitted invalid UTF-8 fragment %x", []byte(s))
		}
		got.WriteString(s)
		return nil
	})

	want := "A🙂界B"
	for _, frag := range []string{"A\xf0", "\x9f\x99", "\x82\xe7\x95", "\x8cB"} {
		if err := b.write(frag); err != nil {
			t.Fatal(err)
		}
	}
	if err := b.flush(); err != nil {
		t.Fatal(err)
	}
	if got.String() != want {
		t.Fatalf("reassembled %q, want %q", got.String(), want)
	}
}

func TestUTF8FragmentBufferPreservesMalformedInputFallback(t *testing.T) {
	var got strings.Builder
	b := newUTF8FragmentBuffer(func(s string) error { got.WriteString(s); return nil })
	for _, frag := range []string{"ok", "\xff", "done"} {
		if err := b.write(frag); err != nil {
			t.Fatal(err)
		}
	}
	if err := b.flush(); err != nil {
		t.Fatal(err)
	}
	if got.String() != "ok\xffdone" {
		t.Fatalf("emitted bytes %x, want %x", []byte(got.String()), []byte("ok\xffdone"))
	}
}

func TestUTF8FragmentBufferFlushesIncompleteFinalRune(t *testing.T) {
	var emissions []string
	b := newUTF8FragmentBuffer(func(s string) error {
		emissions = append(emissions, s)
		return nil
	})
	if err := b.write("tail\xe2\x82"); err != nil {
		t.Fatal(err)
	}
	if len(emissions) != 1 || emissions[0] != "tail" {
		t.Fatalf("pre-flush emissions = %q, want [tail]", emissions)
	}
	if err := b.flush(); err != nil {
		t.Fatal(err)
	}
	if len(emissions) != 2 || emissions[1] != "\xe2\x82" {
		t.Fatalf("post-flush emissions = %q, want trailing incomplete bytes", emissions)
	}
}
