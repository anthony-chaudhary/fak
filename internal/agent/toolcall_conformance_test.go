package agent

import (
	"strings"
	"testing"
)

// dialectConformanceCase pins one registry dialect: a well-formed block that must
// lift, and a malformed/nameless block that must stay in content untouched.
type dialectConformanceCase struct {
	positive  string
	malformed string
}

var dialectConformanceMatrix = map[string]dialectConformanceCase{
	"deepseek_dsml": {
		positive:  deepSeekDSMLCallsOpen + deepSeekDSMLInvokeOpen + "Bash\">" + deepSeekDSMLParamOpen + "command\" string=\"true\">ls" + deepSeekDSMLParamEnd + deepSeekDSMLInvokeEnd + deepSeekDSMLCallsClose,
		malformed: deepSeekDSMLCallsOpen + deepSeekDSMLInvokeOpen + "Bash\">" + deepSeekDSMLInvokeEnd,
	},
	"inkling2_invoke_tool_json": {
		positive:  inkling2InvokeToolJSON + `{"name":"Bash","args":{"command":"ls"}}` + inkling2EndMessage,
		malformed: inkling2InvokeToolJSON + `{"args":{"command":"ls"}}` + inkling2EndMessage,
	},
	"ergo_ctrl": {
		positive:  ergoFunctionStart + `{"name":"Bash","arguments":{"command":"ls"}}` + ergoFunctionEnd,
		malformed: ergoFunctionStart + `{"arguments":{"command":"ls"}}` + ergoFunctionEnd,
	},
	"hermes": {
		positive:  `<tool_call>{"name":"Bash","arguments":{"command":"ls"}}</tool_call>`,
		malformed: `<tool_call>{"arguments":{"command":"ls"}}</tool_call>`,
	},
	"function_call_tag": {
		positive:  `<function_call>{"name":"Bash","arguments":{"command":"ls"}}</function_call>`,
		malformed: `<function_call>{"arguments":{"command":"ls"}}</function_call>`,
	},
	"llama_python_tag": {
		positive:  `<|python_tag|>{"name":"Bash","arguments":{"command":"ls"}}<|eom_id|>`,
		malformed: `<|python_tag|>{"arguments":{"command":"ls"}}<|eom_id|>`,
	},
	"mistral_tool_calls": {
		positive:  `[TOOL_CALLS][{"name":"Bash","arguments":{"command":"ls"}}]`,
		malformed: `[TOOL_CALLS][{"arguments":{"command":"ls"}}]`,
	},
	"qwen_function_parameter": {
		positive:  "<function=Bash>\n<parameter=command>\nls\n</parameter>\n</function>",
		malformed: "<function=Bash>\n<parameter=command>\nls\n</parameter>\n",
	},
	"fenced_json": {
		positive:  "```json\n{\"name\":\"Bash\",\"arguments\":{\"command\":\"ls\"}}\n```",
		malformed: "```json\n{\"arguments\":{\"command\":\"ls\"}}\n```",
	},
	"bare_json": {
		positive:  `{"name":"Bash","arguments":{"command":"ls"}}`,
		malformed: `{"arguments":{"command":"ls"}}`,
	},
}

func TestLiftTextToolCallsDialectConformanceMatrix(t *testing.T) {
	registered := map[string]bool{}
	for _, d := range toolCallDialects {
		registered[d.name] = true
		if _, ok := dialectConformanceMatrix[d.name]; !ok {
			t.Errorf("registry dialect %q has no conformance case", d.name)
		}
	}
	for name := range dialectConformanceMatrix {
		if !registered[name] {
			t.Errorf("conformance case %q is not in toolCallDialects", name)
		}
	}

	for _, d := range toolCallDialects {
		tc, ok := dialectConformanceMatrix[d.name]
		if !ok {
			continue
		}
		t.Run(d.name+"/positive", func(t *testing.T) {
			var gotDialect string
			offered := fixtureOfferedTools().WithLiftObserver(func(dialect string, _ int) { gotDialect = dialect })
			got := LiftTextToolCalls(Message{Role: RoleAssistant, Content: tc.positive}, offered)
			if len(got.ToolCalls) != 1 {
				t.Fatalf("lifted %d calls, want 1 (content=%q)", len(got.ToolCalls), got.Content)
			}
			call := got.ToolCalls[0]
			if call.Function.Name != "Bash" || !strings.Contains(call.Function.Arguments, "ls") {
				t.Fatalf("call = %+v, want Bash with ls argument", call.Function)
			}
			if gotDialect != d.name {
				t.Fatalf("winning dialect = %q, want %q", gotDialect, d.name)
			}
			if strings.TrimSpace(got.Content) != "" {
				t.Fatalf("content = %q, want lifted block stripped", got.Content)
			}
		})
		t.Run(d.name+"/malformed", func(t *testing.T) {
			got := LiftTextToolCalls(Message{Role: RoleAssistant, Content: tc.malformed}, fixtureOfferedTools())
			if len(got.ToolCalls) != 0 {
				t.Fatalf("malformed block lifted: %+v", got.ToolCalls)
			}
			if got.Content != tc.malformed {
				t.Fatalf("content = %q, want byte-identical %q", got.Content, tc.malformed)
			}
		})
	}
}

// TestLiftTextToolCallsDialectPrecedence pins "first dialect that yields wins; never
// mix dialects": a later dialect must not steal an overlapping or sibling block.
func TestLiftTextToolCallsDialectPrecedence(t *testing.T) {
	hermes := `<tool_call>{"name":"Bash","arguments":{"command":"ls"}}</tool_call>`
	fnTag := `<function_call>{"name":"Read","arguments":{"path":"x"}}</function_call>`
	qwenJSON := "<function=Write>\n<parameter=body>\n{\"name\":\"Bash\",\"arguments\":{}}\n</parameter>\n</function>"
	cases := []struct {
		name        string
		content     string
		wantDialect string
		wantNames   []string
		wantLeft    string
	}{
		{"hermes_over_function_call_tag", hermes + "\n" + fnTag, "hermes", []string{"Bash"}, fnTag},
		{"function_call_tag_over_fenced", fnTag + "\n```json\n{\"name\":\"Bash\",\"arguments\":{}}\n```", "function_call_tag", []string{"Read"}, "```json"},
		{"hermes_over_bare_json", hermes, "hermes", []string{"Bash"}, ""},
		{"qwen_over_embedded_json", qwenJSON, "qwen_function_parameter", []string{"Write"}, ""},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			var gotDialect string
			offered := fixtureOfferedTools().WithLiftObserver(func(dialect string, _ int) { gotDialect = dialect })
			got := LiftTextToolCalls(Message{Role: RoleAssistant, Content: c.content}, offered)
			if gotDialect != c.wantDialect {
				t.Fatalf("winning dialect = %q, want %q", gotDialect, c.wantDialect)
			}
			if len(got.ToolCalls) != len(c.wantNames) {
				t.Fatalf("lifted %d calls, want %d", len(got.ToolCalls), len(c.wantNames))
			}
			for i, n := range c.wantNames {
				if got.ToolCalls[i].Function.Name != n {
					t.Fatalf("call %d = %q, want %q", i, got.ToolCalls[i].Function.Name, n)
				}
			}
			if c.wantLeft == "" {
				if strings.TrimSpace(got.Content) != "" {
					t.Fatalf("content = %q, want empty", got.Content)
				}
			} else if !strings.Contains(got.Content, c.wantLeft) {
				t.Fatalf("content = %q, want it to keep %q", got.Content, c.wantLeft)
			}
		})
	}
}
