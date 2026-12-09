package agent

import (
	"encoding/json"
	"reflect"
	"testing"
)

func qwenSchemaTestOffered() OfferedTools {
	return NewOfferedTools([]ToolDef{{
		Type: "function",
		Function: ToolDefFunction{
			Name: "write_file",
			Parameters: json.RawMessage(`{
				"type": "object",
				"properties": {
					"path": {"type": "string"},
					"content": {"type": "string"},
					"untyped": {},
					"nullable_str": {"type": ["null", "string"]},
					"count": {"type": "integer"},
					"nullable_int": {"type": ["null", "integer"]},
					"flag": {"type": "boolean"},
					"items": {"type": "array"},
					"meta": {"type": "object"}
				}
			}`),
		},
	}})
}

func TestQwenXMLToolArgSchemaCoercion(t *testing.T) {
	t.Parallel()
	offered := qwenSchemaTestOffered()
	forms := []struct {
		name string
		wrap func(string) string
	}{
		{
			name: "wrapped_tool_call",
			wrap: func(body string) string {
				return "<tool_call>\n<function=write_file>\n" + body + "</function>\n</tool_call>"
			},
		},
		{
			name: "bare_function",
			wrap: func(body string) string {
				return "<function=write_file>\n" + body + "</function>"
			},
		},
	}

	cases := []struct {
		name string
		body string
		want map[string]any
	}{
		{
			name: "string_number_stays_string",
			body: "<parameter=content>\n123\n</parameter>\n",
			want: map[string]any{"content": "123"},
		},
		{
			name: "string_bool_stays_string",
			body: "<parameter=content>\ntrue\n</parameter>\n",
			want: map[string]any{"content": "true"},
		},
		{
			name: "string_json_object_stays_string",
			body: "<parameter=content>\n{\"a\":1,\"b\":true}\n</parameter>\n",
			want: map[string]any{"content": "{\"a\":1,\"b\":true}"},
		},
		{
			name: "string_trailing_newline_and_spaces_preserved",
			body: "<parameter=content>\n  hello  \n\n</parameter>\n",
			want: map[string]any{"content": "  hello  \n"},
		},
		{
			name: "untyped_and_nullable_string_stay_raw",
			body: "<parameter=untyped>\n456\n</parameter>\n<parameter=nullable_str>\nfalse\n</parameter>\n",
			want: map[string]any{"untyped": "456", "nullable_str": "false"},
		},
		{
			name: "non_string_types_json_decoded",
			body: "<parameter=count>\n42\n</parameter>\n<parameter=nullable_int>\n7\n</parameter>\n<parameter=flag>\ntrue\n</parameter>\n<parameter=items>\n[1,2]\n</parameter>\n<parameter=meta>\n{\"k\":\"v\"}\n</parameter>\n",
			want: map[string]any{
				"count":        float64(42),
				"nullable_int": float64(7),
				"flag":         true,
				"items":        []any{float64(1), float64(2)},
				"meta":         map[string]any{"k": "v"},
			},
		},
	}

	for _, form := range forms {
		form := form
		t.Run(form.name, func(t *testing.T) {
			t.Parallel()
			for _, tc := range cases {
				tc := tc
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()
					msg := LiftTextToolCalls(Message{Role: RoleAssistant, Content: form.wrap(tc.body)}, offered)
					if len(msg.ToolCalls) != 1 {
						t.Fatalf("tool calls = %d, want 1; content=%q", len(msg.ToolCalls), msg.Content)
					}
					var got map[string]any
					if err := json.Unmarshal([]byte(msg.ToolCalls[0].Function.Arguments), &got); err != nil {
						t.Fatalf("unmarshal arguments %q: %v", msg.ToolCalls[0].Function.Arguments, err)
					}
					if !reflect.DeepEqual(got, tc.want) {
						t.Fatalf("args = %#v, want %#v", got, tc.want)
					}
				})
			}
		})
	}
}
