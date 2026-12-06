package tb4bench

import (
	"strings"
	"testing"
)

func TestFormatChatMLPrompt(t *testing.T) {
	got := FormatChatMLPrompt([]Message{
		{Role: "user", Content: "inspect repo"},
		{
			Role:    "assistant",
			Content: "checking",
			ToolCalls: []ToolCallProposal{
				{ID: "call_1", Name: "read_file", Arguments: `{"path":"README.md"}`},
			},
		},
	})
	for _, want := range []string{
		"<|im_start|>user\ninspect repo<|im_end|>\n",
		"<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\":\"README.md\"}}\n</tool_call>",
		"<|im_start|>assistant\n",
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("FormatChatMLPrompt missing %q in:\n%s", want, got)
		}
	}
}
