package agent

import (
	"bytes"
	"testing"
)

// A Claude Code body with ENABLE_TOOL_SEARCH carries Anthropic's hosted tool-search
// descriptor and defer_loading marks. Off the Anthropic passthrough the descriptor
// would reach the upstream as a schema-less function no executor can serve.
const clientToolSearchBody = `{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[` +
	`{"name":"Read","description":"read","input_schema":{"type":"object"}},` +
	`{"name":"mcp__x__cold","description":"cold","input_schema":{"type":"object","properties":{"q":{"type":"string"}}},"defer_loading":true},` +
	`{"type":"tool_search_tool_regex_20251119","name":"tool_search_tool_regex"}]}`

func TestDecodeAnthropicDropsToolSearchDescriptorOnEveryWire(t *testing.T) {
	req, err := DecodeAnthropicMessagesRequest([]byte(clientToolSearchBody))
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, td := range req.Tools {
		names = append(names, td.Function.Name)
	}
	if len(names) != 2 || names[0] != "Read" || names[1] != "mcp__x__cold" {
		t.Fatalf("decoded tools = %v, want [Read mcp__x__cold]", names)
	}
	if !bytes.Equal(req.Raw, []byte(clientToolSearchBody)) {
		t.Fatal("decode must leave the passthrough bytes untouched")
	}
	ar := adapterRequest{Model: "m", Messages: req.Messages, Tools: req.Tools}
	for wire, marshal := range map[string]func(adapterRequest) ([]byte, error){
		"openai": openAIAdapter{}.MarshalRequest,
		"gemini": geminiAdapter{}.MarshalRequest,
	} {
		body, err := marshal(ar)
		if err != nil {
			t.Fatalf("%s marshal: %v", wire, err)
		}
		if bytes.Contains(body, []byte("tool_search_tool")) {
			t.Errorf("%s upstream got the hosted tool-search descriptor: %s", wire, body)
		}
		if !bytes.Contains(body, []byte("mcp__x__cold")) {
			t.Errorf("%s upstream lost the client-deferred tool; it must stay callable: %s", wire, body)
		}
	}
}
