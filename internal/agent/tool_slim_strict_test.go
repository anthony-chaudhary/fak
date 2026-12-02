package agent

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

// TestSlimToolSchemasKeepsStrictMark: a cold strict:true tool must keep its strict mark on
// the stub, since the mark drives grammar-constrained decoding on the local engine.
func TestSlimToolSchemasKeepsStrictMark(t *testing.T) {
	strict := true
	in := []ToolDef{{Type: "function", Function: ToolDefFunction{
		Name:        "mcp__strict__op",
		Description: "Strict cold tool.",
		Parameters:  json.RawMessage(`{"type":"object","properties":{"x":{"type":"string"}}}`),
		Strict:      &strict,
	}}}
	out := SlimToolSchemasForOpenAI(in, map[string]bool{})
	if out[0].Function.Strict == nil || !*out[0].Function.Strict {
		t.Fatalf("cold stub lost strict:true: %s", marshalTool(t, out[0]))
	}
	if !bytes.Contains(marshalTool(t, out[0]), []byte(`"strict":true`)) {
		t.Fatalf("strict:true missing from wire stub: %s", marshalTool(t, out[0]))
	}
}

// TestOpenAIWireSlimColdParamsExactStub: the cold wire element carries exactly the stub
// parameter schema, not merely the absence of one substring.
func TestOpenAIWireSlimColdParamsExactStub(t *testing.T) {
	t.Setenv(slimToolEnvFlag, "1")
	t.Setenv(slimToolAblateEnvFlag, "")
	body, err := openAIAdapter{provider: ProviderOpenAI}.MarshalRequest(adapterRequest{Model: "m", Tools: slimTestTools()})
	if err != nil {
		t.Fatal(err)
	}
	el := wireToolByName(t, body, "mcp__github__create_issue")
	var got struct {
		Function struct {
			Parameters map[string]any `json:"parameters"`
		} `json:"function"`
	}
	if err := json.Unmarshal([]byte(el), &got); err != nil {
		t.Fatal(err)
	}
	// Skeleton: names and types of every property, and the required list. No descriptions.
	props, _ := got.Function.Parameters["properties"].(map[string]any)
	if got.Function.Parameters["type"] != "object" || len(props) != 2 ||
		props["title"] == nil || props["repo"] == nil ||
		strings.Contains(el, "Long multi-line") {
		t.Fatalf("cold wire params=%v want object skeleton with title/repo; element=%s", got.Function.Parameters, el)
	}
	if req, _ := got.Function.Parameters["required"].([]any); len(req) != 2 {
		t.Fatalf("cold wire required=%v want [title repo]; element=%s", got.Function.Parameters["required"], el)
	}
}

// TestOpenAIWireSlimSkipsXAI: the cloud xAI wire is never slimmed, even when armed.
func TestOpenAIWireSlimSkipsXAI(t *testing.T) {
	t.Setenv(slimToolAblateEnvFlag, "")
	req := adapterRequest{Model: "m", Tools: slimTestTools()}
	t.Setenv(slimToolEnvFlag, "")
	off, err := openAIAdapter{provider: ProviderXAI}.MarshalRequest(req)
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv(slimToolEnvFlag, "1")
	on, err := openAIAdapter{provider: ProviderXAI}.MarshalRequest(req)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(off, on) {
		t.Fatalf("xAI wire changed under FAK_SLIM_TOOL_SCHEMAS:\noff=%s\n on=%s", off, on)
	}
}
