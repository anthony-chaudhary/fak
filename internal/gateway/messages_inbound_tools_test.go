package gateway

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/promptmmu"
)

func inboundToolsBody(t *testing.T) []byte {
	t.Helper()
	type obj map[string]any
	schema := obj{"type": "object", "properties": obj{}}
	tools := []obj{
		{"name": "read_file", "description": strings.Repeat("read ", 20), "input_schema": schema,
			"cache_control": obj{"type": "ephemeral"}},
		{"name": "Bash", "description": strings.Repeat("shell ", 20), "input_schema": schema},
		{"name": "WebFetch", "description": strings.Repeat("fetch the web ", 20), "input_schema": schema},
		{"name": "DeleteEverything", "description": strings.Repeat("danger ", 20), "input_schema": schema},
	}
	raw, err := json.Marshal(obj{
		"model": "claude-sonnet-4-6", "max_tokens": 1024, "stream": true,
		"system": []obj{{"type": "text", "text": "policy"}},
		"tools":  tools,
		"messages": []obj{
			{"role": "user", "content": []obj{{"type": "text", "text": "hi"}}},
		},
	})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	return raw
}

func inboundToolsBodyWithProtectedTail(t *testing.T) []byte {
	t.Helper()
	type obj map[string]any
	schema := obj{"type": "object", "properties": obj{}}
	tools := []obj{
		{"name": "read_file", "description": strings.Repeat("read ", 20), "input_schema": schema},
		{"name": "Bash", "description": strings.Repeat("shell ", 20), "input_schema": schema},
		{"name": "WebFetch", "description": strings.Repeat("fetch the web ", 20), "input_schema": schema},
		{"name": "DeleteEverything", "description": strings.Repeat("danger ", 20), "input_schema": schema,
			"cache_control": obj{"type": "ephemeral"}},
	}
	raw, err := json.Marshal(obj{
		"model": "claude-sonnet-4-6", "max_tokens": 1024, "stream": true,
		"system": []obj{{"type": "text", "text": "policy"}},
		"tools":  tools,
		"messages": []obj{
			{"role": "user", "content": []obj{{"type": "text", "text": "hi"}}},
		},
	})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	return raw
}

func floorAllowing(allowed ...string) func(string) bool {
	set := map[string]bool{}
	for _, a := range allowed {
		set[a] = true
	}
	return func(name string) bool { return !set[name] }
}

func anthropicServerWithFloor(deny func(string) bool) *Server {
	return &Server{
		planner:         &agent.HTTPPlanner{Provider: agent.ProviderAnthropic},
		toolFloorDenies: deny,
		logf:            func(string, ...any) {},
	}
}

func TestInboundToolsNilPredicateIsIdentity(t *testing.T) {
	raw := inboundToolsBody(t)
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	orig := append([]byte(nil), req.Raw...)
	s := anthropicServerWithFloor(nil)
	if pruned := s.maybeCompactInboundTools(req); pruned != nil {
		t.Fatalf("nil predicate must prune nothing, got %v", pruned)
	}
	if !bytes.Equal(req.Raw, orig) {
		t.Fatalf("nil predicate must leave req.Raw unchanged")
	}
}

func TestInboundToolsNonPassthroughIsIdentity(t *testing.T) {
	raw := inboundToolsBody(t)
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	orig := append([]byte(nil), req.Raw...)
	s := &Server{
		planner:         agent.NewMockPlanner("m"),
		toolFloorDenies: floorAllowing("read_file", "Bash"),
		logf:            func(string, ...any) {},
	}
	if s.anthropicPassthrough() {
		t.Fatal("mock planner must NOT be an anthropic passthrough")
	}
	if pruned := s.maybeCompactInboundTools(req); pruned != nil {
		t.Fatalf("non-passthrough must prune nothing, got %v", pruned)
	}
	if !bytes.Equal(req.Raw, orig) {
		t.Fatalf("non-passthrough wire must leave req.Raw unchanged")
	}
}

func TestInboundToolsPrunesDeniedKeepsPrefix(t *testing.T) {
	raw := inboundToolsBody(t)
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	orig := append([]byte(nil), req.Raw...)

	var obj map[string]json.RawMessage
	if err := json.Unmarshal(orig, &obj); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	_, spans, ok := decodeArrayElementsFromTest(t, orig, obj["tools"])
	if !ok || len(spans) == 0 {
		t.Fatal("could not locate tools[] spans")
	}
	prefixEnd := spans[0].end // end of read_file (the breakpoint-bearing head)

	s := anthropicServerWithFloor(floorAllowing("read_file", "Bash"))
	pruned := s.maybeCompactInboundTools(req)

	wantPruned := map[string]bool{"WebFetch": true, "DeleteEverything": true}
	if len(pruned) != len(wantPruned) {
		t.Fatalf("expected %d pruned tools, got %v", len(wantPruned), pruned)
	}
	for _, p := range pruned {
		if !wantPruned[p] {
			t.Fatalf("pruned an unexpected tool %q (must keep floor-allowed + cached-prefix tools)", p)
		}
	}

	if bytes.Equal(req.Raw, orig) {
		t.Fatalf("expected a prune, got identity")
	}
	if len(req.Raw) >= len(orig) {
		t.Fatalf("pruned body must be shorter, got %d >= %d", len(req.Raw), len(orig))
	}
	if prefixEnd > len(req.Raw) || !bytes.Equal(orig[:prefixEnd], req.Raw[:prefixEnd]) {
		t.Fatalf("cache prefix bytes changed (prefixEnd=%d)", prefixEnd)
	}
	out, err := agent.DecodeAnthropicMessagesRequest(req.Raw)
	if err != nil {
		t.Fatalf("pruned body failed to re-decode: %v", err)
	}
	names := map[string]bool{}
	for _, td := range out.Tools {
		names[td.Function.Name] = true
	}
	if !names["read_file"] || !names["Bash"] {
		t.Fatalf("floor-allowed/cached tools must survive; got %v", names)
	}
	if names["WebFetch"] || names["DeleteEverything"] {
		t.Fatalf("floor-denied tools must be gone; got %v", names)
	}
}

func TestInboundToolsExplainsRemoveStrategyAndTradeoff(t *testing.T) {
	raw := inboundToolsBody(t)
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	s := anthropicServerWithFloor(floorAllowing("read_file", "Bash"))

	decision := s.compactInboundToolsWithDecision(req)
	if decision.Strategy != promptmmu.ToolSchemaRemove {
		t.Fatalf("strategy = %q, want %q: %+v", decision.Strategy, promptmmu.ToolSchemaRemove, decision)
	}
	wantPruned := map[string]bool{"WebFetch": true, "DeleteEverything": true}
	if len(decision.Removed) != len(wantPruned) {
		t.Fatalf("Removed = %v, want two denied tools", decision.Removed)
	}
	for _, name := range decision.Removed {
		if !wantPruned[name] {
			t.Fatalf("removed unexpected tool %q: %+v", name, decision)
		}
	}
	if !strings.Contains(decision.CacheTradeoff, "byte-identical") || !strings.Contains(decision.TokenTradeoff, "removed 2") {
		t.Fatalf("decision tradeoff is not explanatory enough: %+v", decision)
	}
}

func TestInboundToolsExplainsMaskWhenRemovalWouldBustPrefix(t *testing.T) {
	raw := inboundToolsBodyWithProtectedTail(t)
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	orig := append([]byte(nil), req.Raw...)
	s := anthropicServerWithFloor(floorAllowing("read_file", "Bash"))

	decision := s.compactInboundToolsWithDecision(req)
	if decision.Strategy != promptmmu.ToolSchemaMask {
		t.Fatalf("strategy = %q, want %q: %+v", decision.Strategy, promptmmu.ToolSchemaMask, decision)
	}
	if decision.SkipReason != promptmmu.SkipNothingAfter {
		t.Fatalf("SkipReason = %q, want %q: %+v", decision.SkipReason, promptmmu.SkipNothingAfter, decision)
	}
	if len(decision.Removed) != 0 {
		t.Fatalf("mask strategy must not remove definitions, got %v", decision.Removed)
	}
	if !bytes.Equal(req.Raw, orig) {
		t.Fatalf("mask strategy must preserve the request body byte-identical")
	}
	if !strings.Contains(decision.CacheTradeoff, "preserve") || !strings.Contains(decision.TokenTradeoff, "call-time floor") {
		t.Fatalf("decision tradeoff is not explanatory enough: %+v", decision)
	}
}

func TestInboundToolsKeepsToolChoicePinnedDef(t *testing.T) {
	type obj map[string]any
	schema := obj{"type": "object", "properties": obj{}}
	raw, err := json.Marshal(obj{
		"model": "claude-sonnet-4-6", "max_tokens": 1024,
		"tools": []obj{
			{"name": "read_file", "description": strings.Repeat("read ", 20), "input_schema": schema,
				"cache_control": obj{"type": "ephemeral"}},
			{"name": "StructuredOutput", "description": strings.Repeat("return structured output ", 8), "input_schema": schema},
			{"name": "DeleteEverything", "description": strings.Repeat("danger ", 20), "input_schema": schema},
		},
		"tool_choice": obj{"type": "tool", "name": "StructuredOutput"},
		"messages":    []obj{{"role": "user", "content": []obj{{"type": "text", "text": "judge"}}}},
	})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	s := anthropicServerWithFloor(floorAllowing("read_file"))
	pruned := s.maybeCompactInboundTools(req)
	if len(pruned) != 1 || pruned[0] != "DeleteEverything" {
		t.Fatalf("expected exactly the unpinned denied tool pruned, got %v", pruned)
	}
	out, err := agent.DecodeAnthropicMessagesRequest(req.Raw)
	if err != nil {
		t.Fatalf("pruned body failed to re-decode: %v", err)
	}
	names := map[string]bool{}
	for _, td := range out.Tools {
		names[td.Function.Name] = true
	}
	if !names["StructuredOutput"] {
		t.Fatalf("tool_choice-pinned def must survive the prune; got %v", names)
	}
	if names["DeleteEverything"] {
		t.Fatalf("unpinned floor-denied tool must still be pruned; got %v", names)
	}
}

func TestToolChoicePinnedNameOnlySpecificToolChoice(t *testing.T) {
	tests := []struct {
		name string
		raw  string
		want string
	}{
		{name: "specific", raw: `{"tool_choice":{"type":"tool","name":"StructuredOutput"}}`, want: "StructuredOutput"},
		{name: "auto", raw: `{"tool_choice":{"type":"auto","name":"StructuredOutput"}}`},
		{name: "string", raw: `{"tool_choice":"auto"}`},
		{name: "malformed", raw: `{`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := toolChoicePinnedName([]byte(tt.raw)); got != tt.want {
				t.Fatalf("toolChoicePinnedName() = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestInboundToolsAllAllowedIsIdentity(t *testing.T) {
	raw := inboundToolsBody(t)
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	orig := append([]byte(nil), req.Raw...)
	s := anthropicServerWithFloor(floorAllowing("read_file", "Bash", "WebFetch", "DeleteEverything"))
	if pruned := s.maybeCompactInboundTools(req); pruned != nil {
		t.Fatalf("all-allowed floor must prune nothing, got %v", pruned)
	}
	if !bytes.Equal(req.Raw, orig) {
		t.Fatalf("all-allowed floor must leave req.Raw unchanged")
	}
}
