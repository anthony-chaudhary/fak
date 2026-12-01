package gateway

import (
	"encoding/json"
	"slices"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestDeferColdToolsKeepsEveryAgentHotToolResident(t *testing.T) {
	names := make([]string, 0, len(agent.DefaultHotToolNames))
	for name := range agent.DefaultHotToolNames {
		names = append(names, name)
	}
	sort.Strings(names)
	var tools []string
	for _, name := range append(names, "mcp__x__cold") {
		tools = append(tools, `{"name":"`+name+`","input_schema":{"type":"object"}}`)
	}
	body := []byte(`{"model":"claude-x","messages":[{"role":"user","content":"hi"}],"tools":[` + strings.Join(tools, ",") + `]}`)
	res := deferColdToolsInBody(body, defaultHotToolSet, anthropicDecode)
	if !res.Changed || !slices.Equal(res.ColdNames, []string{"mcp__x__cold"}) {
		t.Fatalf("cold names = %v (reason %q), want only mcp__x__cold", res.ColdNames, res.Reason)
	}
}

func TestDeferColdToolsKeepsForcedToolChoiceResident(t *testing.T) {
	body := []byte(`{"model":"claude-x","tool_choice":{"type":"tool","name":"mcp__x__forced"},` +
		`"messages":[{"role":"user","content":"hi"}],"tools":[` +
		`{"name":"mcp__x__forced","input_schema":{"type":"object"}},` +
		`{"name":"mcp__x__cold","input_schema":{"type":"object"}}]}`)
	res := deferColdToolsInBody(body, defaultHotToolSet, anthropicDecode)
	if !res.Changed || !slices.Equal(res.ColdNames, []string{"mcp__x__cold"}) {
		t.Fatalf("cold names = %v (reason %q), want only mcp__x__cold", res.ColdNames, res.Reason)
	}
}

func TestDeferColdToolsSplicesTopLevelToolsNotAnIdenticalNestedArray(t *testing.T) {
	tools := `[{"name":"mcp__x__cold","input_schema":{"type":"object"}}]`
	body := []byte(`{"model":"claude-x","metadata":{"tools":` + tools + `},` +
		`"messages":[{"role":"user","content":"hi"}],"tools":` + tools + `}`)
	res := deferColdToolsInBody(body, defaultHotToolSet, anthropicDecode)
	if !res.Changed {
		t.Fatalf("expected a deferral, got %q", res.Reason)
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(res.Body, &obj); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(obj["tools"]), `"defer_loading":true`) {
		t.Errorf("top-level tools not deferred: %s", obj["tools"])
	}
	if strings.Contains(string(obj["metadata"]), "defer_loading") {
		t.Errorf("nested metadata copy was rewritten: %s", obj["metadata"])
	}
}

func TestDeferColdToolsTreatsDeferLoadingFalseAsEager(t *testing.T) {
	body := []byte(`{"model":"claude-x","messages":[{"role":"user","content":"hi"}],"tools":[` +
		`{"name":"mcp__x__cold","input_schema":{"type":"object"},"defer_loading":false}]}`)
	res := deferColdToolsInBody(body, defaultHotToolSet, anthropicDecode)
	if !res.Changed || !slices.Equal(res.ColdNames, []string{"mcp__x__cold"}) {
		t.Fatalf("defer_loading:false must not read as already deferred; got reason %q names %v", res.Reason, res.ColdNames)
	}
	if strings.Contains(string(res.Body), `"defer_loading":false`) {
		t.Errorf("deferred def still says defer_loading:false: %s", res.Body)
	}
}

func TestDeferredToolProposalCountedOncePerTraceAndLogged(t *testing.T) {
	var logs []string
	s := &Server{metrics: newGatewayMetrics(time.Now()), logf: func(f string, a ...any) {
		logs = append(logs, f)
	}}
	s.recordDeferredToolDefinitions("t1", []string{"mcp__x__cold"})
	s.recordDeferredToolDefinitions("t1", []string{"mcp__x__cold"})
	s.observeDeferredToolProposal("t1", "Read")
	s.observeDeferredToolProposal("t2", "mcp__x__cold")
	s.observeDeferredToolProposal("t1", "mcp__x__cold")
	s.observeDeferredToolProposal("t1", "mcp__x__cold")
	if got := s.metrics.toolDeferProposedSnapshot(); got != 1 {
		t.Fatalf("deferred proposals = %d, want 1", got)
	}
	if len(logs) != 2 {
		t.Fatalf("want one cold-set log and one proposal log, got %d: %v", len(logs), logs)
	}
}

func TestNativeWireDropsClientToolSearchDescriptor(t *testing.T) {
	req, err := agent.DecodeAnthropicMessagesRequest([]byte(`{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[` +
		`{"name":"mcp__x__cold","input_schema":{"type":"object"},"defer_loading":true},` +
		`{"type":"tool_search_tool_regex_20251119","name":"tool_search_tool_regex"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	tools, werr := nativeRequestTools(req.Tools)
	if werr != nil {
		t.Fatal(werr)
	}
	if len(tools) != 1 || tools[0].Function.Name != "mcp__x__cold" {
		t.Fatalf("native tools = %+v, want only mcp__x__cold", tools)
	}
}
