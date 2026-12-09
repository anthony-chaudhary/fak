package agent

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"reflect"
	"strings"
	"testing"
)

func slimTestTools() []ToolDef {
	return []ToolDef{
		{Type: "function", Function: ToolDefFunction{
			Name:        "Read",
			Description: "Read a file from disk.",
			Parameters:  json.RawMessage(`{"type":"object","properties":{"file_path":{"type":"string"}},"required":["file_path"]}`),
		}},
		{Type: "function", Function: ToolDefFunction{
			Name:        "mcp__github__create_issue",
			Description: "Create an issue in a GitHub repository.\nLong multi-line body that must be dropped from the stub.",
			Parameters:  json.RawMessage(`{"type":"object","properties":{"title":{"type":"string"},"repo":{"type":"string"}},"required":["title","repo"]}`),
		}},
		{Type: "function", Function: ToolDefFunction{
			Name:        "mcp__slack__post",
			Description: strings.Repeat("x", 300),
			Parameters:  json.RawMessage(`{"type":"object","properties":{"text":{"type":"string"}}}`),
		}},
	}
}

func slimTestHot() map[string]bool { return map[string]bool{"Read": true} }

func marshalTool(t *testing.T, td ToolDef) []byte {
	t.Helper()
	b, err := json.Marshal(td)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestSlimToolSchemasHotToolsByteIdentical(t *testing.T) {
	in := slimTestTools()
	out := SlimToolSchemasForOpenAI(in, slimTestHot())
	if len(out) != len(in) {
		t.Fatalf("len=%d want %d", len(out), len(in))
	}
	if !bytes.Equal(marshalTool(t, in[0]), marshalTool(t, out[0])) {
		t.Fatalf("hot tool changed:\n in=%s\nout=%s", marshalTool(t, in[0]), marshalTool(t, out[0]))
	}
}

func TestSlimToolSchemasColdStubKeepsNameAndDropsSchema(t *testing.T) {
	out := SlimToolSchemasForOpenAI(slimTestTools(), slimTestHot())
	cold := out[1]
	if cold.Function.Name != "mcp__github__create_issue" {
		t.Fatalf("cold name=%q: a cold call by name must still round-trip", cold.Function.Name)
	}
	if cold.Type != "function" {
		t.Fatalf("type=%q want function", cold.Type)
	}
	// Golden: names and types only, with the required list kept; descriptions dropped.
	const wantParams = `{"type":"object","properties":{"repo":{"type":"string"},"title":{"type":"string"}},"required":["title","repo"]}`
	if string(cold.Function.Parameters) != wantParams {
		t.Fatalf("cold params=%s want %s", cold.Function.Parameters, wantParams)
	}
	if cold.Function.Description != "Create an issue in a GitHub repository." {
		t.Fatalf("cold description=%q: want first line only", cold.Function.Description)
	}
	long := out[2].Function.Description
	if n := len([]rune(long)); n != slimStubDescriptionMaxRunes {
		t.Fatalf("long description rune len=%d want %d", n, slimStubDescriptionMaxRunes)
	}
}

// TestSlimToolSchemasDeterministicAcrossTurns drives the real wire path 50 times with
// freshly built inputs. Each input carries a multi-property schema, so any map-order or
// pointer-identity leak would show up as a byte difference in the rendered tools block.
// The first rendering is also checked against a golden string, so a regression that
// changes the output consistently across calls still fails.
func TestSlimToolSchemasDeterministicAcrossTurns(t *testing.T) {
	build := func() adapterRequest {
		props := `{"a":{"type":"string"},"b":{"type":"integer"},"c":{"type":"boolean"},"d":{"type":"array"},"e":{"type":"string","enum":["x","y"]},"f":{"type":"number"}}`
		return adapterRequest{Model: "m", Tools: []ToolDef{
			{Type: "function", Function: ToolDefFunction{Name: "mcp__wide__op",
				Description: "Wide op.",
				Parameters:  json.RawMessage(`{"type":"object","properties":` + props + `,"required":["f","a","d"]}`)}},
			{Type: "function", Function: ToolDefFunction{Name: "Read",
				Description: "Read a file from disk.",
				Parameters:  json.RawMessage(`{"type":"object","properties":{"file_path":{"type":"string"}}}`)}},
		}}
	}
	t.Setenv(slimToolEnvFlag, "1")
	t.Setenv(slimToolAblateEnvFlag, "")
	first, err := openAIAdapter{provider: ProviderOpenAI}.MarshalRequest(build())
	if err != nil {
		t.Fatal(err)
	}
	const wantStub = `{"type":"function","function":{"name":"mcp__wide__op","description":"Wide op.","parameters":{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"integer"},"c":{"type":"boolean"},"d":{"type":"array"},"e":{"type":"string"},"f":{"type":"number"}},"required":["f","a","d"]}}}`
	if el := wireToolByName(t, first, "mcp__wide__op"); !strings.Contains(string(first), wantStub) {
		t.Fatalf("cold stub golden mismatch:\nwant %s\ngot  %s", wantStub, el)
	}
	for i := 0; i < 50; i++ {
		again, err := openAIAdapter{provider: ProviderOpenAI}.MarshalRequest(build())
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(first, again) {
			t.Fatalf("turn %d: tools block bytes differ; prefix cache would bust", i)
		}
	}
}

func TestSlimToolSchemasIdempotent(t *testing.T) {
	once := SlimToolSchemasForOpenAI(slimTestTools(), slimTestHot())
	twice := SlimToolSchemasForOpenAI(once, slimTestHot())
	if !reflect.DeepEqual(once, twice) {
		t.Fatalf("second application changed the output:\nonce=%+v\ntwice=%+v", once, twice)
	}
}

func TestSlimToolSchemasDoesNotMutateInput(t *testing.T) {
	in := slimTestTools()
	before := marshalTool(t, in[1])
	_ = SlimToolSchemasForOpenAI(in, slimTestHot())
	if !bytes.Equal(before, marshalTool(t, in[1])) {
		t.Fatal("input tool mutated")
	}
}

func TestSlimToolSchemasPassesNonFunctionToolsThrough(t *testing.T) {
	hosted := ToolDef{Type: "web_search", ResponsesWire: json.RawMessage(`{"type":"web_search"}`)}
	out := SlimToolSchemasForOpenAI([]ToolDef{hosted}, map[string]bool{})
	if !bytes.Equal(marshalTool(t, hosted), marshalTool(t, out[0])) {
		t.Fatal("hosted/ResponsesWire tool was altered")
	}
}

func TestSlimToolSchemasEnabledFlag(t *testing.T) {
	t.Setenv(slimToolEnvFlag, "")
	t.Setenv(slimToolAblateEnvFlag, "")
	if SlimToolSchemasEnabled() {
		t.Fatal("flag unset must be off")
	}
	t.Setenv(slimToolEnvFlag, "1")
	if !SlimToolSchemasEnabled() {
		t.Fatal("FAK_SLIM_TOOL_SCHEMAS=1 must arm the lever")
	}
	t.Setenv(slimToolAblateEnvFlag, "1")
	if SlimToolSchemasEnabled() {
		t.Fatal("FAK_ABLATE_SLIM_TOOLS=1 must disarm the lever")
	}
}

// wireBody decodes an OpenAI chat body into a generic map for comparison.
func wireBody(t *testing.T, body []byte) map[string]any {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		t.Fatal(err)
	}
	return m
}

// wireToolByName returns the raw JSON of the named element in an OpenAI body's tools[].
func wireToolByName(t *testing.T, body []byte, name string) string {
	t.Helper()
	var m struct {
		Tools []struct {
			Function struct {
				Name string `json:"name"`
			} `json:"function"`
		} `json:"tools"`
	}
	var raw struct {
		Tools []json.RawMessage `json:"tools"`
	}
	if err := json.Unmarshal(body, &m); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(body, &raw); err != nil {
		t.Fatal(err)
	}
	for i, tl := range m.Tools {
		if tl.Function.Name == name {
			return string(raw.Tools[i])
		}
	}
	return ""
}

func TestOpenAIWireSlimFlagOffIsIdentity(t *testing.T) {
	t.Setenv(slimToolEnvFlag, "")
	t.Setenv(slimToolAblateEnvFlag, "")
	req := adapterRequest{Model: "m", Tools: slimTestTools()}
	a, err := openAIAdapter{}.MarshalRequest(req)
	if err != nil {
		t.Fatal(err)
	}
	b, err := openAIAdapter{}.MarshalRequest(req)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(a, b) {
		t.Fatal("flag-off marshal is not deterministic")
	}
	if !strings.Contains(string(a), `"title"`) {
		t.Fatalf("flag off must keep the full cold schema: %s", a)
	}
}

func TestOpenAIWireSlimFlagOnStubsColdAndPreservesRestOfBody(t *testing.T) {
	req := adapterRequest{Model: "m", Tools: slimTestTools()}

	t.Setenv(slimToolEnvFlag, "")
	t.Setenv(slimToolAblateEnvFlag, "")
	off, err := openAIAdapter{}.MarshalRequest(req)
	if err != nil {
		t.Fatal(err)
	}

	t.Setenv(slimToolEnvFlag, "1")
	on, err := openAIAdapter{}.MarshalRequest(req)
	if err != nil {
		t.Fatal(err)
	}
	onAgain, err := openAIAdapter{}.MarshalRequest(req)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(on, onAgain) {
		t.Fatal("flag-on marshal differs across turns: prefix cache would bust")
	}
	if bytes.Equal(on, off) {
		t.Fatal("flag on changed nothing")
	}

	offMap, onMap := wireBody(t, off), wireBody(t, on)
	delete(offMap, "tools")
	delete(onMap, "tools")
	if !reflect.DeepEqual(offMap, onMap) {
		t.Fatal("non-tools body fields changed under the slim lever")
	}

	// The hot tool's wire element must be byte-identical between the off and on arms.
	if a, b := wireToolByName(t, off, "Read"), wireToolByName(t, on, "Read"); a == "" || a != b {
		t.Fatalf("hot tool wire element changed:\noff=%s\n on=%s", a, b)
	}
	if strings.Contains(string(on), "Long multi-line body") {
		t.Fatalf("cold description tail leaked under the lever: %s", on)
	}
	if !strings.Contains(string(on), `"title":{"type":"string"}`) {
		t.Fatalf("cold stub lost argument name/type skeleton: %s", on)
	}
	if !strings.Contains(string(on), `"name":"mcp__github__create_issue"`) {
		t.Fatalf("cold tool name missing from wire: %s", on)
	}
}

func TestSlimToolSchemasLocalEndpointDefaultsOn(t *testing.T) {
	t.Setenv(slimToolEnvFlag, "")
	t.Setenv(slimToolAblateEnvFlag, "")
	if !SlimToolSchemasEnabledFor(true) {
		t.Fatal("local endpoint must default slimming on when flag is unset")
	}
	if SlimToolSchemasEnabledFor(false) {
		t.Fatal("non-local endpoint must default slimming off when flag is unset")
	}
	req := adapterRequest{Model: "m", Tools: slimTestTools(), LocalEndpoint: true}
	localBody, err := openAIAdapter{provider: ProviderOpenAI}.MarshalRequest(req)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(localBody), "Long multi-line body") {
		t.Fatalf("local OpenAI wire must slim cold descriptions by default: %s", localBody)
	}
	xaiBody, err := openAIAdapter{provider: ProviderXAI}.MarshalRequest(req)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(xaiBody), "Long multi-line body") {
		t.Fatalf("xAI wire must never slim cold descriptions: %s", xaiBody)
	}
	t.Setenv(slimToolEnvFlag, "0")
	if SlimToolSchemasEnabledFor(true) {
		t.Fatal("FAK_SLIM_TOOL_SCHEMAS=0 must disable local slimming")
	}
	optOutBody, err := openAIAdapter{provider: ProviderOpenAI}.MarshalRequest(req)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(optOutBody), "Long multi-line body") {
		t.Fatalf("FAK_SLIM_TOOL_SCHEMAS=0 must keep full cold schema: %s", optOutBody)
	}
}

func TestDefaultHotToolNamesNarrowedToSevenCoreTools(t *testing.T) {
	want := []string{"Read", "Grep", "Write", "Edit", "Bash", "Glob", "apply_patch"}
	if len(DefaultHotToolNames) != len(want) {
		t.Fatalf("len(DefaultHotToolNames) = %d, want %d: %v", len(DefaultHotToolNames), len(want), DefaultHotToolNames)
	}
	for _, name := range want {
		if !DefaultHotToolNames[name] {
			t.Fatalf("DefaultHotToolNames missing %q", name)
		}
	}
	for _, cold := range []string{"Agent", "Workflow", "Skill", "Monitor", "SendMessage", "TodoWrite", "WebFetch"} {
		if DefaultHotToolNames[cold] {
			t.Fatalf("DefaultHotToolNames must not keep orchestration/extra tool %q hot", cold)
		}
	}
}

func TestSlimToolSchemasHTTPPlannerLoopbackVsRemote(t *testing.T) {
	var captured string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		captured = string(raw)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, agentHardenOK)
	}))
	defer srv.Close()
	target, err := url.Parse(srv.URL)
	if err != nil {
		t.Fatal(err)
	}
	captureForBase := func(t *testing.T, baseURL string) string {
		t.Helper()
		captured = ""
		p := NewHTTPPlanner(baseURL, "m", "")
		p.Client = &http.Client{Transport: agentHardenRedirect{target: target, next: srv.Client().Transport}}
		if _, err := p.Complete(agentHardenCtx(t), []Message{{Role: RoleUser, Content: "hi"}}, slimTestTools()); err != nil {
			t.Fatalf("Complete(%s): %v", baseURL, err)
		}
		return captured
	}
	t.Setenv(slimToolAblateEnvFlag, "")
	for _, base := range []string{"http://127.0.0.1:8080/v1", "http://localhost:8080/v1", "http://[::1]:8080/v1"} {
		t.Run("loopback_"+base, func(t *testing.T) {
			t.Setenv(slimToolEnvFlag, "")
			body := captureForBase(t, base)
			if strings.Contains(body, "Long multi-line body") {
				t.Fatalf("loopback %s must slim cold descriptions by default: %s", base, body)
			}
			if !strings.Contains(body, `"Read"`) {
				t.Fatalf("loopback %s dropped hot tool: %s", base, body)
			}
		})
	}
	t.Run("remote_default_untouched", func(t *testing.T) {
		t.Setenv(slimToolEnvFlag, "")
		body := captureForBase(t, "https://api.openai.com/v1")
		if !strings.Contains(body, "Long multi-line body") {
			t.Fatalf("remote OpenAI must keep full cold schemas by default: %s", body)
		}
	})
	t.Run("remote_env_armed_slims", func(t *testing.T) {
		t.Setenv(slimToolEnvFlag, "1")
		body := captureForBase(t, "https://api.openai.com/v1")
		if strings.Contains(body, "Long multi-line body") {
			t.Fatalf("remote OpenAI with %s=1 must slim cold schemas: %s", slimToolEnvFlag, body)
		}
	})
}
