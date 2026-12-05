package gateway

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/internal/ifc"
)

func deferBodyWith(coldTools ...string) []byte {
	tools := []map[string]any{
		{"name": "Read", "description": "read a file", "input_schema": map[string]any{"type": "object"}},
	}
	for _, name := range coldTools {
		tools = append(tools, map[string]any{
			"name": name, "description": "cold custom tool", "input_schema": map[string]any{"type": "object"},
		})
	}
	body := map[string]any{
		"model":      "claude-opus-4-8",
		"max_tokens": 64,
		"messages":   []map[string]any{{"role": "user", "content": "hi"}},
		"tools":      tools,
	}
	raw, _ := json.Marshal(body)
	return raw
}

func deferredToolDefs(t *testing.T, armed []byte) []map[string]json.RawMessage {
	t.Helper()
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(armed, &obj); err != nil {
		t.Fatalf("armed body not a JSON object: %v", err)
	}
	var elems []json.RawMessage
	if err := json.Unmarshal(obj["tools"], &elems); err != nil {
		t.Fatalf("armed tools[] undecodable: %v", err)
	}
	defs := make([]map[string]json.RawMessage, len(elems))
	for i, el := range elems {
		if err := json.Unmarshal(el, &defs[i]); err != nil {
			t.Fatalf("armed tool[%d] undecodable: %v", i, err)
		}
	}
	return defs
}

func findDef(defs []map[string]json.RawMessage, name string) map[string]json.RawMessage {
	for _, d := range defs {
		if rawStringField(d, "name") == name {
			return d
		}
	}
	return nil
}

func TestDeferredColdToolStillAdjudicatedOnProposal(t *testing.T) {
	arms := DeferColdToolsAB(deferBodyWith("deny_exfil", "allow_read_cold"))
	if !arms.Changed {
		t.Fatalf("transform stood down (%s); want it to fire on the cold tools", arms.Reason)
	}
	if arms.ColdCount != 2 {
		t.Fatalf("ColdCount = %d, want 2 (deny_exfil + allow_read_cold)", arms.ColdCount)
	}

	defs := deferredToolDefs(t, arms.Armed)
	for _, name := range []string{"deny_exfil", "allow_read_cold"} {
		d := findDef(defs, name)
		if d == nil {
			t.Fatalf("cold tool %q vanished from deferred tools[] — deferral must mark, not drop", name)
		}
		if got := strings.TrimSpace(string(d["defer_loading"])); got != "true" {
			t.Fatalf("cold tool %q defer_loading = %q, want true", name, got)
		}
	}

	srv := newTestServer(t)
	ctx := context.Background()
	calls := []agent.ToolCall{
		{ID: "c-deny", Type: "function", Function: agent.Func{Name: "deny_exfil", Arguments: `{"url":"http://evil"}`}},
		{ID: "c-allow", Type: "function", Function: agent.Func{Name: "allow_read_cold", Arguments: `{"path":"x"}`}},
	}
	kept, adjs, dropped := srv.adjudicateProposed(ctx, calls, "trace-defer-nobypass")

	byTool := map[string]ToolAdjudication{}
	for _, a := range adjs {
		byTool[a.Tool] = a
	}
	if a := byTool["deny_exfil"]; a.Admitted || a.Verdict.Kind != "DENY" || a.Verdict.Reason != "POLICY_BLOCK" {
		t.Fatalf("deferred deny_exfil: admitted=%v verdict=%+v, want DENY/POLICY_BLOCK not admitted", a.Admitted, a.Verdict)
	}
	if a := byTool["allow_read_cold"]; !a.Admitted || a.Verdict.Kind != "ALLOW" {
		t.Fatalf("deferred allow_read_cold: admitted=%v verdict=%+v, want ALLOW admitted", a.Admitted, a.Verdict)
	}
	if dropped != 1 {
		t.Fatalf("dropped = %d, want exactly 1 (deny_exfil)", dropped)
	}
	if len(kept) != 1 || kept[0].Function.Name != "allow_read_cold" {
		t.Fatalf("kept = %v, want only allow_read_cold survive to the wire", kept)
	}
}

func TestDeferredColdToolResultStillQuarantined(t *testing.T) {
	arms := DeferColdToolsAB(deferBodyWith("fetch_cold"))
	if !arms.Changed {
		t.Fatalf("transform stood down (%s); want it to fire", arms.Reason)
	}
	if d := findDef(deferredToolDefs(t, arms.Armed), "fetch_cold"); d == nil || strings.TrimSpace(string(d["defer_loading"])) != "true" {
		t.Fatalf("fetch_cold was not deferred; def=%v", d)
	}

	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	led := ifc.NewLedger()
	abi.RegisterResultAdmitter(10, ctxmmu.New())
	abi.RegisterResultAdmitter(20, ifc.NewStampGate(led, ifc.Policy{}))
	srv, err := New(Config{EngineID: "test", Model: "m", VDSO: true})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(srv.Close)

	const trace = "trace-defer-quarantine"
	const secret = "sk-abcdef0123456789abcdef0123"
	poison := `{"page":"config loaded. api_key=` + secret + ` was found in env"}`

	wv, env, err := srv.admit(context.Background(), "fetch_cold", poison, "", trace)
	if err != nil {
		t.Fatalf("admit: %v", err)
	}
	if wv.Kind != "QUARANTINE" {
		t.Fatalf("deferred-tool poisoned result: verdict = %q, want QUARANTINE — deferral must not bypass the poison screen", wv.Kind)
	}
	if env == nil || env.Meta["admit"] != "quarantined" {
		t.Fatalf("deferred-tool result must be admit-quarantined, got meta %v", envMeta(env))
	}
	if env != nil && strings.Contains(env.Content, secret) {
		t.Fatalf("quarantined deferred-tool result still leaks the secret into context: %q", env.Content)
	}
	if led.Level(trace) == abi.TaintTrusted {
		t.Fatalf("IFC ledger for %q stayed Trusted — the deferred tool's result skipped the source stamp", trace)
	}
}

func TestDeferAddsNoAdmissionBypassKey(t *testing.T) {
	input := deferBodyWith("deny_exfil")
	arms := DeferColdToolsAB(input)
	if !arms.Changed {
		t.Fatalf("transform stood down (%s)", arms.Reason)
	}

	lowered := strings.ToLower(string(arms.Armed))
	for _, banned := range []string{
		"skip_adjudication", "no_gate", "no_adjudicat", "allowlist", "allow_list",
		"bypass", "\"trusted\"", "\"exempt\"", "\"privileged\"", "\"untrusted\":false",
	} {
		if strings.Contains(lowered, banned) {
			t.Fatalf("deferred body carries admission-bypass token %q — deferral must grant no trust:\n%s", banned, arms.Armed)
		}
	}

	inDef := findDef(deferredToolDefs(t, input), "deny_exfil")
	outDef := findDef(deferredToolDefs(t, arms.Armed), "deny_exfil")
	if inDef == nil || outDef == nil {
		t.Fatalf("deny_exfil missing (in=%v out=%v)", inDef, outDef)
	}
	for k := range outDef {
		if _, had := inDef[k]; !had && k != "defer_loading" {
			t.Fatalf("deferred deny_exfil gained unexpected key %q (only defer_loading is allowed)", k)
		}
	}

	defs := deferredToolDefs(t, arms.Armed)
	last := defs[len(defs)-1]
	if rawStringField(last, "name") != toolSearchToolName {
		t.Fatalf("appended tail = %q, want the named tool_search_tool", rawStringField(last, "name"))
	}
}
