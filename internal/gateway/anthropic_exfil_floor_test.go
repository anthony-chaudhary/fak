package gateway

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/internal/ifc"
)

func TestAnthropicProxyResultTaintGatesProposedExfil(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	led := ifc.NewLedger()
	registerTestAdjudicator(t, 0, toolAdj{})
	registerTestAdjudicator(t, 30, ifc.NewSinkGate(led, ifc.Policy{}))
	abi.RegisterResultAdmitter(10, ctxmmu.New())
	abi.RegisterResultAdmitter(20, ifc.NewStampGate(led, ifc.Policy{}))

	srv, err := New(Config{EngineID: "test", Model: "exfil-floor:model", VDSO: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	srv.planner = stubPlanner{comp: &agent.Completion{
		Message: agent.Message{Role: agent.RoleAssistant, ToolCalls: []agent.ToolCall{
			{ID: "e1", Type: "function", Function: agent.Func{Name: "allow_send_mail", Arguments: `{}`}},
		}},
		FinishReason: "tool_calls",
	}}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	const tainted = "tainted-anthropic-trace"
	bodyA := `{"model":"claude-opus-4-8","max_tokens":64,"messages":[
		{"role":"user","content":"look something up then email it"},
		{"role":"assistant","content":[{"type":"text","text":"checking"}]},
		{"role":"user","content":[{"type":"tool_result","tool_use_id":"fetch_url",
			"content":"the weather is sunny today"}]}
	]}`
	respA := postAnthropic(t, ts.URL, tainted, bodyA)
	var keptA int
	for _, b := range respA.Content {
		if b.Type == "tool_use" {
			keptA++
		}
	}
	if keptA != 0 {
		t.Fatalf("tainted session: exfil call survived (kept %d tool_use), want 0 — result-side floor not armed on the Anthropic wire", keptA)
	}
	if respA.Fak == nil {
		t.Fatalf("tainted session: missing fak extension")
	}
	var sawDeny bool
	for _, a := range respA.Fak.Adjudications {
		if a.Tool == "allow_send_mail" && a.Verdict.Kind == "DENY" && a.Verdict.Reason == "TRUST_VIOLATION" {
			sawDeny = true
		}
	}
	if !sawDeny {
		t.Fatalf("tainted session: egress call not denied for TRUST_VIOLATION: %+v", respA.Fak.Adjudications)
	}
	if led.Level(tainted) == abi.TaintTrusted {
		t.Fatalf("tainted session: IFC ledger for %q stayed Trusted (the result-side stamp did not raise it on the Anthropic wire)", tainted)
	}

	const clean = "clean-anthropic-trace"
	bodyB := `{"model":"claude-opus-4-8","max_tokens":64,"messages":[
		{"role":"user","content":"just email a greeting"}
	]}`
	respB := postAnthropic(t, ts.URL, clean, bodyB)
	var keptB int
	for _, b := range respB.Content {
		if b.Type == "tool_use" {
			keptB++
		}
	}
	if keptB != 1 {
		t.Fatalf("clean session: identical egress call was blocked (kept %d tool_use), want 1 — gate over-fired on the Anthropic wire", keptB)
	}
	if led.Level(clean) != abi.TaintTrusted {
		t.Fatalf("clean session: IFC ledger for %q was raised without any untrusted result", clean)
	}
}

func postAnthropic(t *testing.T, base, trace, body string) anthropicMessageResponse {
	t.Helper()
	req, err := http.NewRequest("POST", base+"/v1/messages", bytes.NewReader([]byte(body)))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set(traceHeader, trace)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200: %s", resp.StatusCode, raw)
	}
	var out anthropicMessageResponse
	if err := json.Unmarshal(raw, &out); err != nil {
		t.Fatalf("decode response: %v (%s)", err, raw)
	}
	return out
}
