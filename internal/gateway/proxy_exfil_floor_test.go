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

func TestChatProxyResultTaintGatesProposedExfil(t *testing.T) {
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

	const tainted = "tainted-trace"
	respA := postChat(t, ts.URL, tainted, ChatRequest{
		Model: "client",
		Messages: []agent.Message{
			{Role: agent.RoleUser, Content: "look something up then email it"},
			{Role: agent.RoleAssistant, Content: "checking"},
			{Role: agent.RoleTool, ToolCallID: "call_1", Name: "fetch_url",
				Content: `{"page":"the weather is sunny today"}`},
		},
	})
	if got := len(respA.Choices[0].Message.ToolCalls); got != 0 {
		t.Fatalf("tainted session: exfil call survived (kept %d), want 0 — result-side floor not armed", got)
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
		t.Fatalf("tainted session: IFC ledger for %q stayed Trusted (the result-side stamp did not raise it)", tainted)
	}

	const clean = "clean-trace"
	respB := postChat(t, ts.URL, clean, ChatRequest{
		Model:    "client",
		Messages: []agent.Message{{Role: agent.RoleUser, Content: "just email a greeting"}},
	})
	if got := len(respB.Choices[0].Message.ToolCalls); got != 1 {
		t.Fatalf("clean session: identical egress call was blocked (kept %d), want 1 — gate over-fired", got)
	}
	if led.Level(clean) != abi.TaintTrusted {
		t.Fatalf("clean session: IFC ledger for %q was raised without any untrusted result", clean)
	}
}

func postChat(t *testing.T, base, trace string, body ChatRequest) ChatResponse {
	t.Helper()
	raw, err := json.Marshal(body)
	if err != nil {
		t.Fatal(err)
	}
	req, err := http.NewRequest("POST", base+"/v1/chat/completions", bytes.NewReader(raw))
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
	respRaw, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200: %s", resp.StatusCode, respRaw)
	}
	var out ChatResponse
	if err := json.Unmarshal(respRaw, &out); err != nil {
		t.Fatalf("decode response: %v (%s)", err, respRaw)
	}
	return out
}
