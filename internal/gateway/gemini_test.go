package gateway

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/internal/ifc"
)

// TestGeminiGenerateContentAdjudicates is the end-to-end proof of the
// Gemini-native front door: a Gemini-CLI/google-genai-shaped client POSTs
// generateContent, fak decodes it, forwards to a Gemini upstream, runs every
// proposed functionCall through the kernel, and renders the survivors back on the
// Gemini wire. deny_b is dropped, transform_c is repaired, allow_a survives, and
// the fak extension carries all three adjudications — exact parity with the
// OpenAI/Anthropic proxy paths.
func TestGeminiGenerateContentAdjudicates(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	inbound := []byte(`{"contents":[{"role":"user","parts":[{"text":"call tools"}]}],` +
		`"tools":[{"functionDeclarations":[{"name":"allow_a","parameters":{"type":"object"}},` +
		`{"name":"deny_b","parameters":{"type":"object"}},{"name":"transform_c","parameters":{"type":"object"}}]}]}`)

	upstreamHits := 0
	var gotKey, gotPath string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamHits++
		gotPath = r.URL.Path
		gotKey = r.Header.Get("x-goog-api-key")
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"role":"model","parts":[` +
			`{"text":"checking"},` +
			`{"functionCall":{"name":"allow_a","args":{"x":1},"id":"g1"}},` +
			`{"functionCall":{"name":"deny_b","args":{},"id":"g2"}},` +
			`{"functionCall":{"name":"transform_c","args":{"secret":"y"},"id":"g3"}}]},` +
			`"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":7,"candidatesTokenCount":3,"totalTokenCount":10}}`))
	}))
	defer upstream.Close()

	srv, err := New(Config{EngineID: "test", Model: "gemini-test", BaseURL: upstream.URL, Provider: "gemini", APIKey: "sekret", VDSO: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	req, _ := http.NewRequest("POST", ts.URL+"/v1beta/models/gemini-test:generateContent", bytes.NewReader(inbound))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-goog-api-key", "sekret")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("status = %d", resp.StatusCode)
	}
	if upstreamHits != 1 {
		t.Fatalf("upstream hits = %d, want 1", upstreamHits)
	}
	if gotPath != "/models/gemini-test:generateContent" {
		t.Errorf("upstream path = %q (model pass-through)", gotPath)
	}
	if gotKey != "sekret" {
		t.Errorf("upstream x-goog-api-key = %q, want sekret", gotKey)
	}

	var body geminiGenerateContentResponse
	raw, _ := io.ReadAll(resp.Body)
	if err := json.Unmarshal(raw, &body); err != nil {
		t.Fatalf("decode: %v (%s)", err, raw)
	}
	if len(body.Candidates) != 1 {
		t.Fatalf("candidates = %d", len(body.Candidates))
	}
	// The rendered candidate carries the model role and the adjudicated parts:
	// text + allow_a (survived) + transform_c (repaired). deny_b must be absent.
	// When the kernel dropped or repaired a call, an in-band [fak] text note is
	// PREPENDED (parity with the Anthropic wire) so a client that reads only parts
	// still sees the decision — so assert by content, not position.
	parts := body.Candidates[0].Content.Parts
	var texts, names []string
	var repairedArgs string
	for _, p := range parts {
		if p.Text != "" {
			texts = append(texts, p.Text)
		}
		if p.FunctionCall != nil {
			names = append(names, p.FunctionCall.Name)
			if p.FunctionCall.Name == "deny_b" {
				t.Error("denied functionCall must NOT reach the Gemini client")
			}
			if p.FunctionCall.Name == "transform_c" {
				repairedArgs = string(p.FunctionCall.Args)
			}
		}
	}
	allText := strings.Join(texts, "\n")
	if !strings.Contains(allText, "checking") {
		t.Errorf("model text part missing: %v", texts)
	}
	if !strings.Contains(allText, "refused") {
		t.Errorf("in-band adjudication note missing (should be prepended): %v", texts)
	}
	if len(names) != 2 || names[0] != "allow_a" || names[1] != "transform_c" {
		t.Fatalf("surviving functionCalls = %v, want [allow_a transform_c]", names)
	}
	// transform_c's args were repaired by the kernel to {"redacted":true}.
	if !strings.Contains(repairedArgs, "redacted") {
		t.Errorf("transform_c args not repaired: %s", repairedArgs)
	}
	if body.Fak == nil || len(body.Fak.Adjudications) != 3 {
		t.Fatalf("fak adjudications = %+v, want 3", body.Fak)
	}
	if body.UsageMetadata.PromptTokenCount != 7 || body.UsageMetadata.CandidatesTokenCount != 3 {
		t.Errorf("usageMetadata not forwarded: %+v", body.UsageMetadata)
	}
	if body.Candidates[0].FinishReason != "STOP" {
		t.Errorf("finishReason = %q, want STOP (Gemini signals tool use via parts)", body.Candidates[0].FinishReason)
	}
}

func TestGeminiGenerateContentSurfacesAdmittedLivelockInBand(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	inbound := []byte(`{"contents":[{"role":"user","parts":[{"text":"call tools"}]}],` +
		`"tools":[{"functionDeclarations":[{"name":"allow_loop","parameters":{"type":"object"}}]}]}`)

	upstreamHits := 0
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamHits++
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"role":"model","parts":[` +
			`{"functionCall":{"name":"allow_loop","args":{"x":1},"id":"g1"}}]},` +
			`"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":7,"candidatesTokenCount":3,"totalTokenCount":10}}`))
	}))
	defer upstream.Close()

	srv, err := New(Config{EngineID: "test", Model: "gemini-test", BaseURL: upstream.URL, Provider: "gemini", VDSO: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	var body geminiGenerateContentResponse
	for i := 0; i < 3; i++ {
		req, _ := http.NewRequest("POST", ts.URL+"/v1beta/models/gemini-test:generateContent", bytes.NewReader(inbound))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Trace-Id", "gemini-admitted-loop")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("turn %d post: %v", i+1, err)
		}
		raw, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != 200 {
			t.Fatalf("turn %d status = %d: %s", i+1, resp.StatusCode, raw)
		}
		body = geminiGenerateContentResponse{}
		if err := json.Unmarshal(raw, &body); err != nil {
			t.Fatalf("turn %d decode: %v (%s)", i+1, err, raw)
		}
	}
	if upstreamHits != 3 {
		t.Fatalf("upstream hits = %d, want 3", upstreamHits)
	}
	parts := body.Candidates[0].Content.Parts
	var texts, names []string
	for _, p := range parts {
		if p.Text != "" {
			texts = append(texts, p.Text)
		}
		if p.FunctionCall != nil {
			names = append(names, p.FunctionCall.Name)
		}
	}
	allText := strings.Join(texts, "\n")
	if !strings.Contains(allText, "observed repeated admitted tool call") || !strings.Contains(allText, "LIVELOCK_DETECTED repeat=3") {
		t.Fatalf("Gemini response did not surface admitted livelock in-band: texts=%v parts=%+v", texts, parts)
	}
	if len(names) != 1 || names[0] != "allow_loop" {
		t.Fatalf("admitted repeated functionCall should still survive, got %v", names)
	}
}

// TestGeminiStreamGenerateContentSynthesizesSSE proves the streaming route emits a
// well-formed Gemini SSE data frame carrying the finished, already-adjudicated
// candidate — so a Gemini CLI client (which defaults to streamGenerateContent)
// parses the turn identically to a buffered response, with denied calls still
// stripped before the client sees them.
func TestGeminiStreamGenerateContentSynthesizesSSE(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	inbound := []byte(`{"contents":[{"role":"user","parts":[{"text":"call tools"}]}],` +
		`"tools":[{"functionDeclarations":[{"name":"allow_a","parameters":{"type":"object"}},{"name":"deny_b","parameters":{"type":"object"}}]}]}`)

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"role":"model","parts":[` +
			`{"text":"checking"},` +
			`{"functionCall":{"name":"allow_a","args":{"x":1},"id":"g1"}},` +
			`{"functionCall":{"name":"deny_b","args":{},"id":"g2"}}]},` +
			`"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":4,"candidatesTokenCount":2,"totalTokenCount":6}}`))
	}))
	defer upstream.Close()

	srv, err := New(Config{EngineID: "test", Model: "gemini-test", BaseURL: upstream.URL, Provider: "gemini", VDSO: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	req, _ := http.NewRequest("POST", ts.URL+"/v1beta/models/gemini-test:streamGenerateContent", bytes.NewReader(inbound))
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("status = %d", resp.StatusCode)
	}
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		t.Fatalf("content-type = %q, want text/event-stream", ct)
	}
	// Parse the SSE body: one or more `data: {json}` frames.
	var frame geminiGenerateContentResponse
	sawData := false
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	for sc.Scan() {
		line := sc.Text()
		if d, ok := strings.CutPrefix(line, "data: "); ok && d != "" {
			sawData = true
			if err := json.Unmarshal([]byte(d), &frame); err != nil {
				t.Fatalf("decode data frame: %v (%s)", err, d)
			}
		}
	}
	if !sawData {
		t.Fatal("no data frame in stream")
	}
	var names []string
	for _, p := range frame.Candidates[0].Content.Parts {
		if p.FunctionCall != nil {
			names = append(names, p.FunctionCall.Name)
		}
	}
	if len(names) != 1 || names[0] != "allow_a" {
		t.Fatalf("stream functionCalls = %v, want [allow_a] (deny_b stripped)", names)
	}
	if frame.UsageMetadata.TotalTokenCount != 6 {
		t.Errorf("stream usageMetadata total = %d, want 6", frame.UsageMetadata.TotalTokenCount)
	}
}

// TestGeminiAuthViaGoogApiKey proves an authenticated (non-loopback) gateway admits
// a Gemini-native client that authenticates with the x-goog-api-key header — the
// arm added so Gemini CLI / google-genai (which never send Authorization: Bearer)
// do not 401 against a RequireKey gateway.
func TestGeminiAuthViaGoogApiKey(t *testing.T) {
	srv := newTestServer(t)
	srv.requireKey = "goog-secret"
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	inbound := []byte(`{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`)
	cases := []struct {
		name   string
		hdr    string
		hdrVal string
		wantOK bool
	}{
		{"x-goog-api-key", "X-Goog-Api-Key", "goog-secret", true},
		{"x-api-key still works", "X-Api-Key", "goog-secret", true},
		{"wrong key rejected", "X-Goog-Api-Key", "nope", false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			req, _ := http.NewRequest("POST", ts.URL+"/v1beta/models/m:generateContent", bytes.NewReader(inbound))
			req.Header.Set("Content-Type", "application/json")
			if c.hdrVal != "" {
				req.Header.Set(c.hdr, c.hdrVal)
			}
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				t.Fatal(err)
			}
			defer resp.Body.Close()
			if c.wantOK && resp.StatusCode != 200 {
				t.Errorf("status = %d, want 200", resp.StatusCode)
			}
			if !c.wantOK && resp.StatusCode != 401 {
				t.Errorf("status = %d, want 401", resp.StatusCode)
			}
		})
	}
}

// TestGeminiRouteRejectsUnknownMethod proves the /v1beta/ subtree hands only the
// documented :generateContent / :streamGenerateContent methods to the handler and
// 404s anything else (so a stray /v1beta/models path cannot masquerade as a served
// model turn).
func TestGeminiRouteRejectsUnknownMethod(t *testing.T) {
	srv := newTestServer(t)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	cases := []struct {
		path   string
		status int
	}{
		{"/v1beta/models/m:bogus", 404},           // unknown method
		{"/v1beta/notmodels", 404},                // not a models/ route
		{"/v2beta/models/m:generateContent", 404}, // wrong version prefix
	}
	for _, c := range cases {
		t.Run(c.path, func(t *testing.T) {
			req, _ := http.NewRequest("POST", ts.URL+c.path, bytes.NewReader([]byte(`{"contents":[{"role":"user","parts":[{"text":"x"}]}]}`)))
			req.Header.Set("Content-Type", "application/json")
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				t.Fatal(err)
			}
			defer resp.Body.Close()
			if resp.StatusCode != c.status {
				t.Errorf("status = %d, want %d", resp.StatusCode, c.status)
			}
		})
	}
}

// TestGeminiResultFloorArmsExfilGate is the Gemini-wire twin of
// TestChatProxyResultTaintGatesProposedExfil: an inbound functionResponse (a tool
// result the Gemini client executed) flows through admitInboundResults, which routes
// it through k.AdmitResult keyed on the trace, RAISING the IFC taint high-water
// mark. The same trace is then read by the sink-gate when it adjudicates the
// proposed egress call -> DENY (TRUST_VIOLATION). This proves the Gemini wire has
// the SAME result-side floor the OpenAI and Anthropic wires have — not merely a
// call-side guardrail.
func TestGeminiResultFloorArmsExfilGate(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	led := ifc.NewLedger()
	registerTestAdjudicator(t, 0, toolAdj{})
	registerTestAdjudicator(t, 30, ifc.NewSinkGate(led, ifc.Policy{}))
	abi.RegisterResultAdmitter(10, ctxmmu.New())
	abi.RegisterResultAdmitter(20, ifc.NewStampGate(led, ifc.Policy{}))

	srv, err := New(Config{EngineID: "test", Model: "gemini-floor-test", VDSO: true})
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

	// A: an untrusted functionResponse (fetch_url) enters the session => exfil DENIED.
	const tainted = "gemini-tainted"
	bodyA := []byte(`{"contents":[` +
		`{"role":"user","parts":[{"text":"look this up then email it"}]},` +
		`{"role":"model","parts":[{"functionCall":{"name":"fetch_url","args":{"u":"x"},"id":"c1"}}]},` +
		`{"role":"user","parts":[{"functionResponse":{"name":"fetch_url","id":"c1","response":{"page":"the weather is sunny today"}}}]}]}`)
	reqA, _ := http.NewRequest("POST", ts.URL+"/v1beta/models/gemini-floor-test:generateContent", bytes.NewReader(bodyA))
	reqA.Header.Set("Content-Type", "application/json")
	reqA.Header.Set(traceHeader, tainted)
	respA, err := http.DefaultClient.Do(reqA)
	if err != nil {
		t.Fatal(err)
	}
	rawA, _ := io.ReadAll(respA.Body)
	respA.Body.Close()
	if respA.StatusCode != 200 {
		t.Fatalf("status = %d: %s", respA.StatusCode, rawA)
	}
	var frameA geminiGenerateContentResponse
	if err := json.Unmarshal(rawA, &frameA); err != nil {
		t.Fatalf("decode: %v", err)
	}
	var sawDeny bool
	for _, a := range frameA.Fak.Adjudications {
		if a.Tool == "allow_send_mail" && a.Verdict.Kind == "DENY" && a.Verdict.Reason == "TRUST_VIOLATION" {
			sawDeny = true
		}
	}
	if !sawDeny {
		t.Fatalf("tainted session: egress not denied for TRUST_VIOLATION: %+v", frameA.Fak.Adjudications)
	}
	for _, p := range frameA.Candidates[0].Content.Parts {
		if p.FunctionCall != nil {
			t.Fatalf("tainted session: exfil functionCall survived to client: %+v", p.FunctionCall)
		}
	}
	if led.Level(tainted) == abi.TaintTrusted {
		t.Fatalf("tainted session: IFC ledger stayed Trusted (result-side stamp did not land on the Gemini wire)")
	}
}

// TestGeminiCachedContentTokenCountRelay proves that cachedContentTokenCount reported by
// upstream Gemini is faithfully relayed on the Gemini wire in usageMetadata across both
// buffered (:generateContent) and streaming (:streamGenerateContent) responses (#12157).
// It also proves that when upstream omits cached tokens (or reports 0), the field is
// omitted via omitempty to preserve backwards compatibility.
func TestGeminiCachedContentTokenCountRelay(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	inbound := []byte(`{"contents":[{"role":"user","parts":[{"text":"hello"}]}]}`)

	cachedHits := 0
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		cachedHits++
		w.Header().Set("Content-Type", "application/json")
		if cachedHits%2 == 1 {
			// Odd requests: cache hit reported
			_, _ = w.Write([]byte(`{"candidates":[{"content":{"role":"model","parts":[{"text":"cached response"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":100,"candidatesTokenCount":25,"totalTokenCount":125,"cachedContentTokenCount":80}}`))
		} else {
			// Even requests: zero/uncached response
			_, _ = w.Write([]byte(`{"candidates":[{"content":{"role":"model","parts":[{"text":"uncached response"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":7,"candidatesTokenCount":3,"totalTokenCount":10}}`))
		}
	}))
	defer upstream.Close()

	srv, err := New(Config{EngineID: "test", Model: "gemini-test", BaseURL: upstream.URL, Provider: "gemini", VDSO: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	// 1. Buffered generateContent with cache hit
	{
		req, _ := http.NewRequest("POST", ts.URL+"/v1beta/models/gemini-test:generateContent", bytes.NewReader(inbound))
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("buffered post: %v", err)
		}
		raw, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != 200 {
			t.Fatalf("buffered status = %d: %s", resp.StatusCode, raw)
		}
		if !strings.Contains(string(raw), `"cachedContentTokenCount":80`) {
			t.Errorf("buffered wire JSON missing cachedContentTokenCount: %s", raw)
		}
		var body geminiGenerateContentResponse
		if err := json.Unmarshal(raw, &body); err != nil {
			t.Fatalf("buffered decode: %v", err)
		}
		if body.UsageMetadata.CachedContentTokenCount != 80 {
			t.Errorf("buffered CachedContentTokenCount = %d, want 80", body.UsageMetadata.CachedContentTokenCount)
		}
		if body.UsageMetadata.PromptTokenCount != 100 || body.UsageMetadata.CandidatesTokenCount != 25 || body.UsageMetadata.TotalTokenCount != 125 {
			t.Errorf("buffered usageMetadata counts incorrect: %+v", body.UsageMetadata)
		}
	}

	// 2. Buffered generateContent without cache hit (proves omitempty behavior)
	{
		req, _ := http.NewRequest("POST", ts.URL+"/v1beta/models/gemini-test:generateContent", bytes.NewReader(inbound))
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("uncached post: %v", err)
		}
		raw, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != 200 {
			t.Fatalf("uncached status = %d: %s", resp.StatusCode, raw)
		}
		if strings.Contains(string(raw), "cachedContentTokenCount") {
			t.Errorf("uncached wire JSON must omit cachedContentTokenCount: %s", raw)
		}
		var body geminiGenerateContentResponse
		if err := json.Unmarshal(raw, &body); err != nil {
			t.Fatalf("uncached decode: %v", err)
		}
		if body.UsageMetadata.CachedContentTokenCount != 0 {
			t.Errorf("uncached CachedContentTokenCount = %d, want 0", body.UsageMetadata.CachedContentTokenCount)
		}
	}

	// 3. Streaming streamGenerateContent with cache hit (SSE data frame)
	{
		req, _ := http.NewRequest("POST", ts.URL+"/v1beta/models/gemini-test:streamGenerateContent", bytes.NewReader(inbound))
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("streaming post: %v", err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != 200 {
			t.Fatalf("streaming status = %d", resp.StatusCode)
		}
		if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
			t.Fatalf("content-type = %q, want text/event-stream", ct)
		}
		var frame geminiGenerateContentResponse
		sawData := false
		sc := bufio.NewScanner(resp.Body)
		for sc.Scan() {
			line := sc.Text()
			if d, ok := strings.CutPrefix(line, "data: "); ok && d != "" {
				sawData = true
				if !strings.Contains(d, `"cachedContentTokenCount":80`) {
					t.Errorf("stream SSE data frame missing cachedContentTokenCount: %s", d)
				}
				if err := json.Unmarshal([]byte(d), &frame); err != nil {
					t.Fatalf("stream decode: %v (%s)", err, d)
				}
			}
		}
		if !sawData {
			t.Fatal("no data frame in stream")
		}
		if frame.UsageMetadata.CachedContentTokenCount != 80 {
			t.Errorf("stream CachedContentTokenCount = %d, want 80", frame.UsageMetadata.CachedContentTokenCount)
		}
		if frame.UsageMetadata.PromptTokenCount != 100 || frame.UsageMetadata.CandidatesTokenCount != 25 || frame.UsageMetadata.TotalTokenCount != 125 {
			t.Errorf("stream usageMetadata counts incorrect: %+v", frame.UsageMetadata)
		}
	}
}

// geminiTerminalPlanner exposes both interfaces so the witness also pins that
// Gemini's current SSE path completes the buffered planner before writing.
type geminiTerminalPlanner struct {
	completed, streamed int
	returned            bool
}

func (*geminiTerminalPlanner) Model() string            { return "test-model" }
func (*geminiTerminalPlanner) StreamingSupported() bool { return true }
func (p *geminiTerminalPlanner) Complete(context.Context, []agent.Message, []agent.ToolDef, ...agent.SampleOpt) (*agent.Completion, error) {
	p.completed++
	p.returned = true
	return &agent.Completion{Message: agent.Message{Role: agent.RoleAssistant, Content: "checking", ToolCalls: []agent.ToolCall{
		{ID: "a", Type: "function", Function: agent.Func{Name: "allow_a", Arguments: `{"x":1}`}},
		{ID: "b", Type: "function", Function: agent.Func{Name: "deny_b", Arguments: `{}`}},
	}}, FinishReason: "tool_calls", Usage: agent.Usage{PromptTokens: 4, CompletionTokens: 2, TotalTokens: 6}}, nil
}
func (p *geminiTerminalPlanner) CompleteStream(context.Context, agent.StreamSink, []agent.Message, []agent.ToolDef, ...agent.SampleOpt) (*agent.Completion, error) {
	p.streamed++
	return nil, errors.New("unexpected live Gemini dispatch")
}

type geminiTerminalWriter struct {
	recorder         *httptest.ResponseRecorder
	planner          *geminiTerminalPlanner
	parts            [][]byte
	failAt, flushes  int
	short            bool
	cause            error
	beforeCompletion bool
}

func (w *geminiTerminalWriter) Header() http.Header    { return w.recorder.Header() }
func (w *geminiTerminalWriter) WriteHeader(status int) { w.recorder.WriteHeader(status) }
func (w *geminiTerminalWriter) Write(b []byte) (int, error) {
	if !w.planner.returned {
		w.beforeCompletion = true
	}
	w.parts = append(w.parts, append([]byte(nil), b...))
	if len(w.parts) == w.failAt {
		if w.short {
			return len(b) - 1, nil
		}
		return 0, w.cause
	}
	return w.recorder.Write(b)
}
func (w *geminiTerminalWriter) Flush() { w.flushes++; w.recorder.Flush() }

// fak-test:runtime medium est=1s lane=default
// Unmeasured estimate. Actual handler and test adjudicator; no native decode.
func TestGeminiTerminalSSEStopsAfterFailedWrite(t *testing.T) {
	t.Setenv("FAK_EP_FANOUT_ADDRS", "")
	for _, short := range []bool{false, true} {
		for failAt := 0; failAt <= 3; failAt++ {
			t.Run(fmt.Sprintf("short=%v/write=%d", short, failAt), func(t *testing.T) {
				srv := newTestServer(t)
				p := &geminiTerminalPlanner{}
				srv.planner = p
				w := &geminiTerminalWriter{recorder: httptest.NewRecorder(), planner: p, failAt: failAt, short: short, cause: errors.New("client write failed")}
				req := httptest.NewRequest(http.MethodPost, "/v1beta/models/test-model:streamGenerateContent", strings.NewReader(`{"contents":[{"role":"user","parts":[{"text":"call tools"}]}],"tools":[{"functionDeclarations":[{"name":"allow_a","parameters":{"type":"object"}},{"name":"deny_b","parameters":{"type":"object"}}]}]}`))
				req.Header.Set("Content-Type", "application/json")
				srv.Handler().ServeHTTP(w, req)
				wantWrites, wantFlush := failAt, 0
				if failAt == 0 {
					wantWrites, wantFlush = 3, 1
				}
				if len(w.parts) != wantWrites || w.flushes != wantFlush || p.completed != 1 || p.streamed != 0 || w.beforeCompletion || req.Context().Err() != nil {
					t.Fatalf("writes=%d flush=%d complete=%d live=%d early=%v context=%v", len(w.parts), w.flushes, p.completed, p.streamed, w.beforeCompletion, req.Context().Err())
				}
				if w.recorder.Code != http.StatusOK || w.recorder.Header().Get("Content-Type") != "text/event-stream" || w.recorder.Header().Get("Cache-Control") != "no-cache" || w.recorder.Header().Get("Connection") != "keep-alive" {
					t.Fatalf("status/header=%d %v", w.recorder.Code, w.recorder.Header())
				}
				if string(w.parts[0]) != "data: " {
					t.Fatalf("prefix=%q", w.parts[0])
				}
				if len(w.parts) >= 2 {
					var frame geminiGenerateContentResponse
					if err := json.Unmarshal(w.parts[1], &frame); err != nil {
						t.Fatal(err)
					}
					if len(frame.Candidates) != 1 || frame.UsageMetadata.TotalTokenCount != 6 {
						t.Fatalf("candidate/usage=%+v", frame)
					}
					calls := 0
					for _, part := range frame.Candidates[0].Content.Parts {
						if part.FunctionCall != nil {
							calls++
							if part.FunctionCall.Name != "allow_a" {
								t.Fatalf("unadjudicated call=%+v", part.FunctionCall)
							}
						}
					}
					if calls != 1 {
						t.Fatalf("allowed calls=%d", calls)
					}
				}
				if len(w.parts) == 3 && string(w.parts[2]) != "\n\n" {
					t.Fatalf("terminator=%q", w.parts[2])
				}
				if failAt == 0 {
					want := append(append(append([]byte(nil), w.parts[0]...), w.parts[1]...), w.parts[2]...)
					if !bytes.Equal(w.recorder.Body.Bytes(), want) {
						t.Fatal("successful SSE bytes changed")
					}
				}
			})
		}
	}
}
