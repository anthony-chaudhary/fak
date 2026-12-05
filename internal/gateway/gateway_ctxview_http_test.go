package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
)

func ctxviewBudgetSession() []agent.Message {
	return []agent.Message{
		{Role: agent.RoleSystem, Content: "You are a support agent. Use the tools to help the user."},
		{Role: agent.RoleUser, Content: "rotate the auth token and then check the refund policy"},
		{Role: agent.RoleAssistant, Content: "weather sunny 22C light wind from the west, unrelated chatter to pad the history well beyond the resident budget so a planned view must elide it"},
		{Role: agent.RoleUser, Content: "what is the auth token rotation and refund window"},
	}
}

func captureUpstreamMessages(t *testing.T, got *[]capturedMessage) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			t.Fatalf("read upstream body: %v", err)
		}
		var req struct {
			Messages []capturedMessage `json:"messages"`
		}
		if err := json.Unmarshal(raw, &req); err != nil {
			t.Fatalf("decode upstream request: %v\n%s", err, raw)
		}
		*got = req.Messages
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":11,"completion_tokens":1,"total_tokens":12}}`))
	}))
}

type capturedMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

func postCtxviewChat(t *testing.T, gatewayURL string, messages []agent.Message) {
	t.Helper()
	body, err := json.Marshal(ChatRequest{Model: "test-model", Messages: messages})
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.Post(gatewayURL+"/v1/chat/completions", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d: %s", resp.StatusCode, b)
	}
}

func TestCtxViewHTTPOffForwardsFullHistory(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	var upstreamMsgs []capturedMessage
	upstream := captureUpstreamMessages(t, &upstreamMsgs)
	defer upstream.Close()

	srv, err := New(Config{
		EngineID: "test", Model: "test-model", BaseURL: upstream.URL, Provider: "openai",
		CtxViewBudget: 0, // OFF — the default
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	const traceID = "ctxview-openai-witness"
	srv.SetDefaultTraceID(traceID)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	session := ctxviewBudgetSession()
	postCtxviewChat(t, ts.URL, session)

	if len(upstreamMsgs) != len(session) {
		t.Fatalf("OFF: upstream got %d messages, want the full %d (no planning)", len(upstreamMsgs), len(session))
	}
	for i, m := range upstreamMsgs {
		if m.Content != session[i].Content {
			t.Errorf("OFF: message %d content rewritten: got %q want %q", i, m.Content, session[i].Content)
		}
	}
}

func sessionTokens[T any](items []T, content func(T) string) int {
	n := 0
	for _, it := range items {
		n += (len(content(it)) + 3) / 4
	}
	return n
}

func TestCtxViewHTTPOnPlansHistoryOnTheWire(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	var upstreamMsgs []capturedMessage
	upstream := captureUpstreamMessages(t, &upstreamMsgs)
	defer upstream.Close()

	session := ctxviewBudgetSession()
	fullTokens := sessionTokens(session, func(m agent.Message) string { return m.Content })
	pinFloor := sessionTokens([]agent.Message{session[0], session[1], session[3]}, func(m agent.Message) string { return m.Content })
	budget := pinFloor
	if budget >= fullTokens {
		t.Fatalf("test fixture: pin floor %d must be < full %d so a plan genuinely elides", pinFloor, fullTokens)
	}

	srv, err := New(Config{
		EngineID: "test", Model: "test-model", BaseURL: upstream.URL, Provider: "openai",
		CtxViewBudget: budget,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	const traceID = "ctxview-openai-witness"
	srv.SetDefaultTraceID(traceID)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	postCtxviewChat(t, ts.URL, session)

	if len(upstreamMsgs) == 0 {
		t.Fatal("ON: upstream got an empty history — the planner must never empty a turn")
	}
	if len(upstreamMsgs) >= len(session) {
		t.Fatalf("ON: upstream got %d messages, want strictly fewer than the full %d (the planned view must elide)", len(upstreamMsgs), len(session))
	}
	tokens := sessionTokens(upstreamMsgs, func(m capturedMessage) string { return m.Content })
	for _, m := range upstreamMsgs {
		if m.Content == "" {
			t.Errorf("ON: a forwarded resident span must carry its bytes, got empty content role=%q", m.Role)
		}
	}
	if tokens > budget {
		t.Errorf("ON: forwarded view %d tokens must be <= budget %d (= pin floor)", tokens, budget)
	}
	if tokens >= fullTokens {
		t.Errorf("ON: forwarded view %d tokens must be strictly below the full transcript %d (it must have elided)", tokens, fullTokens)
	}
	for _, m := range upstreamMsgs {
		if strings.Contains(m.Content, "weather sunny 22C") {
			t.Error("ON: the off-topic span should have been elided from the planned view that reached the wire")
		}
	}

	ctxValue := srv.CtxValueReportFor(traceID)
	if ctxValue.Turns.ContextEvents != 1 || ctxValue.Turns.TurnsSinceContextEvent != 0 {
		t.Fatalf("ON: ctxvalue turns = %+v, want one current decoded ctx-view event", ctxValue.Turns)
	}
	turns, _ := srv.VCacheTurnsSnapshot()
	if len(turns) == 0 {
		t.Fatal("ON: vcache snapshot must include the served OpenAI turn with decoded ctx-view evidence")
	}
	got := turns[0]
	if got.ContextEvents != 1 || got.ContextDroppedTurns != 1 || got.ContextShedTokens <= 0 {
		t.Fatalf("ON: decoded ctx-view evidence = events:%d shed:%d dropped:%d, want 1/>0/1",
			got.ContextEvents, got.ContextShedTokens, got.ContextDroppedTurns)
	}
	score := srv.vcacheScoreReport()
	if !score.Planes.ContextWitnessed.Available || score.AgenticActivation.ContextEvents != 1 {
		t.Fatalf("ON: live vcache score context plane = %+v activation=%+v, want witnessed decoded ctx-view event",
			score.Planes.ContextWitnessed, score.AgenticActivation)
	}
}

func TestCtxViewHTTPAnthropicPassthroughOffForwardsRaw(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	inbound := []byte(`{"model":"claude-test","max_tokens":4096,` +
		`"system":[{"type":"text","text":"You are a coding agent.","cache_control":{"type":"ephemeral"}}],` +
		`"messages":[` +
		`{"role":"user","content":"rotate the auth token and check the refund policy"},` +
		`{"role":"assistant","content":"weather sunny 22C light wind from the west, unrelated padding to exceed any small resident budget"},` +
		`{"role":"user","content":"what is the auth token rotation and refund window"}]}`)

	var upstreamBody []byte
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamBody, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`))
	}))
	defer upstream.Close()

	srv, err := New(Config{
		EngineID: "test", Model: "claude-test", BaseURL: upstream.URL, Provider: "anthropic",
		APIKey: "configured-key", CtxViewBudget: 0,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	req, _ := http.NewRequest("POST", ts.URL+"/v1/messages", bytes.NewReader(inbound))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-api-key", "caller-key")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d: %s", resp.StatusCode, b)
	}

	if !bytes.Equal(upstreamBody, inbound) {
		t.Errorf("OFF: passthrough must forward req.Raw byte-for-byte when CtxViewBudget==0:\n got %q\nwant %q", upstreamBody, inbound)
	}
}

func TestCtxViewHTTPAnthropicPassthroughPlansView(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	inbound := []byte(`{"model":"claude-test","max_tokens":4096,` +
		`"system":[{"type":"text","text":"You are a coding agent.","cache_control":{"type":"ephemeral"}}],` +
		`"messages":[` +
		`{"role":"user","content":"rotate the auth token and check the refund policy"},` +
		`{"role":"assistant","content":"weather sunny 22C light wind from the west, unrelated padding to exceed any small resident budget"},` +
		`{"role":"user","content":"what is the auth token rotation and refund window"}]}`)

	var upstreamBody []byte
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamBody, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`))
	}))
	defer upstream.Close()

	srv, err := New(Config{
		EngineID: "test", Model: "claude-test", BaseURL: upstream.URL, Provider: "anthropic",
		APIKey: "configured-key", CtxViewBudget: 8,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	const traceID = "ctxview-passthrough-witness"
	req, _ := http.NewRequest("POST", ts.URL+"/v1/messages", bytes.NewReader(inbound))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-api-key", "caller-key")
	req.Header.Set("X-Trace-Id", traceID)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d: %s", resp.StatusCode, b)
	}

	forwarded := string(upstreamBody)

	if strings.Contains(forwarded, "weather sunny 22C") {
		t.Errorf("(a): the off-topic span must be elided from the forwarded passthrough body, still present:\n%s", forwarded)
	}
	if !strings.Contains(forwarded, "[fak] ctxview-elided") {
		t.Errorf("(a): the elided turn must be replaced by a [fak] ctxview-elided stub:\n%s", forwarded)
	}
	if !strings.Contains(forwarded, "rotate the auth token") || !strings.Contains(forwarded, "what is the auth token rotation") {
		t.Errorf("(a): the resident turns must still be present verbatim in the forwarded body:\n%s", forwarded)
	}

	wantSys := `"system":[{"type":"text","text":"You are a coding agent.","cache_control":{"type":"ephemeral"}}]`
	if !strings.Contains(forwarded, wantSys) {
		t.Errorf("(b): the cached system prefix must be byte-identical in the forwarded body:\nwant %s\ngot  %s", wantSys, forwarded)
	}
	if c := strings.Count(forwarded, `"role":`); c != 3 {
		t.Errorf("(b): the forwarded body must keep all 3 messages (one stubbed in place), got %d role keys:\n%s", c, forwarded)
	}

	permissive := &agent.CtxViewPlanner{Enabled: true, Budget: 1 << 20}
	decoded, err := agent.DecodeAnthropicMessagesRequest(inbound)
	if err != nil {
		t.Fatalf("decode inbound: %v", err)
	}
	recovered, err := permissive.RenderTurn(context.Background(), decoded.Messages)
	if err != nil {
		t.Fatalf("permissive re-plan: %v", err)
	}
	foundWeather := false
	for _, m := range recovered {
		if strings.Contains(m.Content, "weather sunny 22C") {
			foundWeather = true
		}
	}
	if !foundWeather {
		t.Error("(c): the elided weather span must be recoverable under a permissive re-plan (exact recall — the store preserved it)")
	}

	ctxValue := srv.CtxValueReportFor(traceID)
	if ctxValue.Turns.ContextEvents != 1 || ctxValue.Turns.TurnsSinceContextEvent != 0 {
		t.Fatalf("(d): ctxvalue turns = %+v, want one current context event", ctxValue.Turns)
	}
	turns, _ := srv.VCacheTurnsSnapshot()
	if len(turns) == 0 {
		t.Fatal("(d): vcache snapshot must include the served turn with ctx-view context evidence")
	}
	got := turns[0]
	if got.ContextEvents != 1 || got.ContextDroppedTurns != 1 || got.ContextShedTokens <= 0 {
		t.Fatalf("(d): vcache context evidence = events:%d shed:%d dropped:%d, want 1/>0/1",
			got.ContextEvents, got.ContextShedTokens, got.ContextDroppedTurns)
	}
	if sum := srv.AdjudicationSummary(); sum.CompactionFired != 0 || sum.CompactionShedTokens != 0 {
		t.Fatalf("(d): ctx-view must not inflate compaction summary: %+v", sum)
	}
	score := srv.vcacheScoreReport()
	if !score.Planes.ContextWitnessed.Available || score.AgenticActivation.ContextEvents != 1 {
		t.Fatalf("(d): live vcache score context plane = %+v activation=%+v, want witnessed ctx-view event",
			score.Planes.ContextWitnessed, score.AgenticActivation)
	}
}
