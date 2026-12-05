package gateway

import (
	"bytes"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

const anthropicStreamFrames = `event: message_start
data: {"type":"message_start","message":{"id":"msg_strm","type":"message","role":"assistant","model":"claude-test","content":[],"stop_reason":null,"usage":{"input_tokens":11,"cache_read_input_tokens":7,"cache_creation_input_tokens":0,"output_tokens":0}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}

event: message_stop
data: {"type":"message_stop"}

`

func anthropicStreamUpstream(t *testing.T, got *[]byte) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		*got, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, anthropicStreamFrames)
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
	}))
}

func postAnthropicStream(t *testing.T, gatewayURL string, inbound []byte) {
	t.Helper()
	req, _ := http.NewRequest("POST", gatewayURL+"/v1/messages", bytes.NewReader(inbound))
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
	_, _ = io.Copy(io.Discard, resp.Body)
}

func TestCtxViewStreamPassthroughOffForwardsRaw(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	inbound := []byte(`{"model":"claude-test","max_tokens":4096,"stream":true,` +
		`"system":[{"type":"text","text":"You are a coding agent.","cache_control":{"type":"ephemeral"}}],` +
		`"messages":[` +
		`{"role":"user","content":"rotate the auth token and check the refund policy"},` +
		`{"role":"assistant","content":"weather sunny 22C light wind from the west, unrelated padding to exceed any small resident budget"},` +
		`{"role":"user","content":"what is the auth token rotation and refund window"}]}`)

	var upstreamBody []byte
	upstream := anthropicStreamUpstream(t, &upstreamBody)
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

	postAnthropicStream(t, ts.URL, inbound)

	if !bytes.Equal(upstreamBody, inbound) {
		t.Errorf("OFF: streaming passthrough must forward req.Raw byte-for-byte when CtxViewBudget==0:\n got %q\nwant %q", upstreamBody, inbound)
	}
}

func TestCtxViewStreamPassthroughPlansView(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	inbound := []byte(`{"model":"claude-test","max_tokens":4096,"stream":true,` +
		`"system":[{"type":"text","text":"You are a coding agent.","cache_control":{"type":"ephemeral"}}],` +
		`"messages":[` +
		`{"role":"user","content":"rotate the auth token and check the refund policy"},` +
		`{"role":"assistant","content":"weather sunny 22C light wind from the west, unrelated padding to exceed any small resident budget"},` +
		`{"role":"user","content":"what is the auth token rotation and refund window"}]}`)

	var upstreamBody []byte
	upstream := anthropicStreamUpstream(t, &upstreamBody)
	defer upstream.Close()

	srv, err := New(Config{
		EngineID: "test", Model: "claude-test", BaseURL: upstream.URL, Provider: "anthropic",
		APIKey: "configured-key", CtxViewBudget: 8,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	const traceID = "ctxview-stream-witness"
	srv.SetDefaultTraceID(traceID)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	postAnthropicStream(t, ts.URL, inbound)

	forwarded := string(upstreamBody)
	if forwarded == "" {
		t.Fatal("streaming upstream received no body — the live passthrough branch did not run (check that the mock returns text/event-stream so StreamAnthropicRaw does not fall back to buffered)")
	}
	if bytes.Equal(upstreamBody, inbound) {
		t.Fatalf("ON: the forwarded streaming body is byte-identical to the inbound — the ctxview transform did not reach the streaming wire:\n%s", forwarded)
	}

	if strings.Contains(forwarded, "weather sunny 22C") {
		t.Errorf("(a): the off-topic span must be elided from the forwarded streaming body, still present:\n%s", forwarded)
	}
	if !strings.Contains(forwarded, "[fak] ctxview-elided") {
		t.Errorf("(a): the elided turn must be replaced by a [fak] ctxview-elided stub on the streaming wire:\n%s", forwarded)
	}
	if !strings.Contains(forwarded, "rotate the auth token") || !strings.Contains(forwarded, "what is the auth token rotation") {
		t.Errorf("(a): the resident turns must still be present verbatim in the forwarded streaming body:\n%s", forwarded)
	}

	wantSys := `"system":[{"type":"text","text":"You are a coding agent.","cache_control":{"type":"ephemeral"}}]`
	if !strings.Contains(forwarded, wantSys) {
		t.Errorf("(b): the cached system prefix must be byte-identical in the forwarded streaming body:\nwant %s\ngot  %s", wantSys, forwarded)
	}
	if !strings.Contains(forwarded, `"stream":true`) {
		t.Errorf("(b): the forwarded streaming body must still carry stream:true:\n%s", forwarded)
	}
	if c := strings.Count(forwarded, `"role":`); c != 3 {
		t.Errorf("(b): the forwarded streaming body must keep all 3 messages (one stubbed in place), got %d role keys:\n%s", c, forwarded)
	}

	ctxValue := srv.CtxValueReportFor(traceID)
	if ctxValue.Turns.ContextEvents != 1 || ctxValue.Turns.TurnsSinceContextEvent != 0 {
		t.Fatalf("streaming ctxvalue turns = %+v, want one current context event", ctxValue.Turns)
	}
	turns, _ := srv.VCacheTurnsSnapshot()
	if len(turns) == 0 || turns[0].ContextEvents != 1 || turns[0].ContextDroppedTurns != 1 || turns[0].ContextShedTokens <= 0 {
		t.Fatalf("streaming vcache context evidence = %+v, want one ctx-view dropped/shed witness", turns)
	}
}
