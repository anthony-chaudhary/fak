package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/perfledger"
)

const warmContinueDeadFrames = `event: message_start
data: {"type":"message_start","message":{"id":"msg_wc1","type":"message","role":"assistant","model":"claude-test","content":[],"stop_reason":null,"usage":{"input_tokens":10,"cache_read_input_tokens":0,"cache_creation_input_tokens":0,"output_tokens":0}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hel"}}

`

const warmContinueTailFrames = `event: message_start
data: {"type":"message_start","message":{"id":"msg_wc2","type":"message","role":"assistant","model":"claude-test","content":[],"stop_reason":null,"usage":{"input_tokens":14,"cache_read_input_tokens":0,"cache_creation_input_tokens":0,"output_tokens":0}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"lo world"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}

event: message_stop
data: {"type":"message_stop"}

`

func writeDeadPartial(w http.ResponseWriter, frames string) {
	hj, ok := w.(http.Hijacker)
	if !ok {
		return
	}
	conn, bufrw, err := hj.Hijack()
	if err != nil {
		return
	}
	fmt.Fprint(bufrw, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
	fmt.Fprintf(bufrw, "%x\r\n%s\r\n", len(frames), frames) // one chunk, then a premature close
	_ = bufrw.Flush()
	_ = conn.Close()
}

func clientTextDeltas(sse string) string {
	var sb strings.Builder
	for _, line := range strings.Split(sse, "\n") {
		v, ok := strings.CutPrefix(strings.TrimSpace(line), "data:")
		if !ok {
			continue
		}
		var d struct {
			Delta struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"delta"`
		}
		if json.Unmarshal([]byte(strings.TrimSpace(v)), &d) == nil && d.Delta.Type == "text_delta" {
			sb.WriteString(d.Delta.Text)
		}
	}
	return sb.String()
}

func warmContinueInbound() []byte {
	return []byte(`{"model":"claude-test","max_tokens":4096,"stream":true,` +
		`"messages":[{"role":"user","content":"say hello world"}]}`)
}

func postStreamCollect(t *testing.T, gatewayURL string, inbound []byte) (string, int) {
	t.Helper()
	req, _ := http.NewRequest("POST", gatewayURL+"/v1/messages", strings.NewReader(string(inbound)))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-api-key", "caller-key")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	return string(body), resp.StatusCode
}

func TestWarmContinueResumesLiveTurnAcrossWorkerDeath(t *testing.T) {
	t.Setenv("FAK_WARM_CONTINUE", "1")
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	var calls int32
	var contBody []byte
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if atomic.AddInt32(&calls, 1) == 1 {
			writeDeadPartial(w, warmContinueDeadFrames) // die mid-turn after "Hel"
			return
		}
		contBody, _ = io.ReadAll(r.Body) // the continuation (replay-as-context) request
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, warmContinueTailFrames)
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
	}))
	defer upstream.Close()

	srv, err := New(Config{
		EngineID: "test", Model: "claude-test", BaseURL: upstream.URL, Provider: "anthropic",
		APIKey: "configured-key",
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body, status := postStreamCollect(t, ts.URL, warmContinueInbound())
	if status != 200 {
		t.Fatalf("status = %d, want 200: %s", status, body)
	}

	if got := atomic.LoadInt32(&calls); got != 2 {
		t.Fatalf("upstream calls = %d, want 2 (one death + one warm-continue)", got)
	}
	if txt := clientTextDeltas(body); txt != "Hello world" {
		t.Fatalf("client saw text %q, want %q (unbroken prefix+continuation)", txt, "Hello world")
	}
	if n := strings.Count(body, `"text":"Hel"`); n != 1 {
		t.Fatalf("delivered prefix \"Hel\" appears %d times, want exactly 1 (no duplication)", n)
	}
	if strings.Contains(body, "event: error") {
		t.Fatalf("warm-continue must hide the death: client got a terminal error frame:\n%s", body)
	}
	if n := strings.Count(body, "event: message_stop"); n != 1 {
		t.Fatalf("client saw %d message_stop frames, want exactly 1 unbroken turn:\n%s", n, body)
	}

	cb := string(contBody)
	if cb == "" {
		t.Fatal("continuation request had no body — the warm-continue re-issue did not run")
	}
	if !strings.Contains(cb, `"role":"assistant"`) || !strings.Contains(cb, `"content":"Hel"`) {
		t.Fatalf("continuation must append the delivered text as an assistant prefill turn:\n%s", cb)
	}
	if !strings.Contains(cb, `"max_tokens":4095`) {
		t.Fatalf("continuation must decrement max_tokens by the delivered estimate (want 4095):\n%s", cb)
	}
}

const warmContinueToolDeathFrames = `event: message_start
data: {"type":"message_start","message":{"id":"msg_wc2","type":"message","role":"assistant","model":"claude-test","content":[],"stop_reason":null,"usage":{"input_tokens":14,"cache_read_input_tokens":0,"cache_creation_input_tokens":0,"output_tokens":0}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"lo"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: content_block_start
data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_wc","name":"allow_run"}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"cmd\":\"ls\"}"}}

`

const warmContinueToolCleanFrames = `event: message_start
data: {"type":"message_start","message":{"id":"msg_wc3","type":"message","role":"assistant","model":"claude-test","content":[],"stop_reason":null,"usage":{"input_tokens":18,"cache_read_input_tokens":0,"cache_creation_input_tokens":0,"output_tokens":0}}}

event: content_block_start
data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_wc","name":"allow_run"}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"cmd\":\"ls\"}"}}

event: content_block_stop
data: {"type":"content_block_stop","index":1}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":5}}

event: message_stop
data: {"type":"message_stop"}

`

func TestWarmContinueStandsDownWhenContinuationHoldsToolUse(t *testing.T) {
	t.Setenv("FAK_WARM_CONTINUE", "1")
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	var calls int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch atomic.AddInt32(&calls, 1) {
		case 1:
			writeDeadPartial(w, warmContinueDeadFrames) // die mid-turn after "Hel"
		case 2:
			writeDeadPartial(w, warmContinueToolDeathFrames) // continuation dies holding a tool_use
		default:
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, warmContinueToolCleanFrames)
			if f, ok := w.(http.Flusher); ok {
				f.Flush()
			}
		}
	}))
	defer upstream.Close()

	srv, err := New(Config{
		EngineID: "test", Model: "claude-test", BaseURL: upstream.URL, Provider: "anthropic",
		APIKey: "configured-key",
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body, status := postStreamCollect(t, ts.URL, warmContinueInbound())
	if status != 200 {
		t.Fatalf("status = %d, want 200: %s", status, body)
	}

	if got := atomic.LoadInt32(&calls); got != 2 {
		t.Fatalf("upstream calls = %d, want 2 (warm-continue must stand down once a tool_use is held)", got)
	}
	if n := strings.Count(body, `"type":"tool_use"`); n != 0 {
		t.Fatalf("client saw %d tool_use blocks, want 0 (the held batch must not flush on a stand-down):\n%s", n, body)
	}
	if txt := clientTextDeltas(body); txt != "Hello" {
		t.Fatalf("client saw text %q, want %q (delivered prefix + continuation, no duplication)", txt, "Hello")
	}
	if !strings.Contains(body, "event: error") {
		t.Fatalf("a stand-down must end the client stream with a terminal error frame:\n%s", body)
	}
}

func TestWarmContinueGatedOffEndsWithTerminalError(t *testing.T) {
	t.Setenv("FAK_WARM_CONTINUE", "") // explicitly OFF
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	var calls int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&calls, 1)
		writeDeadPartial(w, warmContinueDeadFrames)
	}))
	defer upstream.Close()

	srv, err := New(Config{
		EngineID: "test", Model: "claude-test", BaseURL: upstream.URL, Provider: "anthropic",
		APIKey: "configured-key",
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body, status := postStreamCollect(t, ts.URL, warmContinueInbound())
	if status != 200 {
		t.Fatalf("status = %d, want 200 (stream already opened): %s", status, body)
	}
	if got := atomic.LoadInt32(&calls); got != 1 {
		t.Fatalf("upstream calls = %d, want 1 (gate OFF: no warm-continue)", got)
	}
	if !strings.Contains(body, "event: error") {
		t.Fatalf("gate OFF: the mid-stream death must end the client stream with a terminal error frame:\n%s", body)
	}
	if !strings.Contains(body, `"text":"Hel"`) {
		t.Fatalf("gate OFF: the delivered prefix should still have been relayed before the error:\n%s", body)
	}
	if strings.Contains(body, "lo world") {
		t.Fatalf("gate OFF: no continuation should have been emitted:\n%s", body)
	}
}

const warmContinueNewlineDeadFrames = `event: message_start
data: {"type":"message_start","message":{"id":"msg_wc3","type":"message","role":"assistant","model":"claude-test","content":[],"stop_reason":null,"usage":{"input_tokens":10,"cache_read_input_tokens":0,"cache_creation_input_tokens":0,"output_tokens":0}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"# Title\n"}}

`

func TestWarmContinueTrimsTrailingWhitespaceFromPrefill(t *testing.T) {
	t.Setenv("FAK_WARM_CONTINUE", "1")
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	var calls int32
	var contBody []byte
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if atomic.AddInt32(&calls, 1) == 1 {
			writeDeadPartial(w, warmContinueNewlineDeadFrames)
			return
		}
		contBody, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, warmContinueTailFrames)
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
	}))
	defer upstream.Close()

	srv, err := New(Config{
		EngineID: "test", Model: "claude-test", BaseURL: upstream.URL, Provider: "anthropic",
		APIKey: "configured-key",
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body, status := postStreamCollect(t, ts.URL, warmContinueInbound())
	if status != 200 {
		t.Fatalf("status = %d, want 200: %s", status, body)
	}
	if got := atomic.LoadInt32(&calls); got != 2 {
		t.Fatalf("upstream calls = %d, want 2 (one death + one warm-continue)", got)
	}
	cb := string(contBody)
	if !strings.Contains(cb, `"content":"# Title"`) {
		t.Fatalf("continuation prefill must be right-trimmed (want content \"# Title\"):\n%s", cb)
	}
	if strings.Contains(cb, `"content":"# Title\n"`) {
		t.Fatalf("continuation prefill still ends in whitespace — Anthropic refuses that turn:\n%s", cb)
	}
	if txt := clientTextDeltas(body); txt != "# Title\nlo world" {
		t.Fatalf("client saw text %q, want %q", txt, "# Title\nlo world")
	}
}

func TestWarmContinuePrefillMergesOntoTrailingAssistantTurn(t *testing.T) {
	for _, tc := range []struct {
		name, inbound, wantMsgs string
	}{
		{
			name:     "string content",
			inbound:  `{"model":"m","max_tokens":100,"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"Once upon "}]}`,
			wantMsgs: `[{"role":"user","content":"hi"},{"content":"Once upon a time","role":"assistant"}]`,
		},
		{
			name:     "block array content",
			inbound:  `{"model":"m","max_tokens":100,"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":[{"type":"text","text":"Once upon "}]}]}`,
			wantMsgs: `[{"role":"user","content":"hi"},{"content":[{"text":"Once upon a time","type":"text"}],"role":"assistant"}]`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			out, ok := warmContinueBody([]byte(tc.inbound), "a time", 2)
			if !ok {
				t.Fatal("warmContinueBody refused a mergeable trailing assistant turn")
			}
			var m map[string]json.RawMessage
			if err := json.Unmarshal(out, &m); err != nil {
				t.Fatalf("continuation body is not an object: %v", err)
			}
			if got := string(m["messages"]); got != tc.wantMsgs {
				t.Fatalf("messages =\n  %s\nwant\n  %s", got, tc.wantMsgs)
			}
			if n := strings.Count(string(m["messages"]), `"role":"assistant"`); n != 1 {
				t.Fatalf("assistant turns = %d, want 1 (merged, not stacked): %s", n, m["messages"])
			}
			if got := string(m["max_tokens"]); got != "98" {
				t.Fatalf("max_tokens = %s, want 98 (100 - delivered estimate)", got)
			}
		})
	}
}

func TestWarmContinueBodyRefusesUnreplayablePrefix(t *testing.T) {
	inbound := []byte(`{"model":"m","max_tokens":100,"messages":[{"role":"user","content":"hi"}]}`)
	if _, ok := warmContinueBody(inbound, "  \n\t ", 1); ok {
		t.Fatal("an all-whitespace prefix must not be replayed as a prefill turn")
	}
	if _, ok := warmContinueBody([]byte(`{"model":"m"}`), "text", 1); ok {
		t.Fatal("a body with no messages array must be refused")
	}
}

func TestCanWarmContinueStandsDownWhenThinkingEnabled(t *testing.T) {
	t.Setenv("FAK_WARM_CONTINUE", "1")
	newPassthrough := func(raw string) *anthropicPassthrough {
		p := &anthropicPassthrough{req: &agent.AnthropicMessagesRequest{Raw: []byte(raw)}}
		p.asstText.WriteString("delivered")
		return p
	}
	death := io.ErrUnexpectedEOF

	plain := `{"model":"m","max_tokens":100,"messages":[{"role":"user","content":"hi"}]}`
	if !newPassthrough(plain).canWarmContinue(death) {
		t.Fatal("a text-only turn with the gate armed should warm-continue")
	}
	thinking := `{"model":"m","max_tokens":100,"thinking":{"type":"enabled","budget_tokens":1024},` +
		`"messages":[{"role":"user","content":"hi"}]}`
	if newPassthrough(thinking).canWarmContinue(death) {
		t.Fatal("thinking enabled on the request must stand warm-continue down (prefill unsupported)")
	}
	off := `{"model":"m","max_tokens":100,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"hi"}]}`
	if !newPassthrough(off).canWarmContinue(death) {
		t.Fatal("thinking explicitly disabled should still warm-continue")
	}
}

// fak-test:runtime fast est=1ms lane=default
func TestWarmContinuationTerminalErrorsAreNotMigratable(t *testing.T) {
	for _, cause := range []error{context.Canceled, context.DeadlineExceeded} {
		for _, err := range []error{cause, fmt.Errorf("upstream read: %w", cause)} {
			if warmContinuableErr(err) {
				t.Errorf("terminal error eligible: %v", err)
			}
		}
	}
	if warmContinuableErr(nil) || warmContinuableErr(&agent.UpstreamStatusError{Status: 400}) {
		t.Fatal("nil/status admission changed")
	}
	for _, err := range []error{io.ErrUnexpectedEOF, errors.New("connection reset"), &agent.UpstreamStalledError{Kind: "idle", Err: agent.ErrUpstreamStalled}, &agent.UpstreamStalledError{Kind: "no-progress", Err: agent.ErrUpstreamStalled}, &agent.UpstreamStalledError{Kind: "max-duration", Err: agent.ErrUpstreamStalled}} {
		if !warmContinuableErr(err) {
			t.Errorf("existing eligible failure rejected: %v", err)
		}
	}
}

func warmCancellationOwner(ctx context.Context, send func(string, any)) *anthropicPassthrough {
	p := &anthropicPassthrough{r: httptest.NewRequest(http.MethodPost, "/v1/messages", nil).WithContext(ctx), req: &agent.AnthropicMessagesRequest{Raw: warmContinueInbound()}, openClientBlock: 0, send: send}
	p.asstText.WriteString("Hel")
	return p
}

func warmGuardedPlanner(calls *int) *agent.HTTPPlanner {
	hp := agent.NewHTTPPlanner("http://warm.invalid", "claude-test", "")
	hp.Provider = agent.ProviderAnthropic
	hp.Client = &http.Client{Transport: warmCancelRoundTripper(func(r *http.Request) (*http.Response, error) {
		(*calls)++
		return nil, errors.New("warm-guard: planner reached on a canceled entry")
	})}
	return hp
}

// fak-test:runtime fast est=1ms lane=default
func TestWarmContinuationCanceledBeforeEntryOrCall(t *testing.T) {
	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	deadline, stop := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer stop()
	for _, ctx := range []context.Context{canceled, deadline} {
		writes := 0
		plannerCalls := 0
		p := warmCancellationOwner(ctx, func(string, any) { writes++ })
		if err := p.warmContinue(warmGuardedPlanner(&plannerCalls), "", ""); err != ctx.Err() {
			t.Fatalf("entry cause=%v want%v", err, ctx.Err())
		}
		if writes != 0 || p.continuing || p.openClientBlock != 0 {
			t.Fatal("canceled recovery changed state or wrote a frame")
		}
		if plannerCalls != 0 {
			t.Fatalf("canceled entry reached the planner %d time(s)", plannerCalls)
		}
	}
	ctx, cancelDuringClose := context.WithCancel(context.Background())
	defer cancelDuringClose()
	writes := 0
	plannerCalls := 0
	p := warmCancellationOwner(ctx, func(event string, _ any) {
		writes++
		if event != "content_block_stop" {
			t.Errorf("unexpected close event %s", event)
		}
		cancelDuringClose()
	})
	if err := p.warmContinue(warmGuardedPlanner(&plannerCalls), "", ""); err != context.Canceled {
		t.Fatalf("post-close cause=%v", err)
	}
	if writes != 1 || p.openClientBlock != -1 {
		t.Fatal("existing close not completed exactly once")
	}
	if plannerCalls != 0 {
		t.Fatalf("cancel during close reached the planner %d time(s)", plannerCalls)
	}
}

type warmCancelRoundTripper func(*http.Request) (*http.Response, error)

func (f warmCancelRoundTripper) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

type warmCancelReadBody struct{ cancel context.CancelFunc }

func (b *warmCancelReadBody) Read([]byte) (int, error) { b.cancel(); return 0, io.ErrUnexpectedEOF }
func (*warmCancelReadBody) Close() error               { return nil }

// fak-test:runtime fast est=1ms lane=default
func TestWarmContinuationCanceledDuringAttemptKeepsContextCause(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	attempts, writes := 0, 0
	p := warmCancellationOwner(ctx, func(string, any) { writes++ })
	hp := agent.NewHTTPPlanner("http://warm.invalid", "claude-test", "")
	hp.Provider = agent.ProviderAnthropic
	hp.Client = &http.Client{Transport: warmCancelRoundTripper(func(r *http.Request) (*http.Response, error) {
		attempts++
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: &warmCancelReadBody{cancel: cancel}, Request: r}, nil
	})}
	if err := p.warmContinue(hp, "key", ""); err != context.Canceled {
		t.Fatalf("attempt cause=%v", err)
	}
	if attempts != 1 || writes != 1 {
		t.Fatalf("recovery continued after cancel: attempts=%d writes=%d", attempts, writes)
	}
}

type warmCancelOnTextWriter struct {
	*httptest.ResponseRecorder
	cancel context.CancelFunc
	once   sync.Once
}

func (w *warmCancelOnTextWriter) Write(b []byte) (int, error) {
	n, err := w.ResponseRecorder.Write(b)
	if strings.Contains(string(b), "Hel") {
		w.once.Do(w.cancel)
	}
	return n, err
}

// fak-test:runtime medium est=100ms lane=default
func TestWarmContinuationPublicPassthroughStopsOnCallerCancel(t *testing.T) {
	t.Setenv("FAK_WARM_CONTINUE", "1")
	t.Setenv("FAK_STREAM_HEARTBEAT_S", "")
	t.Setenv("FAK_EP_FANOUT_ADDRS", "")
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var calls atomic.Int32
	upDone := make(chan struct{})
	var doneOnce sync.Once
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		_, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, warmContinueDeadFrames)
		w.(http.Flusher).Flush()
		<-r.Context().Done()
		doneOnce.Do(func() { close(upDone) })
	}))
	defer upstream.Close()
	srv, err := New(Config{EngineID: "test", Model: "claude-test", BaseURL: upstream.URL, Provider: "anthropic", APIKey: "configured-key"})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	writer := &warmCancelOnTextWriter{ResponseRecorder: httptest.NewRecorder(), cancel: cancel}
	req := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(string(warmContinueInbound()))).WithContext(ctx)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-api-key", "caller-key")
	done := make(chan struct{})
	go func() { defer close(done); srv.Handler().ServeHTTP(writer, req) }()
	defer func() {
		cancel()
		select {
		case <-done:
		case <-time.After(3 * time.Second):
			t.Error("handler did not join")
		}
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("canceled passthrough did not terminate")
	}
	select {
	case <-upDone:
	case <-time.After(3 * time.Second):
		t.Fatal("upstream request not canceled")
	}
	if calls.Load() != 1 || ctx.Err() != context.Canceled {
		t.Fatalf("calls=%d context=%v", calls.Load(), ctx.Err())
	}
	body := writer.Body.String()
	if !strings.Contains(body, "Hel") || strings.Contains(body, "content_block_stop") {
		t.Fatalf("canceled turn entered recovery: %q", body)
	}
	recs, _, _ := srv.metrics.perfRecordsSnapshot()
	canceledRows := 0
	for _, rec := range recs {
		if rec.Error == perfledger.ErrorClientCanceled {
			canceledRows++
		}
	}
	if canceledRows != 1 {
		t.Fatalf("perf ledger holds %d client_canceled row(s), want exactly 1", canceledRows)
	}
}

// fak-test:runtime fast est=1ms lane=default
func TestWarmContinuationCancelAtFinalAttemptPreservesCause(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	attempts, logs := 0, 0
	p := warmCancellationOwner(ctx, func(string, any) {})
	p.s = &Server{logf: func(string, ...any) {
		logs++
		if logs == warmContinueMaxAttempts {
			cancel()
		}
	}}
	hp := agent.NewHTTPPlanner("http://warm.invalid", "claude-test", "")
	hp.Provider = agent.ProviderAnthropic
	hp.Client = &http.Client{Transport: warmCancelRoundTripper(func(r *http.Request) (*http.Response, error) {
		attempts++
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: &warmCancelReadBody{cancel: func() {}}, Request: r}, nil
	})}
	if err := p.warmContinue(hp, "key", ""); err != context.Canceled {
		t.Fatalf("final callback replaced cause: %v", err)
	}
	if attempts != warmContinueMaxAttempts || logs != warmContinueMaxAttempts {
		t.Fatalf("fixture did not reach final attempt: %d/%d", attempts, logs)
	}
}
