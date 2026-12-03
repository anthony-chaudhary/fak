package agent

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// blockingSSEServer is an httptest server that writes a fixed SSE prefix, FLUSHES it (so the
// client genuinely receives those bytes and opens the stream), then BLOCKS without closing
// the connection — the upstream-stall failure mode. The block is released only when the test
// ends (release is closed in t.Cleanup), so the server goroutine never leaks. contentType
// selects the wire ("text/event-stream" for both the OpenAI and Anthropic SSE shapes here).
func blockingSSEServer(t *testing.T, contentType, prefix string) *httptest.Server {
	t.Helper()
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", contentType)
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, prefix)
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
		<-release // go silent: bytes stop arriving but the stream stays open (a stall)
	}))
	t.Cleanup(func() {
		close(release)
		srv.Close()
	})
	return srv
}

// steadySSEServer writes each frame in frames, flushing and sleeping `gap` between them, then
// closes. A healthy-but-slow stream whose inter-byte gaps stay under the idle window must NOT
// trip the stall reader even though the WHOLE turn outlasts the window.
func steadySSEServer(t *testing.T, contentType string, frames []string, gap time.Duration) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", contentType)
		w.WriteHeader(http.StatusOK)
		f, _ := w.(http.Flusher)
		for _, fr := range frames {
			_, _ = io.WriteString(w, fr)
			if f != nil {
				f.Flush()
			}
			time.Sleep(gap)
		}
	}))
	t.Cleanup(srv.Close)
	return srv
}

// TestStreamStallTripsOnSilentUpstream drives CompleteStream against an OpenAI-compatible
// upstream that emits a couple of frames then goes silent. With a short stall window the
// read must abort as *UpstreamStalledError well before the planner's whole-request timeout —
// the bug this change fixes (a stalled stream used to hang for the full Client.Timeout).
func TestStreamStallTripsOnSilentUpstream(t *testing.T) {
	const prefix = "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"},\"finish_reason\":null}]}\n\n"
	srv := blockingSSEServer(t, "text/event-stream", prefix)

	p := NewHTTPPlanner(srv.URL, "m", "")
	p.StreamStallTimeout = 5 * time.Second
	done := make(chan error, 1)
	go func() {
		_, err := p.CompleteStream(context.Background(), func(string) error { return nil },
			[]Message{{Role: RoleUser, Content: "hi"}}, nil)
		done <- err
	}()

	select {
	case err := <-done:
		var stalled *UpstreamStalledError
		if !errors.As(err, &stalled) {
			t.Fatalf("err = %v, want *UpstreamStalledError", err)
		}
		if !errors.Is(err, ErrUpstreamStalled) {
			t.Fatalf("errors.Is(err, ErrUpstreamStalled) = false, err = %v", err)
		}
	case <-time.After(30 * time.Second):
		t.Fatal("CompleteStream did not return within 30s — the stall deadline did not fire (the hang regressed)")
	}
}

// TestStreamStallDoesNotTripOnSteadyStream proves a healthy-but-slow stream is never tripped:
// the frames arrive with inter-byte gaps UNDER the window, even though the whole turn (sum of
// gaps) outlasts a single window. The turn must complete with full content and no error.
func TestStreamStallDoesNotTripOnSteadyStream(t *testing.T) {
	frames := []string{
		"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n",
		"data: {\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":null}]}\n\n",
		"data: {\"choices\":[{\"delta\":{\"content\":\"b\"},\"finish_reason\":null}]}\n\n",
		"data: {\"choices\":[{\"delta\":{\"content\":\"c\"},\"finish_reason\":null}]}\n\n",
		"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
		"data: [DONE]\n\n",
	}
	// 2s gap < 5s window, but 6 frames * 2s = 12s > one window: a whole-request-timeout
	// approach would either cut this off or fail to detect a real stall; the idle window
	// distinguishes them.
	srv := steadySSEServer(t, "text/event-stream", frames, 2*time.Second)

	p := NewHTTPPlanner(srv.URL, "m", "")
	p.StreamStallTimeout = 5 * time.Second
	comp, err := p.CompleteStream(context.Background(), func(string) error { return nil },
		[]Message{{Role: RoleUser, Content: "hi"}}, nil)
	if err != nil {
		t.Fatalf("CompleteStream on a steady stream: unexpected error %v", err)
	}
	if comp.Message.Content != "abc" {
		t.Fatalf("content = %q, want %q", comp.Message.Content, "abc")
	}
	if comp.FinishReason != "stop" {
		t.Fatalf("finish = %q, want stop", comp.FinishReason)
	}
}

// TestStreamAnthropicRawStallTrips is the Anthropic twin of the OpenAI stall test: the
// flagship `fak guard -- claude` passthrough goes through StreamAnthropicRaw, so the stall
// deadline must protect it too. The upstream opens with message_start + a delta, then stalls.
func TestStreamAnthropicRawStallTrips(t *testing.T) {
	prefix := strings.Join([]string{
		`event: message_start`,
		`data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-test","content":[],"stop_reason":null,"usage":{"input_tokens":3,"cache_read_input_tokens":0,"cache_creation_input_tokens":0,"output_tokens":0}}}`,
		``,
		`event: content_block_start`,
		`data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
		``,
		`event: content_block_delta`,
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"chec"}}`,
		``,
		``,
	}, "\n")
	srv := blockingSSEServer(t, "text/event-stream", prefix)

	p, err := NewProviderHTTPPlanner("anthropic", srv.URL, "claude-test", "k")
	if err != nil {
		t.Fatalf("NewProviderHTTPPlanner: %v", err)
	}
	p.StreamStallTimeout = 5 * time.Second
	rawBody := []byte(`{"model":"claude-test","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"hi"}]}`)

	done := make(chan error, 1)
	go func() {
		done <- p.StreamAnthropicRaw(context.Background(), rawBody, "k", "", func(AnthropicSSEEvent) error { return nil })
	}()

	select {
	case err := <-done:
		var stalled *UpstreamStalledError
		if !errors.As(err, &stalled) {
			t.Fatalf("err = %v, want *UpstreamStalledError", err)
		}
	case <-time.After(30 * time.Second):
		t.Fatal("StreamAnthropicRaw did not return within 30s — the stall deadline did not fire")
	}
}

// TestStreamStallSentinelDistinctFromEOF proves the stall mapping is gated on the timer
// actually firing: a clean, fully-closed stream returns nil (not a spurious stall), and a
// stream the server closes early surfaces as a normal read outcome, NEVER as a stall.
func TestStreamStallSentinelDistinctFromEOF(t *testing.T) {
	// (a) Clean, complete stream — no stall.
	const body = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n" +
		"data: [DONE]\n\n"
	srv, _ := sseServer(t, body)
	p := NewHTTPPlanner(srv.URL, "m", "")
	p.StreamStallTimeout = 5 * time.Second
	comp, err := p.CompleteStream(context.Background(), func(string) error { return nil },
		[]Message{{Role: RoleUser, Content: "hi"}}, nil)
	if err != nil {
		t.Fatalf("clean stream returned error %v, want nil", err)
	}
	if errors.Is(err, ErrUpstreamStalled) {
		t.Fatal("clean stream reported as stalled")
	}
	if comp.Message.Content != "hi" {
		t.Fatalf("content = %q, want hi", comp.Message.Content)
	}

	// (b) Server closes mid-stream (a truncated stream, NOT silence): the scanner sees EOF
	// promptly, so the turn ends without the timer firing — and is never tagged as a stall.
	srv2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"par\"},\"finish_reason\":null}]}\n\n")
		// handler returns -> connection closes -> client read hits EOF, not a stall.
	}))
	t.Cleanup(srv2.Close)
	p2 := NewHTTPPlanner(srv2.URL, "m", "")
	p2.StreamStallTimeout = 5 * time.Second
	comp2, err2 := p2.CompleteStream(context.Background(), func(string) error { return nil },
		[]Message{{Role: RoleUser, Content: "hi"}}, nil)
	if errors.Is(err2, ErrUpstreamStalled) {
		t.Fatalf("a server-closed (EOF) stream was misreported as a stall: %v", err2)
	}
	// A truncated stream with no [DONE] is a clean scanner EOF here, so err2 is nil and the
	// partial content is returned — the point is only that it is NOT a stall.
	if comp2 != nil && comp2.Message.Content != "par" {
		t.Fatalf("partial content = %q, want par", comp2.Message.Content)
	}
}

// TestFirstTokenStalledErrorKindAndMessage pins the buffered first-token watchdog error's
// kind, operator-facing message, sentinel unwrap, and predicate, so the gateway's distinct
// 504 message arm keys on a stable contract.
func TestFirstTokenStalledErrorKindAndMessage(t *testing.T) {
	err := NewFirstTokenStalledError(60 * time.Second)
	if err.Kind != "first-token" {
		t.Fatalf("Kind = %q, want first-token", err.Kind)
	}
	if !strings.Contains(err.Error(), "first token") {
		t.Fatalf("message = %q, want it to name the first token", err.Error())
	}
	if !errors.Is(err, ErrUpstreamStalled) {
		t.Fatalf("errors.Is(err, ErrUpstreamStalled) = false, err = %v", err)
	}
	if !IsFirstTokenStall(err) {
		t.Fatalf("IsFirstTokenStall(err) = false, err = %v", err)
	}
	if IsFirstTokenStall(&UpstreamStalledError{Idle: 60 * time.Second}) {
		t.Fatal("IsFirstTokenStall must be false for the zero/kindless idle stall")
	}
}

// TestStreamStallTimeoutClamp pins ResolveStreamStallTimeout and (*HTTPPlanner).streamStallWindow
// band semantics (#13608): zero/negative -> 60s default, [5s, 600s] honored, out-of-band falls
// back to the 60s default.
func TestStreamStallTimeoutClamp(t *testing.T) {
	cases := []struct {
		in   time.Duration
		want time.Duration
	}{
		{0, 60 * time.Second},
		{-time.Second, 60 * time.Second},
		{time.Second, 60 * time.Second},     // below the 5s floor -> default
		{4 * time.Second, 60 * time.Second}, // below the 5s floor -> default
		{5 * time.Second, 5 * time.Second},  // floor
		{600 * time.Second, 600 * time.Second},
		{601 * time.Second, 60 * time.Second}, // above the 600s ceiling -> default
	}
	for _, c := range cases {
		if got := ResolveStreamStallTimeout(c.in); got != c.want {
			t.Errorf("ResolveStreamStallTimeout(%s) = %s, want %s", c.in, got, c.want)
		}
		p := &HTTPPlanner{StreamStallTimeout: c.in}
		if got := p.streamStallWindow(); got != c.want {
			t.Errorf("(&HTTPPlanner{StreamStallTimeout: %s}).streamStallWindow() = %s, want %s", c.in, got, c.want)
		}
	}
}

// fak-test:runtime fast est=1s
func TestAgentComputeProgressStallWatchdogSurvivesPastHorizon(t *testing.T) {
	pr, pw := io.Pipe()
	hb := NewComputeProgressHeartbeat()

	const idleWindow = 80 * time.Millisecond
	const progressWindow = 120 * time.Millisecond
	const totalPrefill = 260 * time.Millisecond // >3x idle, >2x progress

	wd := NewComputeProgressWatchdog(pr, idleWindow, progressWindow, hb)
	defer func() { _ = wd.Close() }()

	done := make(chan struct{})
	t.Cleanup(func() {
		select {
		case <-done:
		default:
			_ = pw.Close()
		}
	})

	go func() {
		defer close(done)
		deadline := time.Now().Add(totalPrefill)
		for time.Now().Before(deadline) {
			hb.Tick()
			time.Sleep(20 * time.Millisecond)
		}
		_, _ = io.WriteString(pw, "chunk-after-prefill")
		_ = pw.Close()
	}()

	got, err := io.ReadAll(wd)
	if err != nil {
		t.Fatalf("stream with advancing compute ticks failed past horizon: %v", err)
	}
	if string(got) != "chunk-after-prefill" {
		t.Fatalf("got payload %q, want %q", string(got), "chunk-after-prefill")
	}
	if hb.Seq() < 3 {
		t.Fatalf("expected compute heartbeat sequence >= 3, got %d", hb.Seq())
	}
}

// fak-test:runtime fast est=1s
func TestAgentComputeProgressStallWatchdogZeroTicksFails(t *testing.T) {
	pr, pw := io.Pipe()
	t.Cleanup(func() { _ = pw.Close() })

	hb := NewComputeProgressHeartbeat()
	wd := NewComputeProgressWatchdog(pr, 60*time.Millisecond, 120*time.Millisecond, hb)
	defer func() { _ = wd.Close() }()

	buf := make([]byte, 32)
	_, err := wd.Read(buf)
	if !errors.Is(err, ErrUpstreamStalled) {
		t.Fatalf("expected ErrUpstreamStalled with zero compute ticks, got %v", err)
	}
	var stalled *UpstreamStalledError
	if !errors.As(err, &stalled) {
		t.Fatalf("expected *UpstreamStalledError, got %T (%v)", err, err)
	}
	if stalled.Kind != stallKindIdle {
		t.Fatalf("stalled.Kind = %q, want %q", stalled.Kind, stallKindIdle)
	}
	if stalled.Unwrap() != ErrUpstreamStalled {
		t.Fatalf("stalled.Unwrap() = %v, want %v", stalled.Unwrap(), ErrUpstreamStalled)
	}
	if !strings.Contains(stalled.Error(), "upstream stalled") {
		t.Fatalf("unexpected error string: %q", stalled.Error())
	}
}

// fak-test:runtime fast est=1s
func TestAgentComputeProgressStallWatchdogFreezeAfterHorizonFails(t *testing.T) {
	pr, pw := io.Pipe()
	t.Cleanup(func() { _ = pw.Close() })

	hb := NewComputeProgressHeartbeat()
	const idleWindow = 70 * time.Millisecond
	const progressWindow = 100 * time.Millisecond
	wd := NewComputeProgressWatchdog(pr, idleWindow, progressWindow, hb)
	defer func() { _ = wd.Close() }()

	stopTicks := make(chan struct{})
	go func() {
		deadline := time.Now().Add(180 * time.Millisecond) // past >2x idle horizon
		for time.Now().Before(deadline) {
			hb.Tick()
			time.Sleep(18 * time.Millisecond)
		}
		close(stopTicks)
	}()

	start := time.Now()
	buf := make([]byte, 32)
	_, err := wd.Read(buf)
	elapsed := time.Since(start)
	<-stopTicks

	if !errors.Is(err, ErrUpstreamStalled) {
		t.Fatalf("expected ErrUpstreamStalled after ticks freeze, got %v", err)
	}
	if elapsed < 180*time.Millisecond {
		t.Fatalf("watchdog tripped too early at %s while ticks were advancing", elapsed)
	}
}

// fak-test:runtime fast est=1s
func TestAgentComputeProgressStallWatchdogVocabularyAndContext(t *testing.T) {
	hb := NewComputeProgressHeartbeat()
	ctx := WithComputeProgressHeartbeat(context.Background(), hb)
	if got := computeProgressHeartbeatFromContext(ctx); got != hb {
		t.Fatalf("computeProgressHeartbeatFromContext mismatch")
	}
	if got := computeProgressHeartbeatFromContext(context.Background()); got != nil {
		t.Fatalf("expected nil heartbeat on bare context, got %v", got)
	}

	cases := []struct {
		kind string
		want string
	}{
		{"", "idle"},
		{stallKindNoProgress, "no content progress"},
		{stallKindMaxDuration, "max-duration"},
		{stallKindFirstToken, "first-token"},
	}
	for _, tc := range cases {
		e := &UpstreamStalledError{Idle: time.Second, Kind: tc.kind, Err: ErrUpstreamStalled}
		if !errors.Is(e, ErrUpstreamStalled) {
			t.Fatalf("kind %q lost ErrUpstreamStalled unwrap", tc.kind)
		}
		if !strings.Contains(e.Error(), tc.want) {
			t.Fatalf("kind %q Error() = %q missing %q", tc.kind, e.Error(), tc.want)
		}
	}
}
