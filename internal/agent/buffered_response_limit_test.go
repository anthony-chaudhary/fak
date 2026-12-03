package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type countedResponseBody struct {
	io.ReadCloser
	bytesRead     atomic.Int64
	closed        atomic.Bool
	contentLength int64
	onFirstRead   func()
	firstReadOnce sync.Once
}

func (b *countedResponseBody) Read(p []byte) (int, error) {
	n, err := b.ReadCloser.Read(p)
	b.bytesRead.Add(int64(n))
	if n > 0 && b.onFirstRead != nil {
		b.firstReadOnce.Do(b.onFirstRead)
	}
	return n, err
}

func (b *countedResponseBody) Close() error {
	b.closed.Store(true)
	return b.ReadCloser.Close()
}

type countingRoundTripper struct {
	base        http.RoundTripper
	onFirstRead func()
	mu          sync.Mutex
	legs        []*countedResponseBody
}

func (t *countingRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	base := t.base
	if base == nil {
		base = http.DefaultTransport
	}
	resp, err := base.RoundTrip(req)
	if err != nil || resp == nil || resp.Body == nil {
		return resp, err
	}
	leg := &countedResponseBody{
		ReadCloser:    resp.Body,
		contentLength: resp.ContentLength,
		onFirstRead:   t.onFirstRead,
	}
	resp.Body = leg
	t.mu.Lock()
	t.legs = append(t.legs, leg)
	t.mu.Unlock()
	return resp, nil
}

func (t *countingRoundTripper) snapshot() []*countedResponseBody {
	t.mu.Lock()
	defer t.mu.Unlock()
	out := make([]*countedResponseBody, len(t.legs))
	copy(out, t.legs)
	return out
}

func buildValidOpenAICompletionJSON(t *testing.T, content string) []byte {
	t.Helper()
	type msg struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	}
	type choice struct {
		Index        int    `json:"index"`
		Message      msg    `json:"message"`
		FinishReason string `json:"finish_reason"`
	}
	type envelope struct {
		ID      string   `json:"id"`
		Object  string   `json:"object"`
		Model   string   `json:"model"`
		Choices []choice `json:"choices"`
		Usage   Usage    `json:"usage"`
	}
	raw, err := json.Marshal(envelope{
		ID:     "chatcmpl-bound",
		Object: "chat.completion",
		Model:  "served-m",
		Choices: []choice{{
			Index:        0,
			Message:      msg{Role: RoleAssistant, Content: content},
			FinishReason: "stop",
		}},
		Usage: Usage{PromptTokens: 4, CompletionTokens: 3, TotalTokens: 7},
	})
	if err != nil {
		t.Fatalf("marshal completion fixture: %v", err)
	}
	return raw
}

func writeHTTPJSONResponse(w http.ResponseWriter, status int, payload []byte, chunked bool) {
	w.Header().Set("Content-Type", "application/json")
	if !chunked {
		w.Header().Set("Content-Length", strconv.Itoa(len(payload)))
		w.WriteHeader(status)
		_, _ = w.Write(payload)
		return
	}
	w.WriteHeader(status)
	flusher, _ := w.(http.Flusher)
	if flusher != nil {
		flusher.Flush()
	}
	mid := len(payload) / 2
	if mid > 0 {
		_, _ = w.Write(payload[:mid])
		if flusher != nil {
			flusher.Flush()
		}
	}
	_, _ = w.Write(payload[mid:])
	if flusher != nil {
		flusher.Flush()
	}
}

// fak-test:runtime fast est=1s
func TestHTTPPlannerBufferedResponseCeilingMatrix(t *testing.T) {
	t.Setenv("FAK_PLANNER_MAX_ATTEMPTS", "3")
	t.Setenv("FAK_PLANNER_RETRY_BUDGET", "0")

	belowPayload := buildValidOpenAICompletionJSON(t, "ok")
	exactPayload := buildValidOpenAICompletionJSON(t, "exact-limit-ok")
	limit := int64(len(exactPayload))
	plusOnePayload := buildValidOpenAICompletionJSON(t, "exact-limit-ok!")
	largePayload := buildValidOpenAICompletionJSON(t, "oversized-"+strings.Repeat("x", 64<<10))

	if int64(len(belowPayload)) >= limit {
		t.Fatalf("below fixture len = %d, want < %d", len(belowPayload), limit)
	}
	if int64(len(plusOnePayload)) != limit+1 {
		t.Fatalf("limit+1 fixture len = %d, want %d", len(plusOnePayload), limit+1)
	}
	if int64(len(largePayload)) <= limit+1024 {
		t.Fatalf("large fixture len = %d, want >> %d", len(largePayload), limit+1)
	}

	modes := []struct {
		name   string
		stream bool
	}{
		{name: "Complete", stream: false},
		{name: "CompleteStream_NonSSEFallback", stream: true},
	}
	deliveries := []struct {
		name    string
		chunked bool
	}{
		{name: "DeclaredContentLength", chunked: false},
		{name: "ChunkedNoContentLength", chunked: true},
	}
	cases := []struct {
		name        string
		payload     []byte
		wantContent string
		wantTooBig  bool
		wantRead    int64
	}{
		{
			name:        "BelowLimit",
			payload:     belowPayload,
			wantContent: "ok",
			wantTooBig:  false,
			wantRead:    int64(len(belowPayload)),
		},
		{
			name:        "ExactLimit",
			payload:     exactPayload,
			wantContent: "exact-limit-ok",
			wantTooBig:  false,
			wantRead:    limit,
		},
		{
			name:       "LimitPlusOne",
			payload:    plusOnePayload,
			wantTooBig: true,
			wantRead:   limit + 1,
		},
		{
			name:       "Oversized64KiB",
			payload:    largePayload,
			wantTooBig: true,
			wantRead:   limit + 1,
		},
	}

	for _, mode := range modes {
		for _, delivery := range deliveries {
			for _, tc := range cases {
				t.Run(mode.name+"/"+delivery.name+"/"+tc.name, func(t *testing.T) {
					var requests atomic.Int32
					var sawStreamField atomic.Bool
					srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						requests.Add(1)
						var reqBody struct {
							Stream bool `json:"stream"`
						}
						if err := json.NewDecoder(r.Body).Decode(&reqBody); err == nil {
							sawStreamField.Store(reqBody.Stream)
						}
						writeHTTPJSONResponse(w, http.StatusOK, tc.payload, delivery.chunked)
					}))
					t.Cleanup(srv.Close)

					ct := &countingRoundTripper{base: srv.Client().Transport}
					p := NewHTTPPlanner(srv.URL, "m", "test-key")
					p.MaxBufferedResponseBytes = limit
					p.IdenticalRetryLimit = 2
					p.Client = &http.Client{Transport: ct, Timeout: 5 * time.Second}

					ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
					defer cancel()

					var sinkFragments []string
					var comp *Completion
					var err error
					if mode.stream {
						comp, err = p.CompleteStream(ctx, func(frag string) error {
							sinkFragments = append(sinkFragments, frag)
							return nil
						}, []Message{{Role: RoleUser, Content: "hello"}}, nil)
						if !sawStreamField.Load() {
							t.Fatal("CompleteStream request did not set stream:true")
						}
					} else {
						comp, err = p.Complete(ctx, []Message{{Role: RoleUser, Content: "hello"}}, nil)
					}

					if gotReq := requests.Load(); gotReq != 1 {
						t.Fatalf("upstream requests = %d, want 1 (no automatic replay)", gotReq)
					}
					legs := ct.snapshot()
					if len(legs) != 1 {
						t.Fatalf("transport legs = %d, want 1", len(legs))
					}
					leg := legs[0]
					if delivery.chunked && leg.contentLength != -1 {
						t.Fatalf("chunked response had ContentLength = %d, want -1", leg.contentLength)
					}
					if !delivery.chunked && leg.contentLength != int64(len(tc.payload)) {
						t.Fatalf("declared response had ContentLength = %d, want %d", leg.contentLength, len(tc.payload))
					}
					if !leg.closed.Load() {
						t.Fatal("response body was not closed")
					}
					if gotRead := leg.bytesRead.Load(); gotRead != tc.wantRead {
						t.Fatalf("application bytes read = %d, want %d", gotRead, tc.wantRead)
					}

					if tc.wantTooBig {
						if comp != nil {
							t.Fatalf("oversized response returned non-nil Completion: %+v", comp)
						}
						if len(sinkFragments) != 0 {
							t.Fatalf("oversized response emitted sink fragments: %q", sinkFragments)
						}
						var tooLarge *UpstreamResponseTooLargeError
						if !errors.As(err, &tooLarge) {
							t.Fatalf("err = %T (%v), want *UpstreamResponseTooLargeError", err, err)
						}
						if !errors.Is(err, ErrUpstreamResponseTooLarge) {
							t.Fatalf("errors.Is(err, ErrUpstreamResponseTooLarge) = false for %v", err)
						}
						if tooLarge.Limit != limit {
							t.Fatalf("tooLarge.Limit = %d, want %d", tooLarge.Limit, limit)
						}
						if tooLarge.Status != http.StatusOK {
							t.Fatalf("tooLarge.Status = %d, want %d", tooLarge.Status, http.StatusOK)
						}
						return
					}

					if err != nil {
						t.Fatalf("unexpected error: %v", err)
					}
					if comp == nil {
						t.Fatal("nil Completion on valid below/exact-limit response")
					}
					if comp.Message.Content != tc.wantContent {
						t.Fatalf("content = %q, want %q", comp.Message.Content, tc.wantContent)
					}
					if comp.FinishReason != "stop" || comp.Model != "served-m" || comp.Usage.TotalTokens != 7 {
						t.Fatalf("completion metadata drifted: %+v", comp)
					}
					if mode.stream {
						if len(sinkFragments) != 1 || sinkFragments[0] != tc.wantContent {
							t.Fatalf("sink fragments = %q, want [%q]", sinkFragments, tc.wantContent)
						}
					}
				})
			}
		}
	}
}

// fak-test:runtime fast est=1s
func TestHTTPPlannerDefaultBufferedResponseCeilingEnforced(t *testing.T) {
	t.Setenv("FAK_PLANNER_MAX_ATTEMPTS", "2")
	t.Setenv("FAK_PLANNER_RETRY_BUDGET", "0")

	for _, stream := range []bool{false, true} {
		name := "Complete"
		if stream {
			name = "CompleteStream_NonSSEFallback"
		}
		t.Run(name, func(t *testing.T) {
			var requests atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				requests.Add(1)
				_, _ = io.Copy(io.Discard, r.Body)
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusOK)
				prefix := []byte(`{"id":"big","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"`)
				_, _ = w.Write(prefix)
				chunk := bytes.Repeat([]byte("a"), 64<<10)
				remaining := int(DefaultMaxBufferedResponseBytes) + 4096 - len(prefix)
				for remaining > 0 {
					n := len(chunk)
					if n > remaining {
						n = remaining
					}
					if _, werr := w.Write(chunk[:n]); werr != nil {
						return
					}
					remaining -= n
				}
			}))
			t.Cleanup(srv.Close)

			ct := &countingRoundTripper{base: srv.Client().Transport}
			p := NewHTTPPlanner(srv.URL, "m", "")
			p.Client = &http.Client{Transport: ct, Timeout: 10 * time.Second}

			var sinkCalled bool
			var comp *Completion
			var err error
			if stream {
				comp, err = p.CompleteStream(context.Background(), func(string) error {
					sinkCalled = true
					return nil
				}, []Message{{Role: RoleUser, Content: "hi"}}, nil)
			} else {
				comp, err = p.Complete(context.Background(), []Message{{Role: RoleUser, Content: "hi"}}, nil)
			}

			if comp != nil || sinkCalled {
				t.Fatalf("default ceiling did not refuse oversized body: comp=%+v sinkCalled=%v", comp, sinkCalled)
			}
			var tooLarge *UpstreamResponseTooLargeError
			if !errors.As(err, &tooLarge) || tooLarge.Limit != DefaultMaxBufferedResponseBytes {
				t.Fatalf("err = %T (%v), want *UpstreamResponseTooLargeError with Limit=%d", err, err, DefaultMaxBufferedResponseBytes)
			}
			if requests.Load() != 1 {
				t.Fatalf("requests = %d, want 1", requests.Load())
			}
			legs := ct.snapshot()
			if len(legs) != 1 || !legs[0].closed.Load() {
				t.Fatalf("legs = %d, closed = %v, want 1 closed leg", len(legs), len(legs) == 1 && legs[0].closed.Load())
			}
			if got := legs[0].bytesRead.Load(); got != DefaultMaxBufferedResponseBytes+1 {
				t.Fatalf("bytesRead = %d, want %d", got, DefaultMaxBufferedResponseBytes+1)
			}
		})
	}
}

// fak-test:runtime fast est=1s
func TestHTTPPlannerBufferedResponsePreservesStatusRetryAndCancellation(t *testing.T) {
	t.Run("Non200ContextOverflowClassificationAndOversizedErrorBody", func(t *testing.T) {
		t.Setenv("FAK_PLANNER_MAX_ATTEMPTS", "1")
		t.Setenv("FAK_PLANNER_RETRY_BUDGET", "0")

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Header.Get("X-Case") == "overflow400" {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusBadRequest)
				_, _ = io.WriteString(w, `{"error":{"type":"invalid_request_error","code":"context_length_exceeded","message":"maximum context length exceeded"}}`)
				return
			}
			w.Header().Set("Content-Type", "text/html")
			w.WriteHeader(http.StatusBadGateway)
			_, _ = w.Write(bytes.Repeat([]byte("gateway-error-"), 4096))
		}))
		t.Cleanup(srv.Close)

		for _, stream := range []bool{false, true} {
			ct := &countingRoundTripper{base: srv.Client().Transport}
			p := NewHTTPPlanner(srv.URL, "m", "")
			p.LocalFitDisabled = true
			p.MaxBufferedResponseBytes = 512
			p.Client = &http.Client{Transport: ct, Timeout: 5 * time.Second}

			p.ExtraHeaders = map[string]string{"X-Case": "overflow400"}
			var err error
			if stream {
				_, err = p.CompleteStream(context.Background(), nil, []Message{{Role: RoleUser, Content: "hi"}}, nil)
			} else {
				_, err = p.Complete(context.Background(), []Message{{Role: RoleUser, Content: "hi"}}, nil)
			}
			if !errors.Is(err, ErrContextOverflow) {
				t.Fatalf("stream=%v 400 context overflow err = %v, want ErrContextOverflow", stream, err)
			}
			var se *UpstreamStatusError
			if !errors.As(err, &se) || se.Status != http.StatusBadRequest {
				t.Fatalf("stream=%v err = %v, want *UpstreamStatusError status 400", stream, err)
			}

			p.ExtraHeaders = map[string]string{"X-Case": "huge502"}
			if stream {
				_, err = p.CompleteStream(context.Background(), nil, []Message{{Role: RoleUser, Content: "hi"}}, nil)
			} else {
				_, err = p.Complete(context.Background(), []Message{{Role: RoleUser, Content: "hi"}}, nil)
			}
			if errors.Is(err, ErrUpstreamResponseTooLarge) {
				t.Fatalf("stream=%v non-200 oversized body lost status attribution: %v", stream, err)
			}
			if !errors.As(err, &se) || se.Status != http.StatusBadGateway {
				t.Fatalf("stream=%v err = %v, want *UpstreamStatusError status 502", stream, err)
			}

			legs := ct.snapshot()
			if len(legs) != 2 || !legs[0].closed.Load() || !legs[1].closed.Load() {
				t.Fatalf("stream=%v legs = %d, want 2 closed legs", stream, len(legs))
			}
			if got := legs[1].bytesRead.Load(); got > p.MaxBufferedResponseBytes {
				t.Fatalf("stream=%v rejected-body bytesRead = %d, want <= %d", stream, got, p.MaxBufferedResponseBytes)
			}
		}
	})

	t.Run("Retryable429RecoversToValidBuffered200", func(t *testing.T) {
		t.Setenv("FAK_PLANNER_MAX_ATTEMPTS", "2")
		t.Setenv("FAK_PLANNER_RETRY_BUDGET", "0")

		good := buildValidOpenAICompletionJSON(t, "recovered-after-429")
		for _, stream := range []bool{false, true} {
			var attempts atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				if attempts.Add(1) == 1 {
					w.Header().Set("Retry-After", "0")
					w.WriteHeader(http.StatusTooManyRequests)
					_, _ = io.WriteString(w, `{"error":{"message":"rate limited"}}`)
					return
				}
				writeHTTPJSONResponse(w, http.StatusOK, good, true)
			}))
			t.Cleanup(srv.Close)

			ct := &countingRoundTripper{base: srv.Client().Transport}
			p := NewHTTPPlanner(srv.URL, "m", "")
			p.MaxBufferedResponseBytes = int64(len(good))
			p.Client = &http.Client{Transport: ct, Timeout: 5 * time.Second}

			var comp *Completion
			var err error
			if stream {
				comp, err = p.CompleteStream(context.Background(), nil, []Message{{Role: RoleUser, Content: "hi"}}, nil)
			} else {
				comp, err = p.Complete(context.Background(), []Message{{Role: RoleUser, Content: "hi"}}, nil)
			}
			if err != nil || comp == nil || comp.Message.Content != "recovered-after-429" {
				t.Fatalf("stream=%v comp=%+v err=%v, want recovered-after-429", stream, comp, err)
			}
			if attempts.Load() != 2 {
				t.Fatalf("stream=%v attempts = %d, want 2", stream, attempts.Load())
			}
		}
	})

	t.Run("CallerCancellationMidBodyPreservedWithoutRetry", func(t *testing.T) {
		t.Setenv("FAK_PLANNER_MAX_ATTEMPTS", "3")
		t.Setenv("FAK_PLANNER_RETRY_BUDGET", "0")

		for _, stream := range []bool{false, true} {
			var attempts atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				attempts.Add(1)
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusOK)
				_, _ = io.WriteString(w, `{"id":"slow","choices":[`)
				if f, ok := w.(http.Flusher); ok {
					f.Flush()
				}
				<-r.Context().Done()
			}))
			t.Cleanup(srv.Close)

			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			ct := &countingRoundTripper{
				base:        srv.Client().Transport,
				onFirstRead: cancel,
			}
			p := NewHTTPPlanner(srv.URL, "m", "")
			p.MaxBufferedResponseBytes = 1024
			p.Client = &http.Client{Transport: ct, Timeout: 5 * time.Second}

			var sinkCalled bool
			var comp *Completion
			var err error
			if stream {
				comp, err = p.CompleteStream(ctx, func(string) error {
					sinkCalled = true
					return nil
				}, []Message{{Role: RoleUser, Content: "hi"}}, nil)
			} else {
				comp, err = p.Complete(ctx, []Message{{Role: RoleUser, Content: "hi"}}, nil)
			}
			if comp != nil || sinkCalled {
				t.Fatalf("stream=%v cancelled call produced comp=%+v sinkCalled=%v", stream, comp, sinkCalled)
			}
			if !errors.Is(err, context.Canceled) {
				t.Fatalf("stream=%v err = %v, want context.Canceled", stream, err)
			}
			if attempts.Load() != 1 {
				t.Fatalf("stream=%v attempts = %d, want 1 on caller cancel", stream, attempts.Load())
			}
			legs := ct.snapshot()
			if len(legs) != 1 || !legs[0].closed.Load() {
				t.Fatalf("stream=%v body not closed on cancel", stream)
			}
		}
	})

	t.Run("InfraRepromptTreatsOversizedResponseAsTerminal", func(t *testing.T) {
		p := &infraRepromptPlanner{script: []infraStep{
			{err: &UpstreamResponseTooLargeError{Provider: ProviderOpenAI, Status: http.StatusOK, Limit: 1024}},
			infraFinal("should not run"),
		}}
		m, err := RunArm(context.Background(), p, "task", false, 5, nil, WithInfraRepromptBudget(3))
		if !errors.Is(err, ErrUpstreamResponseTooLarge) {
			t.Fatalf("RunArm err = %v, want ErrUpstreamResponseTooLarge", err)
		}
		if p.calls != 1 || m.InfraReprompts != 0 {
			t.Fatalf("oversized response re-prompted: calls=%d reprompts=%d", p.calls, m.InfraReprompts)
		}
	})
}

// fak-test:runtime fast est=1s
func TestReadBufferedResponseBodyHelperSupplement(t *testing.T) {
	var nilPlanner *HTTPPlanner
	if got := nilPlanner.maxBufferedResponseBytes(); got != DefaultMaxBufferedResponseBytes {
		t.Fatalf("nil planner ceiling = %d, want %d", got, DefaultMaxBufferedResponseBytes)
	}
	negPlanner := &HTTPPlanner{MaxBufferedResponseBytes: -10}
	if got := negPlanner.maxBufferedResponseBytes(); got != DefaultMaxBufferedResponseBytes {
		t.Fatalf("negative planner ceiling = %d, want %d", got, DefaultMaxBufferedResponseBytes)
	}
	raw, err := readBufferedResponseBody(strings.NewReader(`{"ok":true}`), math.MaxInt64, ProviderOpenAI, http.StatusOK)
	if err != nil || string(raw) != `{"ok":true}` {
		t.Fatalf("MaxInt64 read = (%q, %v), want ok payload", raw, err)
	}
}
