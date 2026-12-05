package gateway

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

type bug85BlockingPlanner struct {
	entered  chan struct{}
	release  chan struct{}
	finished atomic.Bool
}

func (p *bug85BlockingPlanner) Model() string { return "bug85-model" }

func (p *bug85BlockingPlanner) Complete(ctx context.Context, _ []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	close(p.entered)
	<-ctx.Done()
	<-p.release
	p.finished.Store(true)
	return nil, ctx.Err()
}

type bug85SSEWriter struct {
	hdr        http.Header
	failOnPing bool
	pingHit    chan struct{}
	pingOnce   sync.Once
}

func (w *bug85SSEWriter) Header() http.Header {
	if w.hdr == nil {
		w.hdr = make(http.Header)
	}
	return w.hdr
}

func (w *bug85SSEWriter) WriteHeader(int) {}

func (w *bug85SSEWriter) Flush() {}

func (w *bug85SSEWriter) Write(p []byte) (int, error) {
	if w.failOnPing && strings.Contains(string(p), "event: ping") {
		w.pingOnce.Do(func() { close(w.pingHit) })
		return 0, errors.New("broken pipe")
	}
	return len(p), nil
}

func TestHotPathNext100Bug85_StreamAnthropicPendingJoinsTurnOnDisconnect(t *testing.T) {
	for _, mode := range []string{"client_cancel", "ping_write_error"} {
		t.Run(mode, func(t *testing.T) {
			srv := newTestServer(t)
			synctest.Test(t, func(t *testing.T) {
				planner := &bug85BlockingPlanner{
					entered: make(chan struct{}),
					release: make(chan struct{}),
				}
				var releaseOnce sync.Once
				release := func() {
					releaseOnce.Do(func() { close(planner.release) })
				}
				defer release()

				srv.planner = planner
				ctx, cancel := context.WithCancel(context.Background())
				defer cancel()
				req := httptest.NewRequest(http.MethodPost, "/v1/messages", nil).WithContext(ctx)
				parsed := &agent.AnthropicMessagesRequest{
					Model:    "bug85-model",
					Stream:   true,
					Messages: []agent.Message{{Role: agent.RoleUser, Content: "hi"}},
				}
				w := &bug85SSEWriter{
					failOnPing: mode == "ping_write_error",
					pingHit:    make(chan struct{}),
				}
				returned := make(chan struct{})
				go func() {
					defer close(returned)
					srv.streamAnthropicPending(w, req, parsed, "trace-bug85-"+mode, servedSessionTurn{}, "", "", false, false, harnessCoherenceInputs{})
				}()

				<-planner.entered
				if mode == "client_cancel" {
					cancel()
				} else {
					<-w.pingHit
				}
				synctest.Wait()

				select {
				case <-returned:
					t.Fatal("streamAnthropicPending returned before completeAnthropicTurn finished")
				default:
				}
				if planner.finished.Load() {
					t.Fatal("planner finished before release")
				}

				release()
				<-returned
				if !planner.finished.Load() {
					t.Fatal("completeAnthropicTurn did not finish before streamAnthropicPending returned")
				}
			})
		})
	}
}

type bug86ChunkBody struct {
	reqCtx      context.Context
	chunk       string
	readCount   int
	onSecondCtx func(error)
}

func (b *bug86ChunkBody) Read(p []byte) (int, error) {
	b.readCount++
	if b.readCount == 1 {
		n := copy(p, b.chunk)
		b.chunk = b.chunk[n:]
		if len(b.chunk) > 0 {
			b.readCount = 0
		}
		return n, nil
	}
	if b.onSecondCtx != nil {
		b.onSecondCtx(b.reqCtx.Err())
	}
	if err := b.reqCtx.Err(); err != nil {
		return 0, err
	}
	return 0, io.EOF
}

func (b *bug86ChunkBody) Close() error { return nil }

func TestHotPathNext100Bug86_WarmContinueUsesWriteCtxOnDownstreamWriteFailure(t *testing.T) {
	t.Setenv("FAK_WARM_CONTINUE", "1")
	t.Setenv("FAK_PLANNER_MAX_ATTEMPTS", "1")
	t.Setenv("FAK_STREAM_HEARTBEAT_S", "")
	t.Setenv("FAK_STREAM_CHECKPOINT_DIR", "")
	t.Setenv("FAK_STREAM_INCIDENT_DIR", "")

	for _, tc := range []struct {
		name      string
		failAfter int
		wantCalls int32
	}{
		{name: "fail_during_continuation", failAfter: 4, wantCalls: 2},
		{name: "fail_during_close_block", failAfter: 3, wantCalls: 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := newTestServer(t)
			var calls atomic.Int32
			var contCtxCanceled atomic.Bool

			hp := agent.NewHTTPPlanner("http://warm.invalid", "claude-test", "")
			hp.Provider = agent.ProviderAnthropic
			hp.Client = &http.Client{
				Transport: warmCancelRoundTripper(func(r *http.Request) (*http.Response, error) {
					n := calls.Add(1)
					hdr := make(http.Header)
					hdr.Set("Content-Type", "text/event-stream")
					if n == 1 {
						return &http.Response{
							StatusCode: http.StatusOK,
							Header:     hdr,
							Body: &bug86ChunkBody{
								reqCtx: r.Context(),
								chunk:  warmContinueDeadFrames,
							},
							Request: r,
						}, nil
					}
					contFrames := "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_wc2\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-test\",\"content\":[],\"stop_reason\":null,\"usage\":{\"input_tokens\":14,\"output_tokens\":0}}}\n\n" +
						"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n"
					return &http.Response{
						StatusCode: http.StatusOK,
						Header:     hdr,
						Body: &bug86ChunkBody{
							reqCtx: r.Context(),
							chunk:  contFrames,
							onSecondCtx: func(err error) {
								if errors.Is(err, context.Canceled) {
									contCtxCanceled.Store(true)
								}
							},
						},
						Request: r,
					}, nil
				}),
			}
			srv.planner = hp

			reqBody := warmContinueInbound()
			r := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(string(reqBody)))
			w := &failingSSEWriter{failAfter: tc.failAfter}
			parsed := &agent.AnthropicMessagesRequest{
				Model:  "claude-test",
				Stream: true,
				Raw:    reqBody,
			}

			handled := srv.streamAnthropicPassthroughLive(w, r, parsed, "trace-bug86-"+tc.name, servedSessionTurn{}, "", "", false, false, harnessCoherenceInputs{})
			if !handled {
				t.Fatal("streamAnthropicPassthroughLive returned false, want true")
			}
			if got := calls.Load(); got != tc.wantCalls {
				t.Fatalf("upstream calls = %d, want %d", got, tc.wantCalls)
			}
			if tc.name == "fail_during_continuation" && !contCtxCanceled.Load() {
				t.Fatal("downstream write error during continuation did not cancel upstream StreamAnthropicRaw context")
			}
		})
	}
}

func TestHotPathNext100Bug87_WorkerResidencyDoesNotLeakTiers(t *testing.T) {
	t.Run("admit_lru_eviction", func(t *testing.T) {
		idx := NewPrefixResidencyIndex(2)
		for i := 0; i < 100; i++ {
			idx.ObserveTier("w1", []string{fmt.Sprintf("prefix-%d", i)}, TierDevice)
		}
		idx.mu.Lock()
		w := idx.workers["w1"]
		heldLen := len(w.held)
		orderLen := len(w.order)
		tiersLen := len(w.tiers)
		idx.mu.Unlock()
		if heldLen != 2 || orderLen != 2 {
			t.Fatalf("held=%d order=%d, want 2", heldLen, orderLen)
		}
		if tiersLen != 2 {
			t.Fatalf("tiers len = %d, want 2 after LRU eviction", tiersLen)
		}
	})

	t.Run("dropContaining", func(t *testing.T) {
		idx := NewPrefixResidencyIndex(8)
		idx.ObserveTier("w1", []string{"h1", "h2"}, TierHost)
		idx.ObserveTier("w1", []string{"h3", "h4"}, TierDevice)
		dropped := idx.IngestExternalKVCacheEvents(ExternalKVCacheEventBatch{
			Worker: "w1",
			Events: []ExternalKVCacheEvent{{Type: "BlockRemoved", BlockHashes: []string{"h1"}}},
		})
		if dropped != 1 {
			t.Fatalf("dropped = %d, want 1", dropped)
		}
		idx.mu.Lock()
		w := idx.workers["w1"]
		heldLen := len(w.held)
		tiersLen := len(w.tiers)
		idx.mu.Unlock()
		if heldLen != 1 {
			t.Fatalf("held len = %d, want 1", heldLen)
		}
		if tiersLen != 1 {
			t.Fatalf("tiers len = %d, want 1 after dropContaining", tiersLen)
		}
	})

	t.Run("clear", func(t *testing.T) {
		idx := NewPrefixResidencyIndex(8)
		idx.ObserveTier("w1", []string{"a"}, TierDevice)
		idx.ObserveTier("w1", []string{"b"}, TierHost)
		cleared := idx.IngestExternalKVCacheEvents(ExternalKVCacheEventBatch{
			Worker: "w1",
			Events: []ExternalKVCacheEvent{{Type: "AllBlocksCleared"}},
		})
		if cleared != 2 {
			t.Fatalf("cleared = %d, want 2", cleared)
		}
		idx.mu.Lock()
		w := idx.workers["w1"]
		heldLen := len(w.held)
		tiersLen := len(w.tiers)
		idx.mu.Unlock()
		if heldLen != 0 {
			t.Fatalf("held len = %d, want 0", heldLen)
		}
		if tiersLen != 0 {
			t.Fatalf("tiers len = %d, want 0 after clear", tiersLen)
		}
	})
}
