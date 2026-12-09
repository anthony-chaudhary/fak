package harnessweb

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strconv"
	"sync"
	"testing"
	"time"
)

func TestGatewaySessionSourceLivePollingAndProjection(t *testing.T) {
	var mu sync.Mutex
	sessions := []gatewaySessionSnapshot{
		{TraceID: "sess-alpha", Run: "running", TokensUsed: 120, Rev: 1},
	}
	var events []gatewaySessionChangeEvent
	var controls []string

	gw := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/v1/fak/sessions":
			_ = json.NewEncoder(w).Encode(gatewaySessionListPayload{Sessions: sessions, Count: len(sessions)})
		case r.Method == http.MethodGet && r.URL.Path == "/v1/fak/session/changes":
			since, _ := strconv.ParseUint(r.URL.Query().Get("since"), 10, 64)
			var out []gatewaySessionChangeEvent
			cursor := since
			for _, ev := range events {
				if ev.Seq > since {
					out = append(out, ev)
				}
				if ev.Seq > cursor {
					cursor = ev.Seq
				}
			}
			_ = json.NewEncoder(w).Encode(gatewaySessionChangesPayload{Events: out, Cursor: cursor})
		case r.Method == http.MethodPost && r.URL.Path == "/v1/fak/session/sess-alpha/pause":
			controls = append(controls, "pause")
			st := gatewaySessionSnapshot{TraceID: "sess-alpha", Run: "paused", Reason: "operator pause", Rev: 3}
			_ = json.NewEncoder(w).Encode(st)
		case r.Method == http.MethodPost && r.URL.Path == "/v1/fak/session/sess-alpha/resume":
			controls = append(controls, "resume")
			st := gatewaySessionSnapshot{TraceID: "sess-alpha", Run: "running", Rev: 4}
			_ = json.NewEncoder(w).Encode(st)
		case r.Method == http.MethodPost && r.URL.Path == "/v1/fak/session/sess-alpha/stop":
			controls = append(controls, "stop")
			st := gatewaySessionSnapshot{TraceID: "sess-alpha", Run: "stopped", Reason: "done", Rev: 5}
			_ = json.NewEncoder(w).Encode(st)
		default:
			http.NotFound(w, r)
		}
	}))
	defer gw.Close()

	src := NewGatewaySessionSource(gw.URL, WithGatewayHTTPClient(gw.Client()), WithGatewayMaxSessions(16))
	ctx := context.Background()

	cards, err := src.Sessions(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if len(cards) != 1 || cards[0].ID != "sess-alpha" || cards[0].State != sessionWorking || cards[0].ExecutionEpoch != 1 {
		t.Fatalf("initial cards = %+v", cards)
	}
	if cards[0].Usage == nil || cards[0].Usage.OutputTokens != 120 {
		t.Fatalf("usage = %+v", cards[0].Usage)
	}
	if !cards[0].Capabilities["interrupt"].Enabled || cards[0].Capabilities["resume"].Enabled {
		t.Fatalf("capabilities = %+v", cards[0].Capabilities)
	}

	mu.Lock()
	events = append(events,
		gatewaySessionChangeEvent{Seq: 1, gatewaySessionSnapshot: gatewaySessionSnapshot{TraceID: "sess-alpha", Run: "paused", Reason: "waiting", Rev: 2}},
		gatewaySessionChangeEvent{Seq: 2, gatewaySessionSnapshot: gatewaySessionSnapshot{TraceID: "sess-beta", Run: "running", Rev: 1}},
	)
	mu.Unlock()

	changed, err := src.PollOnce(ctx)
	if err != nil || !changed || src.Cursor() != 2 {
		t.Fatalf("poll delta changed=%v err=%v cursor=%d", changed, err, src.Cursor())
	}
	cards, err = src.Sessions(ctx)
	if err != nil || len(cards) != 2 {
		t.Fatalf("after delta cards=%+v err=%v", cards, err)
	}
	if cards[0].ID != "sess-alpha" || cards[0].State != sessionAwaitingInput || cards[0].PendingInteraction != "waiting" || cards[0].ExecutionEpoch != 2 {
		t.Fatalf("updated alpha card = %+v", cards[0])
	}
	if cards[1].ID != "sess-beta" || cards[1].State != sessionWorking {
		t.Fatalf("new beta card = %+v", cards[1])
	}

	if err := src.Control(ctx, SessionControlRequest{SessionID: "sess-alpha", Action: "interrupt"}); err != nil {
		t.Fatalf("control interrupt: %v", err)
	}
	if err := src.ResolveApproval(ctx, SessionApprovalRequest{SessionID: "sess-alpha", Resolution: "accept"}); err != nil {
		t.Fatalf("resolve accept: %v", err)
	}
	if err := src.Control(ctx, SessionControlRequest{SessionID: "sess-alpha", Action: "cancel"}); err != nil {
		t.Fatalf("control cancel: %v", err)
	}
	if err := src.Control(ctx, SessionControlRequest{SessionID: "sess-alpha", Action: "archive"}); err != nil {
		t.Fatalf("control archive: %v", err)
	}
	if src.SnapshotCount() != 1 {
		t.Fatalf("snapshot count after archive = %d, want 1", src.SnapshotCount())
	}

	mu.Lock()
	gotControls := append([]string(nil), controls...)
	mu.Unlock()
	if len(gotControls) != 3 || gotControls[0] != "pause" || gotControls[1] != "resume" || gotControls[2] != "stop" {
		t.Fatalf("controls = %v", gotControls)
	}
}

func TestGatewaySessionSourceBoundedSnapshotMap(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	gw := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/v1/fak/sessions":
			_ = json.NewEncoder(w).Encode(gatewaySessionListPayload{
				Sessions: []gatewaySessionSnapshot{
					{TraceID: "s1", Run: "stopped", Rev: 1},
					{TraceID: "s2", Run: "running", Rev: 1},
				},
				Count: 2,
			})
		case "/v1/fak/session/changes":
			_ = json.NewEncoder(w).Encode(gatewaySessionChangesPayload{
				Events: []gatewaySessionChangeEvent{
					{Seq: 1, gatewaySessionSnapshot: gatewaySessionSnapshot{TraceID: "s3", Run: "running", Rev: 1}},
				},
				Cursor: 1,
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer gw.Close()

	src := NewGatewaySessionSource(gw.URL, WithGatewayHTTPClient(gw.Client()), WithGatewayMaxSessions(2))
	src.now = func() time.Time {
		now = now.Add(time.Second)
		return now
	}
	if _, err := src.PollOnce(context.Background()); err != nil {
		t.Fatal(err)
	}
	if src.SnapshotCount() != 2 {
		t.Fatalf("snapshot count = %d, want 2", src.SnapshotCount())
	}
	cards, err := src.Sessions(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range cards {
		if c.ID == "s1" {
			t.Fatalf("expected terminal s1 to be evicted first, got %+v", cards)
		}
	}
}

func TestGatewaySessionSourceOfflineFallbackAndWebAPI(t *testing.T) {
	offline := NewGatewaySessionSource(
		"http://127.0.0.1:1",
		WithGatewayHTTPClient(&http.Client{Timeout: 100 * time.Millisecond}),
		WithGatewayOfflineFallback(true),
	)
	cards, err := offline.Sessions(context.Background())
	if err != nil || len(cards) != 0 {
		t.Fatalf("offline fallback cards=%+v err=%v", cards, err)
	}

	strict := NewGatewaySessionSource(
		"http://127.0.0.1:1",
		WithGatewayHTTPClient(&http.Client{Timeout: 100 * time.Millisecond}),
		WithGatewayOfflineFallback(false),
	)
	if _, err := strict.Sessions(context.Background()); err == nil {
		t.Fatal("expected error for unreachable strict gateway source")
	}

	gw := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/v1/fak/sessions":
			_ = json.NewEncoder(w).Encode(gatewaySessionListPayload{
				Sessions: []gatewaySessionSnapshot{{TraceID: "web-live-1", Run: "running", Rev: 1}},
				Count:    1,
			})
		case "/v1/fak/session/changes":
			_ = json.NewEncoder(w).Encode(gatewaySessionChangesPayload{Cursor: 0})
		default:
			http.NotFound(w, r)
		}
	}))
	defer gw.Close()

	src := NewGatewaySessionSource(gw.URL, WithGatewayHTTPClient(gw.Client()))
	ts := httptest.NewServer(handlerWithSessionSource(newStore(), nil, nil, src))
	defer ts.Close()

	resp, err := ts.Client().Get(ts.URL + "/api/sessions")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /api/sessions status = %d", resp.StatusCode)
	}
	var payload struct {
		Sessions []SessionCard `json:"sessions"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		t.Fatal(err)
	}
	if len(payload.Sessions) != 1 || payload.Sessions[0].ID != "web-live-1" {
		t.Fatalf("sessions payload = %+v", payload.Sessions)
	}
}
