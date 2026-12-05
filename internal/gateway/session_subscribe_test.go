package gateway

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestSessionSubscribeReconnectResumesCursor(t *testing.T) {
	s := &Server{sessionFeed: newSessionFeed(0)}
	s.logf = func(string, ...any) {} // the control success path logs; a bare test Server has no sink
	var controlled struct {
		trace, verb string
	}
	s.controlSession = func(_ context.Context, trace, verb string, req SessionControlRequest) (SessionState, bool, error) {
		controlled.trace, controlled.verb = trace, verb
		return SessionState{TraceID: trace, Run: "running", Priority: *req.Priority, Rev: 6}, true, nil
	}

	s.PublishSessionRevision(SessionState{TraceID: "gw-1", Run: "running", Rev: 1})
	s.PublishSessionRevision(SessionState{TraceID: "gw-2", Run: "running", Rev: 1})
	s.PublishSessionRevision(SessionState{TraceID: "gw-1", Run: "throttled", Rev: 2})

	subscribe := func(target string) SessionSubscribeResponse {
		t.Helper()
		rr := httptest.NewRecorder()
		s.handleFakSession(rr, httptest.NewRequest(http.MethodGet, target, nil))
		if rr.Code != http.StatusOK {
			t.Fatalf("GET %s status = %d, want 200 (body %s)", target, rr.Code, rr.Body.String())
		}
		var got SessionSubscribeResponse
		if err := json.Unmarshal(rr.Body.Bytes(), &got); err != nil {
			t.Fatalf("decode: %v", err)
		}
		return got
	}

	first := subscribe("/v1/fak/session/gw-1/subscribe")
	if len(first.Events) != 2 || first.TraceID != "gw-1" || !first.Complete {
		t.Fatalf("first attach = %+v; want 2 gw-1 events, complete", first)
	}
	if first.Events[0].Rev != 1 || first.Events[1].Rev != 2 {
		t.Fatalf("first attach revs = %d,%d; want 1,2", first.Events[0].Rev, first.Events[1].Rev)
	}
	if first.Cursor != 3 {
		t.Fatalf("first cursor = %d, want 3", first.Cursor)
	}

	s.PublishSessionRevision(SessionState{TraceID: "gw-1", Run: "running", Rev: 3})
	s.PublishSessionRevision(SessionState{TraceID: "gw-2", Run: "paused", Rev: 2})
	s.PublishSessionRevision(SessionState{TraceID: "gw-1", Run: "paused", Rev: 4})

	second := subscribe("/v1/fak/session/gw-1/subscribe?since=3")
	if len(second.Events) != 2 || !second.Complete {
		t.Fatalf("re-attach = %+v; want 2 new gw-1 events, complete", second)
	}
	if second.Events[0].Rev != 3 || second.Events[1].Rev != 4 {
		t.Fatalf("re-attach revs = %d,%d; want 3,4", second.Events[0].Rev, second.Events[1].Rev)
	}

	seen := map[uint64]bool{}
	for _, ev := range append(first.Events, second.Events...) {
		if seen[ev.Rev] {
			t.Fatalf("revision %d delivered twice across the reconnect", ev.Rev)
		}
		seen[ev.Rev] = true
	}
	for rev := uint64(1); rev <= 4; rev++ {
		if !seen[rev] {
			t.Fatalf("revision %d lost across the reconnect", rev)
		}
	}

	rr := httptest.NewRecorder()
	s.handleFakSession(rr, httptest.NewRequest(http.MethodPost, "/v1/fak/session/gw-1/priority", strings.NewReader(`{"priority":5}`)))
	if rr.Code != http.StatusOK {
		t.Fatalf("post-re-attach control status = %d, want 200 (body %s)", rr.Code, rr.Body.String())
	}
	if controlled.trace != "gw-1" || controlled.verb != "priority" {
		t.Fatalf("control landed on %s/%s, want gw-1/priority", controlled.trace, controlled.verb)
	}
}

func TestSessionSubscribeLapsedCursorReadsIncomplete(t *testing.T) {
	s := &Server{sessionFeed: newSessionFeed(2)}                                    // tiny ring: trims fast
	s.PublishSessionRevision(SessionState{TraceID: "gw-1", Run: "running", Rev: 1}) // seq 1
	s.PublishSessionRevision(SessionState{TraceID: "gw-1", Run: "paused", Rev: 2})  // seq 2
	s.PublishSessionRevision(SessionState{TraceID: "gw-1", Run: "running", Rev: 3}) // seq 3, evicts seq 1

	rr := httptest.NewRecorder()
	s.handleFakSession(rr, httptest.NewRequest(http.MethodGet, "/v1/fak/session/gw-1/subscribe", nil))
	var got SessionSubscribeResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &got); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if got.Complete {
		t.Fatalf("lapsed cursor read complete=true over a trimmed window: %+v", got)
	}
	if len(got.Events) != 2 || got.Cursor != 3 {
		t.Fatalf("lapsed drain = %+v; want the 2 retained events, head cursor 3", got)
	}

	rr = httptest.NewRecorder()
	s.handleFakSession(rr, httptest.NewRequest(http.MethodGet, "/v1/fak/session/gw-1/subscribe?since=1", nil))
	got = SessionSubscribeResponse{}
	_ = json.Unmarshal(rr.Body.Bytes(), &got)
	if !got.Complete || len(got.Events) != 2 {
		t.Fatalf("edge cursor = %+v; want complete with 2 events", got)
	}
}

func TestSessionSubscribeGuards(t *testing.T) {
	s := &Server{sessionFeed: newSessionFeed(0)}

	rr := httptest.NewRecorder()
	s.handleFakSession(rr, httptest.NewRequest(http.MethodGet, "/v1/fak/session/gw-1/subscribe?since=abc", nil))
	if rr.Code != http.StatusBadRequest {
		t.Fatalf("bad cursor status = %d, want 400", rr.Code)
	}

	feedless := &Server{}
	rr = httptest.NewRecorder()
	feedless.handleFakSession(rr, httptest.NewRequest(http.MethodGet, "/v1/fak/session/gw-1/subscribe", nil))
	if rr.Code != http.StatusNotFound {
		t.Fatalf("feedless subscribe status = %d, want 404", rr.Code)
	}

	rr = httptest.NewRecorder()
	s.handleFakSession(rr, httptest.NewRequest(http.MethodGet, "/v1/fak/session/gw-1/observe", nil))
	if rr.Code != http.StatusMethodNotAllowed {
		t.Fatalf("non-subscribe GET verb status = %d, want 405", rr.Code)
	}

	rr = httptest.NewRecorder()
	s.handleFakSession(rr, httptest.NewRequest(http.MethodGet, "/v1/fak/session/gw-1/subscribe?wait=abc", nil))
	if rr.Code != http.StatusBadRequest {
		t.Fatalf("bad wait status = %d, want 400", rr.Code)
	}
}

func (f *sessionFeed) armedHold() bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.wake != nil
}

func waitArmed(t *testing.T, f *sessionFeed) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if f.armedHold() {
			return
		}
		time.Sleep(time.Millisecond)
	}
	t.Fatal("no held attach armed on the feed within 5s")
}

func TestSessionSubscribeHeldRequestCompletesOnPublish(t *testing.T) {
	s := &Server{sessionFeed: newSessionFeed(0)}
	s.PublishSessionRevision(SessionState{TraceID: "gw-1", Run: "running", Rev: 1}) // seq 1

	done := make(chan SessionSubscribeResponse, 1)
	go func() {
		rr := httptest.NewRecorder()
		s.handleFakSession(rr, httptest.NewRequest(http.MethodGet, "/v1/fak/session/gw-1/subscribe?since=1&wait=30s", nil))
		var got SessionSubscribeResponse
		if err := json.Unmarshal(rr.Body.Bytes(), &got); err != nil {
			t.Errorf("decode held reply (status %d, body %s): %v", rr.Code, rr.Body.String(), err)
		}
		if rr.Code != http.StatusOK {
			t.Errorf("held subscribe status = %d, want 200 (body %s)", rr.Code, rr.Body.String())
		}
		done <- got
	}()

	waitArmed(t, s.sessionFeed)
	select {
	case got := <-done:
		t.Fatalf("held request answered before any publish: %+v", got)
	default:
	}

	s.PublishSessionRevision(SessionState{TraceID: "gw-2", Run: "running", Rev: 1}) // seq 2
	waitArmed(t, s.sessionFeed)
	select {
	case got := <-done:
		t.Fatalf("another session's revision completed the hold: %+v", got)
	default:
	}

	s.PublishSessionRevision(SessionState{TraceID: "gw-1", Run: "paused", Rev: 2}) // seq 3

	select {
	case got := <-done:
		if got.TraceID != "gw-1" || len(got.Events) != 1 {
			t.Fatalf("held reply = %+v; want exactly 1 gw-1 event", got)
		}
		if got.Events[0].Rev != 2 || got.Events[0].Seq != 3 {
			t.Fatalf("held event = rev %d seq %d; want the revision published while held (rev 2, seq 3)", got.Events[0].Rev, got.Events[0].Seq)
		}
		if got.Cursor != 3 {
			t.Fatalf("held cursor = %d, want 3 (advanced past the delivered event)", got.Cursor)
		}
		if !got.Complete {
			t.Fatalf("held reply = %+v; want complete (nothing was trimmed)", got)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("held request never completed after the revision it was waiting for was published (the publish did not release the hold)")
	}
}

func TestSessionSubscribeHeldRequestBoundedByWait(t *testing.T) {
	s := &Server{sessionFeed: newSessionFeed(0)}
	s.PublishSessionRevision(SessionState{TraceID: "gw-2", Run: "running", Rev: 1}) // seq 1: not ours

	rr := httptest.NewRecorder()
	s.handleFakSession(rr, httptest.NewRequest(http.MethodGet, "/v1/fak/session/gw-1/subscribe?since=1&wait=20ms", nil))
	if rr.Code != http.StatusOK {
		t.Fatalf("elapsed hold status = %d, want 200 (body %s)", rr.Code, rr.Body.String())
	}
	var got SessionSubscribeResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &got); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if len(got.Events) != 0 || got.TraceID != "gw-1" || !got.Complete {
		t.Fatalf("elapsed hold = %+v; want an empty complete tail for gw-1", got)
	}
	if got.Cursor != 1 {
		t.Fatalf("elapsed hold cursor = %d, want the head cursor 1", got.Cursor)
	}
}

func TestSessionSubscribeIsDocumentedInOpenAPISpec(t *testing.T) {
	raw, err := os.ReadFile(filepath.FromSlash(openAPISpecPath))
	if err != nil {
		t.Fatalf("read %s: %v", openAPISpecPath, err)
	}
	spec := string(raw)

	const path = "/v1/fak/session/{trace_id}/subscribe"
	if !specHasPathKey(spec, path) {
		t.Errorf("%s does not document the subscribe verb (expected an OpenAPI path key %q)", openAPISpecPath, path)
	}
	if !strings.Contains(spec, "name: wait") {
		t.Errorf("%s documents the subscribe path but not its ?wait= hold budget (#4310)", openAPISpecPath)
	}
}

func TestSessionSubscribeStreamingSSE(t *testing.T) {
	s := &Server{sessionFeed: newSessionFeed(0)}
	s.PublishSessionRevision(SessionState{TraceID: "gw-1", Run: "running", Rev: 1})

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		s.handleFakSession(w, r)
	}))
	defer ts.Close()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, ts.URL+"/v1/fak/session/gw-1/subscribe?format=sse", nil)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()

	if ct := resp.Header.Get("Content-Type"); ct != "text/event-stream" {
		t.Fatalf("Content-Type = %q, want text/event-stream", ct)
	}

	dec := json.NewDecoder(resp.Body)
	_ = dec
	buf := make([]byte, 1024)
	n, err := resp.Body.Read(buf)
	if err != nil && n == 0 {
		t.Fatal(err)
	}
	data := string(buf[:n])
	if !strings.Contains(data, "gw-1") || !strings.Contains(data, "running") {
		t.Fatalf("first event output: %s", data)
	}

	go func() {
		time.Sleep(20 * time.Millisecond)
		s.PublishSessionRevision(SessionState{TraceID: "gw-1", Run: "paused", Rev: 2})
	}()

	n2, err := resp.Body.Read(buf)
	if err != nil && n2 == 0 {
		t.Fatal(err)
	}
	data2 := string(buf[:n2])
	if !strings.Contains(data2, "paused") {
		t.Fatalf("second event output: %s", data2)
	}
	cancel()
}

func TestSessionSubscribeStreamingNDJSON(t *testing.T) {
	s := &Server{sessionFeed: newSessionFeed(0)}
	s.PublishSessionRevision(SessionState{TraceID: "gw-1", Run: "running", Rev: 1})

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		s.handleFakSession(w, r)
	}))
	defer ts.Close()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, ts.URL+"/v1/fak/session/gw-1/subscribe?format=ndjson", nil)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()

	if ct := resp.Header.Get("Content-Type"); ct != "application/x-ndjson" {
		t.Fatalf("Content-Type = %q, want application/x-ndjson", ct)
	}

	buf := make([]byte, 1024)
	n, err := resp.Body.Read(buf)
	if err != nil && n == 0 {
		t.Fatal(err)
	}
	data := string(buf[:n])
	if !strings.Contains(data, "gw-1") || !strings.Contains(data, "running") {
		t.Fatalf("first event output: %s", data)
	}

	go func() {
		time.Sleep(20 * time.Millisecond)
		s.PublishSessionRevision(SessionState{TraceID: "gw-1", Run: "throttled", Rev: 2})
	}()

	n2, err := resp.Body.Read(buf)
	if err != nil && n2 == 0 {
		t.Fatal(err)
	}
	data2 := string(buf[:n2])
	if !strings.Contains(data2, "throttled") {
		t.Fatalf("second event output: %s", data2)
	}
	cancel()
}
