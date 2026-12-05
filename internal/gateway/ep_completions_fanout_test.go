package gateway

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

type epFollowerCall struct {
	path   string
	body   string
	header string
}

func startRecordingFollowerRank(t *testing.T) chan epFollowerCall {
	t.Helper()
	calls := make(chan epFollowerCall, 4)
	follower := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		select {
		case calls <- epFollowerCall{path: r.URL.Path, body: string(raw), header: r.Header.Get(epFollowerHeader)}:
		default:
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"object":"text_completion","choices":[{"text":"rank"}]}`))
	}))
	t.Cleanup(follower.Close)
	t.Setenv("FAK_EP_FANOUT_ADDRS", follower.URL)
	return calls
}

func assertLegacyFollowerCall(t *testing.T, got epFollowerCall, wantBody []byte) {
	t.Helper()
	if got.path != "/v1/completions" {
		t.Fatalf("follower rank was asked for %q, want %q — the front rank is serving the LEGACY wire, and the chat route takes a different request schema (#5523)", got.path, "/v1/completions")
	}
	if got.header != "1" {
		t.Fatalf("follower rank %s = %q, want 1 — without it a follower that is itself a fak front rank fans out again", epFollowerHeader, got.header)
	}
	if got.body != string(wantBody) {
		t.Fatalf("follower rank body = %q, want the mirrored request %q", got.body, wantBody)
	}
}

func TestCompletionsReleasesFollowerRanksIntoTheCollective(t *testing.T) {
	calls := startRecordingFollowerRank(t)

	planner := newCollectivePlanner("test-model", "rank0 decoded through the collective", nil)
	var releaseOnce sync.Once
	release := func() { releaseOnce.Do(func() { close(planner.release) }) }

	srv := newTestServer(t)
	srv.planner = planner
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)
	t.Cleanup(release)

	body, err := json.Marshal(CompletionRequest{
		Model:     "test-model",
		Prompt:    json.RawMessage(`"decode across ranks"`),
		MaxTokens: 16,
	})
	if err != nil {
		t.Fatal(err)
	}
	heads := make(chan *http.Response, 1)
	fails := make(chan error, 1)
	go func() {
		resp, err := http.Post(ts.URL+"/v1/completions", "application/json", bytes.NewReader(body))
		if err != nil {
			fails <- err
			return
		}
		heads <- resp
	}()

	select {
	case <-planner.joined:
	case err := <-fails:
		t.Fatalf("legacy completion request failed: %v", err)
	case <-time.After(epStallBudget):
		t.Fatal("the modeled decode never entered the collective — the repro is not exercising the served path")
	}

	select {
	case got := <-calls:
		assertLegacyFollowerCall(t, got, body)
	case err := <-fails:
		t.Fatalf("legacy completion request failed: %v", err)
	case <-time.After(epStallBudget):
		t.Fatal("no follower rank was released into the legacy-completions decode — the front rank is alone in a multi-rank collective (#5523)")
	}

	release()
	select {
	case resp := <-heads:
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d, want 200", resp.StatusCode)
		}
		var out CompletionResponse
		if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
			t.Fatalf("decode legacy response: %v", err)
		}
		if len(out.Choices) != 1 || out.Choices[0].Text != planner.content {
			t.Fatalf("choices = %+v, want one choice with the front rank's own text %q", out.Choices, planner.content)
		}
	case err := <-fails:
		t.Fatalf("legacy completion request failed: %v", err)
	case <-time.After(15 * time.Second):
		t.Fatal("the legacy completion never returned after the collective was released")
	}
}

func TestCompletionsStreamingReleasesFollowerRanksIntoTheCollective(t *testing.T) {
	calls := startRecordingFollowerRank(t)

	planner := newCollectivePlanner("test-model", "rank0 decoded through the collective", nil)
	var releaseOnce sync.Once
	release := func() { releaseOnce.Do(func() { close(planner.release) }) }

	srv := newTestServer(t)
	srv.planner = planner
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)
	t.Cleanup(release)

	body, err := json.Marshal(CompletionRequest{
		Model:     "test-model",
		Prompt:    json.RawMessage(`"decode across ranks"`),
		Stream:    true,
		MaxTokens: 16,
	})
	if err != nil {
		t.Fatal(err)
	}
	tap := tapChatStream(ts.URL+"/v1/completions", body)

	resp := tap.waitHead(t, epStallBudget, "no HTTP status line/headers before the modeled collective join")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	opening := decodeCompletionSSEChunk(t, tap.waitFrame(t, epStallBudget, "no opening SSE chunk before the modeled collective join"))
	if opening.Object != "text_completion" {
		t.Fatalf("opening object = %q, want text_completion", opening.Object)
	}

	select {
	case <-planner.joined:
	case <-time.After(epStallBudget):
		t.Fatal("the modeled decode never entered the collective — the repro is not exercising the served path")
	}

	select {
	case got := <-calls:
		assertLegacyFollowerCall(t, got, body)
	case <-time.After(epStallBudget):
		t.Fatal("no follower rank was released into the streaming legacy-completions decode (#5523)")
	}

	release()
	rest := tap.drain(t, 15*time.Second)
	var text strings.Builder
	var sawDone bool
	for _, line := range rest {
		if line == "data: [DONE]" {
			sawDone = true
			continue
		}
		text.WriteString(decodeCompletionSSEChunk(t, line).Choices[0].Text)
	}
	if got := text.String(); got != planner.content {
		t.Fatalf("reassembled streamed text = %q, want the front rank's own decode %q", got, planner.content)
	}
	if !sawDone {
		t.Fatalf("stream never terminated with [DONE]: %v", rest)
	}
}

func TestCompletionsFollowerRequestDoesNotFanOutAgain(t *testing.T) {
	calls := startRecordingFollowerRank(t)

	srv := newTestServer(t)
	srv.planner = stubPlanner{comp: &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, Content: "follower decoded"},
		FinishReason: "stop",
	}}
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)

	body, err := json.Marshal(CompletionRequest{
		Model:  "test-model",
		Prompt: json.RawMessage(`"mirrored from the front rank"`),
	})
	if err != nil {
		t.Fatal(err)
	}
	req, err := http.NewRequest(http.MethodPost, ts.URL+"/v1/completions", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set(epFollowerHeader, "1")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("mirrored legacy request failed: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200 — a follower must still SERVE the mirrored request", resp.StatusCode)
	}
	if _, err := io.Copy(io.Discard, resp.Body); err != nil {
		t.Fatalf("drain follower response: %v", err)
	}

	select {
	case got := <-calls:
		t.Fatalf("a follower's own legacy request fanned out again to %q — one client request would become an exponential EP broadcast", got.path)
	case <-time.After(time.Second):
	}
}
