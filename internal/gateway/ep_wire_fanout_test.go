package gateway

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func epReleasePrecedesDecode(t *testing.T, urlPath, body, wantRoute string) {
	t.Helper()
	calls := startRecordingFollowerRank(t)

	planner := newCollectivePlanner("test-model", "rank0 decoded through the collective", nil)
	var releaseOnce sync.Once
	release := func() { releaseOnce.Do(func() { close(planner.release) }) }

	srv := newTestServer(t)
	srv.planner = planner
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)
	t.Cleanup(release)

	done := make(chan error, 1)
	go func() {
		resp, err := http.Post(ts.URL+urlPath, "application/json", strings.NewReader(body))
		if err != nil {
			done <- err
			return
		}
		defer resp.Body.Close()
		_, err = io.Copy(io.Discard, resp.Body)
		done <- err
	}()

	select {
	case <-planner.joined:
	case err := <-done:
		t.Fatalf("POST %s returned without ever entering the modeled collective (err=%v) — the witness is not exercising the served decode path", urlPath, err)
	case <-time.After(epStallBudget):
		t.Fatalf("the modeled decode never entered the collective for %s — the witness is not exercising the served decode path", urlPath)
	}

	select {
	case got := <-calls:
		if got.path != wantRoute {
			t.Fatalf("follower rank was asked for %q, want %q — a follower asked for a wire whose request schema differs from the one the front rank is serving answers 400 and never joins the decode (#5523)", got.path, wantRoute)
		}
		if got.header != "1" {
			t.Fatalf("follower rank %s = %q, want 1 — without it a follower that is itself a fak front rank fans out again", epFollowerHeader, got.header)
		}
		if got.body != body {
			t.Fatalf("follower rank body = %q, want the mirrored request %q", got.body, body)
		}
	case err := <-done:
		t.Fatalf("POST %s finished before any follower rank was released (err=%v)", urlPath, err)
	case <-time.After(epStallBudget):
		t.Fatalf("no follower rank was released into the %s decode while the front rank sat in the collective — rank 0 is alone in a multi-rank collective (#5528)", urlPath)
	}

	release()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("draining the front rank's response failed: %v", err)
		}
	case <-time.After(15 * time.Second):
		t.Fatalf("POST %s never returned after the collective was released", urlPath)
	}
}

const (
	epMessagesBody       = `{"model":"test-model","max_tokens":16,"messages":[{"role":"user","content":"decode across ranks"}]}`
	epMessagesStreamBody = `{"model":"test-model","max_tokens":16,"messages":[{"role":"user","content":"decode across ranks"}],"stream":true}`
	epResponsesBody      = `{"model":"test-model","input":"decode across ranks","max_output_tokens":16}`
	epResponsesStream    = `{"model":"test-model","input":"decode across ranks","max_output_tokens":16,"stream":true}`
	epGeminiBody         = `{"contents":[{"role":"user","parts":[{"text":"decode across ranks"}]}]}`
)

func TestAnthropicMessagesReleasesFollowerRanksIntoTheCollective(t *testing.T) {
	epReleasePrecedesDecode(t, "/v1/messages", epMessagesBody, epRouteMessages)
}

func TestAnthropicMessagesStreamingReleasesFollowerRanksIntoTheCollective(t *testing.T) {
	epReleasePrecedesDecode(t, "/v1/messages", epMessagesStreamBody, epRouteMessages)
}

func TestResponsesReleasesFollowerRanksIntoTheCollective(t *testing.T) {
	epReleasePrecedesDecode(t, "/v1/responses", epResponsesBody, epRouteResponses)
}

func TestResponsesStreamingReleasesFollowerRanksIntoTheCollective(t *testing.T) {
	epReleasePrecedesDecode(t, "/v1/responses", epResponsesStream, epRouteResponses)
}

func TestGeminiGenerateContentReleasesFollowerRanksIntoTheCollective(t *testing.T) {
	epReleasePrecedesDecode(t, "/v1beta/models/gemini-test:generateContent", epGeminiBody, epRouteGeminiGenerateContent)
}

func TestGeminiStreamGenerateContentReleasesFollowerRanksIntoTheCollective(t *testing.T) {
	epReleasePrecedesDecode(t, "/v1beta/models/gemini-test:streamGenerateContent", epGeminiBody, epRouteGeminiGenerateContent)
}

func TestGeminiFollowerRouteIsNotDerivedFromTheRequestPath(t *testing.T) {
	for _, path := range []string{
		"/v1beta/models/..%2f..%2fadmin:generateContent",
		"/v1beta/models/evil.example.com%2Fexfil:streamGenerateContent",
	} {
		t.Run(path, func(t *testing.T) {
			calls := startRecordingFollowerRank(t)
			ts := epFanoutProbeServer(t)

			resp, err := http.Post(ts.URL+path, "application/json", strings.NewReader(epGeminiBody))
			if err != nil {
				t.Fatalf("front-rank request failed: %v", err)
			}
			_, _ = io.Copy(io.Discard, resp.Body)
			resp.Body.Close()

			select {
			case got := <-calls:
				if got.path != epRouteGeminiGenerateContent {
					t.Fatalf("follower rank was asked for %q — the follower URL must be the constant %q, never anything read out of the inbound path (#5523)", got.path, epRouteGeminiGenerateContent)
				}
			case <-time.After(epStallBudget):
				t.Fatal("no follower rank was contacted at all — the assertion would be vacuous")
			}
		})
	}
}

func TestResponsesDenialRecoveryReleasesFollowerRanksExactlyOnce(t *testing.T) {
	calls := startRecordingFollowerRank(t)

	srv := newTestServer(t)
	planner := &sequencePlanner{comps: []*agent.Completion{
		toolCallTurn("call_denied", "deny_shell", `{"command":"bash install.sh"}`),
		toolCallTurn("call_safe", "allow_read", `{"path":"AGENTS.md"}`),
	}}
	srv.planner = planner
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)

	body := `{"model":"test-model","input":"fix the install script",` +
		`"tools":[{"type":"function","name":"deny_shell"},{"type":"function","name":"allow_read"}]}`
	resp, err := http.Post(ts.URL+"/v1/responses", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("responses request failed: %v", err)
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	resp.Body.Close()

	if got := planner.calls(); got != 2 {
		t.Fatalf("planner calls = %d, want 2 — this turn did not take the #5212 denial-recovery arm, so it witnesses nothing about it", got)
	}

	select {
	case got := <-calls:
		if got.path != epRouteResponses {
			t.Fatalf("follower rank was asked for %q, want %q", got.path, epRouteResponses)
		}
	case <-time.After(epStallBudget):
		t.Fatal("no follower rank was released into the denial-recovery turn (#5528)")
	}
	select {
	case extra := <-calls:
		t.Fatalf("the denial-recovery sample released the follower ranks a SECOND time (%q) — the follower serves the same body through the same handler and re-derives the recovery itself, so a second mirror pushes it into a decode it is already running", extra.path)
	case <-time.After(time.Second):
	}
}
