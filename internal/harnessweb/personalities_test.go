package harnessweb

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/harnesskit"
)

func TestUserViewHidesSystemInternalsAndThreads(t *testing.T) {
	srv := httptest.NewServer(handler(newStore()))
	defer srv.Close()

	resp, err := http.Get(srv.URL + "/")
	if err != nil {
		t.Fatalf("GET /: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}

	var buf bytes.Buffer
	if _, err := buf.ReadFrom(resp.Body); err != nil {
		t.Fatalf("read body: %v", err)
	}
	body := buf.String()

	if !strings.Contains(body, `color-scheme:light`) {
		t.Errorf("expected default light theme in page")
	}
	if !strings.Contains(body, `<aside id="debug-panel" hidden`) {
		t.Fatalf("expected hidden debug panel in page")
	}
	if strings.Contains(body, `<details id="debug-overview" class="drawer" open>`) {
		t.Errorf("expected all debug drawers to start collapsed")
	}
	if !strings.Contains(body, `debugPanel.scrollIntoView`) {
		t.Errorf("expected debug toggle to scroll debug panel into view")
	}

	start := strings.Index(body, `<main id="user-view">`)
	if start < 0 {
		t.Fatalf("missing <main id=\"user-view\">")
	}
	end := strings.Index(body[start:], `</main>`)
	if end < 0 {
		t.Fatalf("missing </main> for user-view")
	}
	userView := body[start : start+end+len(`</main>`)]

	required := []string{"On", "personality-trigger", "ask-form", "stream", "debug-toggle"}
	for _, want := range required {
		if !strings.Contains(userView, want) {
			t.Errorf("user-view missing %q", want)
		}
	}

	forbidden := []string{
		"gateway",
		"/debug/vars",
		"Startup phases",
		"Model load",
		"DOS lane",
		"Worker worktrees",
		"Offline proof runs",
		"New thread",
		"New chat",
		"cursor",
		"event.type",
		"capability floor",
	}
	for _, bad := range forbidden {
		if strings.Contains(userView, bad) {
			t.Errorf("user-view leaked forbidden internal term %q", bad)
		}
	}
}

func TestPersonalityContinuityAndPersistence(t *testing.T) {
	storePath := filepath.Join(t.TempDir(), "sessions.json")
	s, err := newPersistentStore(storePath)
	if err != nil {
		t.Fatalf("newPersistentStore: %v", err)
	}
	srv := httptest.NewServer(handler(s))
	defer srv.Close()

	var listResp struct {
		DefaultID     string        `json:"default_id"`
		Personalities []Personality `json:"personalities"`
	}
	res, err := http.Get(srv.URL + "/api/personalities")
	if err != nil {
		t.Fatalf("GET /api/personalities: %v", err)
	}
	if err := json.NewDecoder(res.Body).Decode(&listResp); err != nil {
		res.Body.Close()
		t.Fatalf("decode personalities: %v", err)
	}
	res.Body.Close()
	if listResp.DefaultID != defaultPersonalityID || len(listResp.Personalities) != 1 || listResp.Personalities[0].ID != defaultPersonalityID {
		t.Fatalf("unexpected initial personalities: %+v", listResp)
	}

	for _, msg := range []string{"first continuous ask", "second continuous ask"} {
		askRes, err := http.Post(srv.URL+"/api/personalities/default/ask", "application/json", strings.NewReader(`{"message":`+mustJSON(msg)+`}`))
		if err != nil {
			t.Fatalf("POST ask %q: %v", msg, err)
		}
		if askRes.StatusCode != http.StatusOK {
			askRes.Body.Close()
			t.Fatalf("ask %q status = %d", msg, askRes.StatusCode)
		}
		askRes.Body.Close()
	}

	createRes, err := http.Post(srv.URL+"/api/personalities", "application/json", strings.NewReader(`{"name":"Researcher","role":"Deep reads","instructions":"Stay concise."}`))
	if err != nil {
		t.Fatalf("POST /api/personalities: %v", err)
	}
	if createRes.StatusCode != http.StatusOK {
		createRes.Body.Close()
		t.Fatalf("create personality status = %d", createRes.StatusCode)
	}
	var second Personality
	if err := json.NewDecoder(createRes.Body).Decode(&second); err != nil {
		createRes.Body.Close()
		t.Fatalf("decode created personality: %v", err)
	}
	createRes.Body.Close()
	if second.ID == "" || second.Name != "Researcher" {
		t.Fatalf("unexpected created personality: %+v", second)
	}

	askSecond, err := http.Post(srv.URL+"/api/personalities/"+second.ID+"/ask", "application/json", strings.NewReader(`{"message":"researcher ask"}`))
	if err != nil {
		t.Fatalf("POST ask second: %v", err)
	}
	askSecond.Body.Close()

	badRes, err := http.Post(srv.URL+"/api/personalities", "application/json", strings.NewReader(`{"name":"   "}`))
	if err != nil {
		t.Fatalf("POST blank personality: %v", err)
	}
	badRes.Body.Close()
	if badRes.StatusCode != http.StatusBadRequest {
		t.Fatalf("blank personality status = %d, want 400", badRes.StatusCode)
	}

	reloaded, err := newPersistentStore(storePath)
	if err != nil {
		t.Fatalf("reload persistent store: %v", err)
	}
	def, ok := reloaded.getPersonality(defaultPersonalityID)
	if !ok || len(def.Entries) != 2 {
		t.Fatalf("expected 2 entries on default personality after reload, got ok=%v len=%d", ok, len(def.Entries))
	}
	if def.Entries[0].Prompt != "first continuous ask" || def.Entries[1].Prompt != "second continuous ask" {
		t.Fatalf("unexpected default entries after reload: %+v", def.Entries)
	}
	sec, ok := reloaded.getPersonality(second.ID)
	if !ok || len(sec.Entries) != 1 || sec.Entries[0].Prompt != "researcher ask" {
		t.Fatalf("unexpected second personality after reload: ok=%v %+v", ok, sec)
	}

	legacyPath := filepath.Join(t.TempDir(), "legacy-sessions.json")
	legacyRuns := map[string]any{
		"runs": map[string][]harnesskit.Envelope{
			"local-1": {
				event("local-1", 1, harnesskit.EventRunStarted, harnesskit.RunPayload{Status: "running"}),
				event("local-1", 2, harnesskit.EventRunCompleted, harnesskit.RunPayload{Status: "completed"}),
			},
		},
	}
	rawLegacy, err := json.Marshal(legacyRuns)
	if err != nil {
		t.Fatalf("marshal legacy: %v", err)
	}
	if err := os.WriteFile(legacyPath, rawLegacy, 0o600); err != nil {
		t.Fatalf("write legacy: %v", err)
	}
	legacyStore, err := newPersistentStore(legacyPath)
	if err != nil {
		t.Fatalf("load legacy store: %v", err)
	}
	if !legacyStore.hasRun("local-1") {
		t.Fatalf("expected legacy run local-1 to load")
	}
	if _, ok := legacyStore.getPersonality(defaultPersonalityID); !ok {
		t.Fatalf("expected default personality on legacy store")
	}
}

func TestResultDistillationPresentation(t *testing.T) {
	now := time.Unix(1700000000, 0).UTC()

	t.Run("headline_body_and_prefix_strip", func(t *testing.T) {
		events := []harnesskit.Envelope{
			event("r1", 1, harnesskit.EventRunStarted, harnesskit.RunPayload{Status: "running"}),
			event("r1", 2, harnesskit.EventMessageCompleted, harnesskit.MessagePayload{
				MessageID: "m1",
				Role:      "assistant",
				Text:      "offline reply: First sentence finished cleanly. Second sentence belongs in the body.",
			}),
			event("r1", 3, harnesskit.EventArtifactPublished, harnesskit.ArtifactPayload{
				ArtifactID: "a1",
				MediaType:  "text/plain",
				URI:        "memory://selfcheck-receipt",
				Name:       "Offline receipt",
			}),
			event("r1", 4, harnesskit.EventArtifactPublished, harnesskit.ArtifactPayload{
				ArtifactID: "a2",
				MediaType:  "text/x-diff",
				URI:        "fak-native://r1/call-1",
				Name:       "fak-native://r1/call-1",
			}),
			event("r1", 5, harnesskit.EventRunCompleted, harnesskit.RunPayload{Status: "completed"}),
		}
		got := distillRunEvents("r1", "test prompt", events, now)
		if got.Status != "done" {
			t.Fatalf("status = %q, want done", got.Status)
		}
		if got.Headline != "First sentence finished cleanly." {
			t.Fatalf("headline = %q", got.Headline)
		}
		if got.Body != "Second sentence belongs in the body." {
			t.Fatalf("body = %q", got.Body)
		}
		if len(got.Artifacts) != 1 || got.Artifacts[0].Label != "Updated files" {
			t.Fatalf("unexpected artifacts: %+v", got.Artifacts)
		}
	})

	t.Run("offline_prompt_echo_not_repeated", func(t *testing.T) {
		events := []harnesskit.Envelope{
			event("r-echo", 1, harnesskit.EventMessageCompleted, harnesskit.MessagePayload{
				MessageID: "m1",
				Role:      "assistant",
				Text:      "offline reply: Summarize today's priorities",
			}),
			event("r-echo", 2, harnesskit.EventArtifactPublished, harnesskit.ArtifactPayload{
				ArtifactID: "receipt-1",
				MediaType:  "text/plain",
				URI:        "memory://selfcheck-receipt",
				Name:       "Offline receipt",
			}),
			event("r-echo", 3, harnesskit.EventRunCompleted, harnesskit.RunPayload{Status: "completed"}),
		}
		got := distillRunEvents("r-echo", "Summarize today's priorities", events, now)
		if got.Headline != "Not connected yet" {
			t.Fatalf("headline = %q, want Not connected yet", got.Headline)
		}
		if len(got.Artifacts) != 0 {
			t.Fatalf("expected synthetic offline receipt to be omitted, got %+v", got.Artifacts)
		}
	})

	t.Run("long_headline_truncation_and_delta_fallback", func(t *testing.T) {
		longText := strings.Repeat("word ", 40)
		events := []harnesskit.Envelope{
			event("r2", 1, harnesskit.EventMessageDelta, harnesskit.MessagePayload{Role: "assistant", Text: longText}),
			event("r2", 2, harnesskit.EventRunCompleted, harnesskit.RunPayload{Status: "completed"}),
		}
		got := distillRunEvents("r2", "long", events, now)
		if len([]rune(got.Headline)) > 140 {
			t.Fatalf("headline exceeded 140 chars: %d", len([]rune(got.Headline)))
		}
		if got.Body == "" {
			t.Fatalf("expected body when headline was truncated")
		}
	})

	t.Run("error_and_empty_fallbacks", func(t *testing.T) {
		errEvents := []harnesskit.Envelope{
			event("r3", 1, harnesskit.EventError, harnesskit.ErrorPayload{Code: "OFFLINE_DEMO_FAILURE", Message: "raw OFFLINE_DEMO_FAILURE", Retryable: true}),
			event("r3", 2, harnesskit.EventRunCompleted, harnesskit.RunPayload{Status: "failed"}),
		}
		gotErr := distillRunEvents("r3", "fail", errEvents, now)
		if gotErr.Status != "failed" || gotErr.Headline != "Could not complete" {
			t.Fatalf("unexpected failed entry: %+v", gotErr)
		}
		if strings.Contains(gotErr.ErrorText, "OFFLINE_DEMO_FAILURE") || strings.Contains(gotErr.ErrorText, "LIVE_FAK_ERROR") {
			t.Fatalf("raw error code leaked: %q", gotErr.ErrorText)
		}

		liveErr := distillRunEvents("r4", "fail", []harnesskit.Envelope{
			event("r4", 1, harnesskit.EventError, harnesskit.ErrorPayload{Code: "LIVE_FAK_ERROR", Message: "LIVE_FAK_ERROR: dial tcp"}),
		}, now)
		if strings.Contains(liveErr.ErrorText, "LIVE_FAK_ERROR") {
			t.Fatalf("raw LIVE_FAK_ERROR leaked: %q", liveErr.ErrorText)
		}

		emptyDone := distillRunEvents("r5", "ok", []harnesskit.Envelope{
			event("r5", 1, harnesskit.EventRunCompleted, harnesskit.RunPayload{Status: "completed"}),
		}, now)
		if emptyDone.Headline != "Completed" {
			t.Fatalf("empty done headline = %q", emptyDone.Headline)
		}

		emptyApproval := distillRunEvents("r6", "approve", []harnesskit.Envelope{
			event("r6", 1, harnesskit.EventApprovalRequested, harnesskit.ApprovalPayload{ApprovalID: "app-1", Status: "pending", Scope: "workspace.read"}),
		}, now)
		if emptyApproval.Status != "needs_attention" || emptyApproval.Headline != "Needs your approval" || emptyApproval.Approval == nil || emptyApproval.Approval.Question != "Action needs your approval" {
			t.Fatalf("unexpected empty approval entry: %+v", emptyApproval)
		}
	})

	t.Run("approval_inplace_resolution_via_http", func(t *testing.T) {
		srv := httptest.NewServer(handler(newStore()))
		defer srv.Close()

		askRes, err := http.Post(srv.URL+"/api/personalities/default/ask", "application/json", strings.NewReader(`{"message":"approval: inspect workspace"}`))
		if err != nil {
			t.Fatalf("POST ask approval: %v", err)
		}
		var askBody struct {
			RunID string           `json:"run_id"`
			Entry PersonalityEntry `json:"entry"`
		}
		if err := json.NewDecoder(askRes.Body).Decode(&askBody); err != nil {
			askRes.Body.Close()
			t.Fatalf("decode ask approval: %v", err)
		}
		askRes.Body.Close()

		if askBody.Entry.Status != "needs_attention" || askBody.Entry.Approval == nil || askBody.Entry.Approval.Resolved {
			t.Fatalf("expected unresolved needs_attention entry, got %+v", askBody.Entry)
		}

		resolvePayload, _ := json.Marshal(map[string]string{
			"run_id":      askBody.RunID,
			"approval_id": askBody.Entry.Approval.ApprovalID,
			"decision":    "approve",
		})
		appRes, err := http.Post(srv.URL+"/api/approvals", "application/json", bytes.NewReader(resolvePayload))
		if err != nil {
			t.Fatalf("POST /api/approvals: %v", err)
		}
		appRes.Body.Close()
		if appRes.StatusCode != http.StatusOK {
			t.Fatalf("POST /api/approvals status = %d", appRes.StatusCode)
		}

		listRes, err := http.Get(srv.URL + "/api/personalities")
		if err != nil {
			t.Fatalf("GET /api/personalities: %v", err)
		}
		var listBody struct {
			Personalities []Personality `json:"personalities"`
		}
		if err := json.NewDecoder(listRes.Body).Decode(&listBody); err != nil {
			listRes.Body.Close()
			t.Fatalf("decode personalities: %v", err)
		}
		listRes.Body.Close()

		entries := listBody.Personalities[0].Entries
		if len(entries) != 1 {
			t.Fatalf("expected 1 entry updated in place, got %d", len(entries))
		}
		if entries[0].Status != "done" || entries[0].Approval == nil || !entries[0].Approval.Resolved || entries[0].Approval.Decision != "approve" {
			t.Fatalf("expected resolved done entry in place, got %+v", entries[0])
		}
	})
}

func mustJSON(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}
