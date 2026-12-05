package gateway

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestDebugVarsEndpointExposesVCacheGovernorQualityOverHTTP(t *testing.T) {
	s := newTestServer(t)
	s.planner = stubPlanner{comp: &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, Content: "ok"},
		FinishReason: "stop",
		Usage: agent.Usage{
			PromptTokens:             100,
			CompletionTokens:         4,
			CacheReadInputTokens:     40000,
			CacheCreationInputTokens: 500,
		},
	}}

	ts := httptest.NewServer(s.Handler())
	defer ts.Close()

	var chat ChatResponse
	code := postJSON(t, ts.URL+"/v1/chat/completions", ChatRequest{
		Model:    "test-model",
		Messages: []agent.Message{{Role: "user", Content: "warm then read this prefix"}},
	}, &chat)
	if code != http.StatusOK {
		t.Fatalf("chat status = %d, want 200", code)
	}

	r, err := http.Get(ts.URL + "/debug/vars")
	if err != nil {
		t.Fatal(err)
	}
	raw, err := io.ReadAll(r.Body)
	r.Body.Close()
	if err != nil {
		t.Fatalf("read /debug/vars body: %v", err)
	}
	if r.StatusCode != http.StatusOK {
		t.Fatalf("/debug/vars status = %d, want 200", r.StatusCode)
	}

	if !strings.Contains(string(raw), `"vcache_governor_quality"`) {
		t.Fatalf("served /debug/vars omitted the vcache_governor_quality block after a cache turn:\n%s", raw)
	}

	var vars debugVarsResponse
	if err := json.Unmarshal(raw, &vars); err != nil {
		t.Fatalf("decode /debug/vars: %v", err)
	}
	q := vars.VCacheGovQuality
	if q == nil {
		t.Fatal("a served chat turn with cache activity must expose vcache_governor_quality over HTTP")
	}
	if !q.ChainVerified {
		t.Fatalf("live governor journal failed verification over HTTP; broke at seq %d", q.ChainBreakSeq)
	}
	if q.Records < 1 {
		t.Fatalf("records = %d, want >= 1 (one served turn journals one verdict)", q.Records)
	}
	if q.Score < 0 || q.Score > 1 {
		t.Fatalf("score %v outside [0,1]", q.Score)
	}
	if want := float64(q.Kept) / float64(q.Records); q.Score != want {
		t.Fatalf("score %v != kept/records %v", q.Score, want)
	}
	if len(q.ByDecision) == 0 {
		t.Fatal("a verified chain must publish the per-decision breakdown over HTTP")
	}
	if q.Provenance != "DECISION" {
		t.Fatalf("provenance = %q, want DECISION", q.Provenance)
	}
	if q.Schema != vcacheGovernorQualitySchema {
		t.Fatalf("schema = %q, want %q", q.Schema, vcacheGovernorQualitySchema)
	}
}
