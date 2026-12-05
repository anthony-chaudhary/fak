package gateway

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/vcacheobserve"
)

func TestDebugVarsEndpointExposesVCacheFamiliesOverHTTP(t *testing.T) {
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

	if !strings.Contains(string(raw), `"vcache_families"`) {
		t.Fatalf("served /debug/vars omitted the vcache_families block after a cache turn:\n%s", raw)
	}

	var vars debugVarsResponse
	if err := json.Unmarshal(raw, &vars); err != nil {
		t.Fatalf("decode /debug/vars: %v", err)
	}
	fams := vars.VCacheFamilies
	if fams == nil {
		t.Fatal("a served chat turn with cache activity must expose vcache_families over HTTP")
	}
	if fams.TurnsObserved != 1 {
		t.Fatalf("turns_observed = %d, want 1 (one served turn)", fams.TurnsObserved)
	}
	if fams.FamilyCount != 1 || len(fams.Families) != 1 {
		t.Fatalf("family_count = %d, families = %d, want exactly one prefix family", fams.FamilyCount, len(fams.Families))
	}
	if fams.Families[0].GovernorDecision == "" {
		t.Fatalf("live family row is missing the governor verdict: %+v", fams.Families[0])
	}
	if fams.Families[0].Status == "" {
		t.Fatalf("live family row is missing the economics status: %+v", fams.Families[0])
	}
	if fams.Provenance["hit_rate"] != string(vcacheobserve.Observed) {
		t.Fatalf("hit_rate provenance = %q, want OBSERVED: %+v", fams.Provenance["hit_rate"], fams.Provenance)
	}
	if fams.Provenance["governor_decision"] != string(vcacheobserve.Decision) {
		t.Fatalf("governor_decision provenance = %q, want DECISION: %+v", fams.Provenance["governor_decision"], fams.Provenance)
	}
}
