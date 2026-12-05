package gateway

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/guardvars"
)

func armedHTTPDeferServer(t *testing.T) *Server {
	t.Helper()
	srv := newTestServer(t)
	srv.deferColdTools = true
	srv.planner = &agent.HTTPPlanner{Provider: agent.ProviderAnthropic}
	return srv
}

func debugVarsCacheAttribution(t *testing.T, srv *Server) (string, *struct {
	Finding        string `json:"fak_defer_finding"`
	StandDownTurns uint64 `json:"fak_defer_stand_down_turns"`
	ColdCount      uint64 `json:"fak_defer_cold_count"`
}) {
	t.Helper()
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp, err := http.Get(ts.URL + "/debug/vars")
	if err != nil {
		t.Fatalf("GET /debug/vars: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /debug/vars status = %d, want 200", resp.StatusCode)
	}
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read /debug/vars body: %v", err)
	}
	var doc struct {
		CacheAttribution *struct {
			Finding        string `json:"fak_defer_finding"`
			StandDownTurns uint64 `json:"fak_defer_stand_down_turns"`
			ColdCount      uint64 `json:"fak_defer_cold_count"`
		} `json:"cache_attribution"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("decode /debug/vars document: %v\nbody: %s", err, raw)
	}
	return string(raw), doc.CacheAttribution
}

func TestDeferEnabledButInertSurfacesOnServedDebugVars(t *testing.T) {
	srv := armedHTTPDeferServer(t)
	if got := runDeferTurns(srv, allHotBody, deferInertMinTurns); !got.DeferEnabledButInert() {
		t.Fatalf("replay did not reach the inert state (cold=%d, standdown=%d)", got.DeferColdCount, got.DeferStandDownTurns)
	}

	raw, block := debugVarsCacheAttribution(t, srv)
	if block == nil {
		t.Fatalf("served /debug/vars omitted cache_attribution on an inert defer session — the alarm has no carrier\nbody: %s", raw)
	}
	if block.Finding != guardvars.FindingDeferEnabledButInert {
		t.Errorf("served cache_attribution.fak_defer_finding = %q, want %q", block.Finding, guardvars.FindingDeferEnabledButInert)
	}
	if block.ColdCount != 0 {
		t.Errorf("served fak_defer_cold_count = %d, want 0 — an inert session deferred nothing", block.ColdCount)
	}
	if block.StandDownTurns != uint64(deferInertMinTurns) {
		t.Errorf("served fak_defer_stand_down_turns = %d, want %d — the denominator must ride with the finding",
			block.StandDownTurns, deferInertMinTurns)
	}
	if !strings.Contains(raw, guardvars.FindingDeferEnabledButInert) {
		t.Errorf("served /debug/vars body does not contain the finding token anywhere: %s", raw)
	}
}

func TestServedDebugVarsQuietOnHealthyDeferSession(t *testing.T) {
	srv := armedHTTPDeferServer(t)
	sum := runDeferTurns(srv, deferBody, deferInertMinTurns+2)
	if sum.DeferColdCount == 0 {
		t.Fatalf("healthy replay deferred nothing — fixture no longer exercises the lever")
	}

	raw, block := debugVarsCacheAttribution(t, srv)
	if block == nil {
		t.Fatalf("served /debug/vars omitted cache_attribution on a session with a real defer shed\nbody: %s", raw)
	}
	if block.Finding != "" {
		t.Errorf("healthy session served fak_defer_finding = %q, want it absent", block.Finding)
	}
	if block.ColdCount == 0 {
		t.Errorf("served fak_defer_cold_count = 0 on a healthy defer session; the shed must be visible")
	}
	if strings.Contains(raw, guardvars.FindingDeferEnabledButInert) {
		t.Errorf("healthy session's served /debug/vars carries the finding token: %s", raw)
	}
}

func TestServedDebugVarsNeverRaisesInertWhenLeverOff(t *testing.T) {
	srv := armedHTTPDeferServer(t)
	srv.deferColdTools = false
	sum := runDeferTurns(srv, deferBody, deferInertMinTurns+2)
	if sum.DeferAttempts() != 0 {
		t.Fatalf("lever-off session booked %d eligible turn(s); want 0", sum.DeferAttempts())
	}

	raw, block := debugVarsCacheAttribution(t, srv)
	if block != nil && block.Finding != "" {
		t.Errorf("lever-off session served fak_defer_finding = %q", block.Finding)
	}
	if strings.Contains(raw, guardvars.FindingDeferEnabledButInert) {
		t.Errorf("lever-off session's served /debug/vars carries the finding token: %s", raw)
	}
}
