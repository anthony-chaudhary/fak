package gateway

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/cacheobs"
	"github.com/anthony-chaudhary/fak/internal/guardvars"
)

func servedCacheAttributionBlock(t *testing.T, srv *Server) (string, *guardvars.CacheAttributionVars) {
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
		CacheAttribution *guardvars.CacheAttributionVars `json:"cache_attribution"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("decode /debug/vars document: %v\nbody: %s", err, raw)
	}
	return string(raw), doc.CacheAttribution
}

func TestServedDebugVarsCarriesDeferColdToolList(t *testing.T) {
	t.Cleanup(swapCacheObserver(cacheobs.New()))
	const turns = 3
	srv := armedHTTPDeferServer(t)
	sum := runDeferTurns(srv, deferBody, turns)
	if sum.DeferColdCount == 0 {
		t.Fatalf("replay deferred nothing — the fixture no longer exercises the lever")
	}

	raw, block := servedCacheAttributionBlock(t, srv)
	if block == nil {
		t.Fatalf("served /debug/vars omitted cache_attribution on a session with a real defer shed\nbody: %s", raw)
	}

	if block.FakDeferColdTurns != turns {
		t.Errorf("served fak_defer_cold_turns = %d, want %d", block.FakDeferColdTurns, turns)
	}
	if want := uint64(2 * turns); block.FakDeferColdCount != want {
		t.Errorf("served fak_defer_cold_count = %d, want %d (2 cold defs × %d turns)",
			block.FakDeferColdCount, want, turns)
	}

	want := []string{"mcp__dos__dos_verify", "mcp__fak__fak_syscall"}
	got := block.FakDeferColdToolNames
	if len(got) != len(want) {
		t.Fatalf("served fak_defer_cold_tool_names = %v, want %v (distinct, not once per turn)", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("served fak_defer_cold_tool_names = %v, want %v (sorted)", got, want)
		}
	}

	for _, hot := range []string{"Read", "Bash"} {
		for _, n := range got {
			if n == hot {
				t.Errorf("hot built-in %q reported as deferred; the hot core must stay eager", hot)
			}
		}
	}

	if block.FakCompactionShedTokens != 0 {
		t.Errorf("served fak_compaction_shed_tokens = %d on a defer-only session, want 0 — "+
			"the defer shed must not be reported as a compaction shed", block.FakCompactionShedTokens)
	}
	if block.FakTokenEquiv != 0 {
		t.Errorf("served fak_token_equiv = %v on a defer-only session, want 0 — "+
			"defer prices no tokens", block.FakTokenEquiv)
	}

	if block.FakDeferFinding != "" {
		t.Errorf("served fak_defer_finding = %q on a healthy defer session, want it absent", block.FakDeferFinding)
	}

	for _, key := range []string{"fak_defer_cold_tool_names", "fak_defer_cold_count", "fak_defer_cold_turns"} {
		if !strings.Contains(raw, key) {
			t.Errorf("served /debug/vars body is missing wire key %q: %s", key, raw)
		}
	}

	captured, _ := json.MarshalIndent(block, "", "  ")
	t.Logf("captured /debug/vars cache_attribution (defer-on session):\n%s", captured)
}
