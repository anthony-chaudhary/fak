package gateway

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/cacheobs"
)

func TestColdCliffFindingWireShapeOnAdjudicationSummary(t *testing.T) {
	healthy, err := json.Marshal(AdjudicationSummary{})
	if err != nil {
		t.Fatalf("marshal healthy summary: %v", err)
	}
	if strings.Contains(string(healthy), "kv_prefix_cold_cliff") {
		t.Fatalf("healthy summary must omit kv_prefix_cold_cliff, got:\n%s", healthy)
	}

	cliff := cacheobs.Stats{Turns: 4, ColdTurns: 3, ReuseRatio: 0.2}.ColdCliff()
	if !cliff.Fired {
		t.Fatalf("expected a fired verdict from a cold-dominated snapshot, got %+v", cliff)
	}
	fired, err := json.Marshal(AdjudicationSummary{KVPrefixColdCliff: &cliff})
	if err != nil {
		t.Fatalf("marshal cliffed summary: %v", err)
	}
	body := string(fired)
	for _, want := range []string{
		`"kv_prefix_cold_cliff"`,
		`"finding":"` + cacheobs.ColdCliffFinding + `"`,
		`"reason":"cold_fraction"`,
	} {
		if !strings.Contains(body, want) {
			t.Fatalf("cliffed summary missing %q, got:\n%s", want, body)
		}
	}
	if strings.Contains(body, `"fired"`) {
		t.Fatalf("Fired must not be serialized (presence is the alarm), got:\n%s", body)
	}
}
