package scorecardpane

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/scorecard"
)

func TestCacheHealthCardBoundOnceAndPreservesRawContract(t *testing.T) {
	var matched []Card
	for _, c := range Cards {
		if c.Key == "cache_health" || c.Debt == scorecard.CacheHealthDebtKey {
			matched = append(matched, c)
		}
	}
	if len(matched) != 1 {
		t.Fatalf("cache_health matched %d Cards entries, want 1: %#v", len(matched), matched)
	}
	card := matched[0]
	if card.Key != "cache_health" || card.Debt != scorecard.CacheHealthDebtKey || card.Label != "cache-health" || card.Cmd != "go run ./cmd/fak score cache-health --json" {
		t.Fatalf("unexpected cache_health card contract: %#v", card)
	}

	rawPayload := map[string]any{
		"schema":      scorecard.CacheHealthSchema,
		"ok":          false,
		"verdict":     "ACTION",
		"finding":     "2/5 cache families below pass line",
		"reason":      "action",
		"next_action": "raise reuse_ratio",
		"corpus": map[string]any{
			"cache_health":               0.45,
			scorecard.CacheHealthDebtKey: float64(2),
			"components_present":         float64(4),
			"components_total":           float64(5),
			"grade":                      "F",
			"value":                      0.45,
			"value_unit":                 "quality_ratio",
		},
	}
	metric := MetricFromPayload(card, rawPayload, "")
	if metric.Debt == nil || *metric.Debt != 2 {
		t.Fatalf("metric.Debt = %v, want raw 2", metric.Debt)
	}
	if metric.DebtKey != scorecard.CacheHealthDebtKey {
		t.Fatalf("metric.DebtKey = %q, want %q", metric.DebtKey, scorecard.CacheHealthDebtKey)
	}
	if metric.DetectorVersion != scorecard.CacheHealthSchema {
		t.Fatalf("metric.DetectorVersion = %q, want %q", metric.DetectorVersion, scorecard.CacheHealthSchema)
	}

	root := repoRoot(t)
	pySrc, err := os.ReadFile(filepath.Join(root, "tools", "scorecard_control_pane.py"))
	if err != nil {
		t.Fatal(err)
	}
	pyCount := 0
	for _, m := range scorecardsEntryRe.FindAllStringSubmatch(string(pySrc), -1) {
		if m[1] == "cache_health" || m[2] == scorecard.CacheHealthDebtKey {
			pyCount++
		}
	}
	if pyCount != 1 {
		t.Fatalf("Python SCORECARDS cache_health count = %d, want 1", pyCount)
	}

	bl := LoadBaseline(filepath.Join(root, filepath.FromSlash(BaselineRel)))
	if bl == nil {
		t.Fatal("failed to load baseline")
	}
	if _, ok := bl.Metrics["cache_health"]; !ok {
		t.Fatal("baseline metrics missing cache_health")
	}
	if got := bl.DetectorVersions["cache_health"]; got != scorecard.CacheHealthSchema {
		t.Fatalf("baseline detector_versions[cache_health] = %q, want %q", got, scorecard.CacheHealthSchema)
	}
}
