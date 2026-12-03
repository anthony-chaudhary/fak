package hooks

import (
	"os"
	"path/filepath"
	"testing"
)

func TestStabilityRatchetRegisteredAndLiveClean(t *testing.T) {
	found := false
	for _, g := range HygieneGates() {
		if g.Name == stabilityRatchetGate {
			found = true
			if g.DefaultOff {
				t.Fatalf("%s must be default-ON in HygieneGates()", stabilityRatchetGate)
			}
		}
	}
	if !found {
		t.Fatalf("%s not registered in HygieneGates()", stabilityRatchetGate)
	}

	tree, err := ReadTrackedTree(filepath.Join("..", ".."))
	if err != nil {
		t.Fatalf("ReadTrackedTree: %v", err)
	}
	findings, err := gateStabilityRatchetTree(tree)
	if err != nil {
		t.Fatalf("gateStabilityRatchetTree: %v", err)
	}
	if len(findings) != 0 {
		t.Fatalf("expected 0 findings on live tree, got %+v", findings)
	}
}

func TestStabilityRatchetDetectsMissingBaselineAndLadder(t *testing.T) {
	tmp := t.TempDir()
	tree := &TrackedTree{
		Root:      tmp,
		Paths:     []string{"tools/scorecard_baseline.json"},
		fileCache: map[string]fileEntry{},
	}
	// Create only one baseline; omit the others and shipgate.
	if err := os.MkdirAll(filepath.Join(tmp, "tools"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(tmp, "tools", "scorecard_baseline.json"), []byte("{}"), 0o644); err != nil {
		t.Fatal(err)
	}
	findings, err := gateStabilityRatchetTree(tree)
	if err != nil {
		t.Fatalf("gateStabilityRatchetTree: %v", err)
	}
	if len(findings) < 3 {
		t.Fatalf("expected >= 3 findings for missing baselines and ladder, got %+v", findings)
	}
}
