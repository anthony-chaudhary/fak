package antipattern

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/clonescan"
)

func TestDetectRepeatFixChurnGroupsFixCommitsByPackage(t *testing.T) {
	commits := []Commit{
		{SHA: "a1", Subject: "fix(model): guard nil tensor", Files: []string{"internal/model/a.go", "internal/model/sub/b.go"}},
		{SHA: "a2", Subject: "fix: clamp bf16 scale", Files: []string{"internal/model/c.go"}},
		{SHA: "a3", Subject: "fix(model)!: handle empty batch", Files: []string{"internal/model/d.go"}},
		{SHA: "b1", Subject: "feat(gateway): add route", Files: []string{"internal/gateway/r.go"}},
		{SHA: "b2", Subject: "feat(gateway): add header", Files: []string{"internal/gateway/h.go"}},
		{SHA: "b3", Subject: "fix(gateway): trim space", Files: []string{"internal/gateway/h.go"}},
		{SHA: "b4", Subject: "fix(gateway): close body", Files: []string{"internal/gateway/r.go"}},
	}
	got := DetectRepeatFixChurn(commits)
	if len(got) != 1 {
		t.Fatalf("got %d findings, want 1: %+v", len(got), got)
	}
	if got[0].Class != ClassRepeatFixChurn || got[0].Ref != "internal/model" || got[0].Weight != 3 {
		t.Fatalf("unexpected finding: %+v", got[0])
	}
	if !strings.Contains(got[0].Detail, "a1, a2, a3") {
		t.Fatalf("detail missing sorted shas: %q", got[0].Detail)
	}
}

func TestStructuralCatalogFindingsMissingReturnsNil(t *testing.T) {
	if got := structuralCatalogFindings(t.TempDir()); len(got) != 0 {
		t.Fatalf("expected nil on missing catalog, got %+v", got)
	}
}

func TestStructuralCatalogFindingsMapsCategoriesAndWeights(t *testing.T) {
	root := t.TempDir()
	catPath := filepath.Join(root, ".fak", "patterns", "catalog.json")
	cat := clonescan.PatternCatalog{
		Schema: clonescan.PatternCatalogSchema,
		Scope:  ".",
		Patterns: []clonescan.LearnedPattern{
			{
				ID:            "PAT-11111111",
				Category:      clonescan.CategoryTestHarness,
				Status:        clonescan.StatusRatcheted,
				Support:       4,
				TotalLOC:      40,
				CanonicalSeam: "internal/model/test_recording_backend_test.go",
				Remediation:   "use recordingTestBackend",
			},
			{
				ID:            "PAT-22222222",
				Category:      clonescan.CategoryCLIPlumbing,
				Status:        clonescan.StatusCanonicalized,
				Support:       3,
				TotalLOC:      30,
				CanonicalSeam: "internal/clikit",
			},
		},
	}
	if err := clonescan.SaveCatalog(catPath, cat); err != nil {
		t.Fatal(err)
	}
	findings, _ := Collect(root, nil)
	var testHit, prodHit *Finding
	for i := range findings {
		if findings[i].Class == ClassTestHarnessClone {
			testHit = &findings[i]
		}
		if findings[i].Class == ClassStructuralClone {
			prodHit = &findings[i]
		}
	}
	if testHit == nil || testHit.Weight != 160 || testHit.Mitigation != "use recordingTestBackend" {
		t.Fatalf("unexpected test-harness finding: %+v", testHit)
	}
	if prodHit == nil || prodHit.Weight != 90 || !strings.Contains(prodHit.Mitigation, "internal/clikit") {
		t.Fatalf("unexpected structural finding: %+v", prodHit)
	}
	if _, err := os.Stat(catPath); err != nil {
		t.Fatal(err)
	}
}
