package reap

import (
	"testing"
	"time"
)

func TestRunCensusCategories(t *testing.T) {
	root := t.TempDir()
	writeTestFile(t, root, "go.mod", "module github.com/anthony-chaudhary/fak\n\ngo 1.26\n")

	writeTestFile(t, root, "docs/a.md", "# Same Content\n")
	writeTestFile(t, root, "docs/b.md", "# Same Content\n")
	writeTestFile(t, root, "docs/_witnesses/w.md", "# Same Content\n")

	writeTestFile(t, root, "docs/strix2-notes.md", "# Strix2\n")
	writeTestFile(t, root, "internal/tombstone_guard.go", "package internal\n")

	writeTestFile(t, root, "internal/orphanpkg/orphan.go", "package orphanpkg\n")
	writeTestFile(t, root, "internal/trappedpkg/trapped.go", "package trappedpkg\nfunc init() {}\n")
	writeTestFile(t, root, "internal/architest/architest_test.go", "package architest\n")

	writeTestFile(t, root, "orphandir/testdata/fixture.json", "{}\n")

	writeTestFile(t, root, "internal/wired/w.go", "// fak:wiring-ticket #999 expires=2025-01-01\npackage wired\n")
	writeTestFile(t, root, "cmd/app/main.go", "package main\nimport _ \"github.com/anthony-chaudhary/fak/internal/wired\"\nfunc main() {}\n")

	writeTestFile(t, root, "docs/sunset-doc.md", "# Sunset\n")
	writeTestFile(t, root, ".fak/sunsets.json", `{"schema":"fak.reap.sunset/v1","entries":[{"target":"docs/sunset-doc.md","owner":"alice","until":"2025-06-01"}]}`)

	now := time.Date(2026, 12, 4, 0, 0, 0, 0, time.UTC)
	report, err := RunCensus(CensusOptions{Root: root, Now: now})
	if err != nil {
		t.Fatal(err)
	}
	if report.Schema != SchemaCensus || !report.OK || report.Verdict != "ACTION" {
		t.Fatalf("unexpected report header: %+v", report)
	}

	gotCand := make(map[string]string)
	for _, c := range report.Candidates {
		gotCand[c.Target] = c.Kind
	}
	gotHeld := make(map[string]string)
	for _, c := range report.Held {
		gotHeld[c.Target] = c.Kind
	}

	if gotCand["docs/b.md"] != "doc_dupe" {
		t.Fatalf("expected docs/b.md doc_dupe, got %+v", gotCand)
	}
	if gotCand["docs/strix2-notes.md"] != "tombstone" {
		t.Fatalf("expected docs/strix2-notes.md tombstone, got %+v", gotCand)
	}
	if _, ok := gotCand["internal/tombstone_guard.go"]; ok {
		t.Fatalf("guard file should be excluded")
	}
	if gotCand["internal/orphanpkg"] != "zero_importer" {
		t.Fatalf("expected internal/orphanpkg zero_importer, got %+v", gotCand)
	}
	if gotHeld["internal/trappedpkg"] != "zero_importer" {
		t.Fatalf("expected internal/trappedpkg in Held, got %+v", gotHeld)
	}
	if gotCand["orphandir/testdata"] != "orphan_testdata" {
		t.Fatalf("expected orphandir/testdata orphan_testdata, got %+v", gotCand)
	}
	if gotHeld["internal/wired/w.go"] != "expired_ticket" {
		t.Fatalf("expected internal/wired/w.go in Held (imported by cmd/app), got %+v", gotHeld)
	}
	if gotCand["docs/sunset-doc.md"] != "expired_sunset" {
		t.Fatalf("expected docs/sunset-doc.md expired_sunset, got %+v", gotCand)
	}
}

func TestRunCensusCleanRepoOK(t *testing.T) {
	root := t.TempDir()
	writeTestFile(t, root, "go.mod", "module github.com/anthony-chaudhary/fak\n\ngo 1.26\n")
	writeTestFile(t, root, "cmd/app/main.go", "package main\nfunc main() {}\n")

	report, err := RunCensus(CensusOptions{Root: root, Now: time.Now()})
	if err != nil {
		t.Fatal(err)
	}
	if !report.OK || report.Verdict != "OK" || len(report.Candidates) != 0 {
		t.Fatalf("expected clean OK report, got %+v", report)
	}
}
