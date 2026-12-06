package reap

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestRecordListAndRenderTombstone(t *testing.T) {
	root := setupGoRepo(t)
	now := time.Date(2026, 12, 5, 14, 0, 0, 0, time.UTC)

	if _, err := RecordTombstone(TombstoneOptions{
		Root:    root,
		Summary: "missing target",
		Reason:  "dead",
	}); err == nil {
		t.Fatal("expected error when Target is empty")
	}
	if _, err := RecordTombstone(TombstoneOptions{
		Root:   root,
		Target: "cmd/foo",
		Reason: "dead",
	}); err == nil {
		t.Fatal("expected error when Summary is empty")
	}
	if _, err := RecordTombstone(TombstoneOptions{
		Root:    root,
		Target:  "cmd/foo",
		Summary: "did foo",
	}); err == nil {
		t.Fatal("expected error when Reason is empty")
	}

	entry, err := RecordTombstone(TombstoneOptions{
		Root:          root,
		Target:        "cmd/fak-repotransfer/",
		Commit:        "e95a8e1f99",
		ParentCommit:  "a6d70b6f8e",
		Summary:       "AST-safe Go import and module rewriter for repo transfer",
		Reason:        "0-importer standalone CLI reaped in Wave 1",
		Replacement:   "none",
		ReusableValue: "HIGH: restore before Trantor module migration",
		References:    []string{"docs/TRANTOR-HANDOFF.md", "docs/TRANTOR-HANDOFF.md", "docs/REPO-TRANSFER-PLAN.md"},
		FilesCount:    6,
		LinesRemoved:  1370,
		Now:           now,
	})
	if err != nil {
		t.Fatalf("RecordTombstone: %v", err)
	}
	if entry.Target != "cmd/fak-repotransfer" || entry.Kind != "cmd" {
		t.Fatalf("unexpected normalized target/kind: %+v", entry)
	}
	if entry.RestoreCmd != "git checkout a6d70b6f8e -- cmd/fak-repotransfer" {
		t.Fatalf("unexpected default restore cmd: %q", entry.RestoreCmd)
	}
	if len(entry.References) != 2 {
		t.Fatalf("expected deduped references, got %v", entry.References)
	}

	_, err = RecordTombstone(TombstoneOptions{
		Root:         root,
		Target:       "cmd/fak-repotransfer",
		Commit:       "e95a8e1f99",
		ParentCommit: "a6d70b6f8e",
		Summary:      "AST-safe Go import and module rewriter for repo transfer",
		Reason:       "0-importer CLI reaped in Wave 1 (still needed for Trantor)",
		References:   []string{"docs/TRANTOR-HANDOFF.md"},
		Now:          now,
	})
	if err != nil {
		t.Fatalf("RecordTombstone upsert: %v", err)
	}

	_, err = RecordTombstone(TombstoneOptions{
		Root:    root,
		Target:  "internal/oldpkg",
		Summary: "Legacy helper package",
		Reason:  "Superseded by internal/newpkg",
		Date:    "2026-12-01",
	})
	if err != nil {
		t.Fatalf("RecordTombstone second: %v", err)
	}

	all, err := ListTombstones(root, "", "")
	if err != nil {
		t.Fatalf("ListTombstones all: %v", err)
	}
	if len(all) != 2 {
		t.Fatalf("expected 2 entries after upsert, got %d: %+v", len(all), all)
	}
	if all[0].Date != "2026-12-05" || all[1].Date != "2026-12-01" {
		t.Fatalf("expected date-desc sorting, got %+v", all)
	}

	filtered, err := ListTombstones(root, "", "trantor")
	if err != nil {
		t.Fatalf("ListTombstones query: %v", err)
	}
	if len(filtered) != 1 || filtered[0].Target != "cmd/fak-repotransfer" {
		t.Fatalf("unexpected query results: %+v", filtered)
	}

	mdBytes, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(DefaultTombstoneMarkdownRel)))
	if err != nil {
		t.Fatalf("read rendered markdown: %v", err)
	}
	md := string(mdBytes)
	for _, want := range []string{
		"# Reaped Surface Tombstone Ledger",
		"`cmd/fak-repotransfer`",
		"`internal/oldpkg`",
		"git checkout a6d70b6f8e -- cmd/fak-repotransfer",
		"docs/TRANTOR-HANDOFF.md",
	} {
		if !strings.Contains(md, want) {
			t.Fatalf("rendered markdown missing %q:\n%s", want, md)
		}
	}
}

func TestApplyDeleteRecordsTombstoneAndSkipsOnRollback(t *testing.T) {
	root := setupGoRepo(t)
	deadDir := filepath.Join(root, "internal", "deadtool")
	if err := os.MkdirAll(deadDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(deadDir, "dead.go"), []byte("package deadtool\n\nfunc Dead() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	_, err := ApplyDelete(DeleteOptions{
		Root:            root,
		Verify:          true,
		VerifyCmd:       []string{"go", "version", "nonexistent-arg-should-fail"},
		RollbackOnFail:  true,
		RecordTombstone: true,
		Summary:         "Dead tool",
		Reason:          "unused",
	}, []string{"internal/deadtool"})
	if err == nil {
		t.Fatal("expected verify failure")
	}
	entries, err := ListTombstones(root, "", "")
	if err != nil {
		t.Fatalf("ListTombstones after rollback: %v", err)
	}
	if len(entries) != 0 {
		t.Fatalf("expected 0 tombstones after rolled-back delete, got %+v", entries)
	}

	receipt, err := ApplyDelete(DeleteOptions{
		Root:            root,
		RecordTombstone: true,
		Summary:         "Dead tool helper",
		Reason:          "0 importers across both repos",
		ReusableValue:   "none",
		References:      []string{"docs/INDEX.md"},
	}, []string{"internal/deadtool"})
	if err != nil {
		t.Fatalf("ApplyDelete with tombstone: %v", err)
	}
	if len(receipt.CompanionEdits) < 2 {
		t.Fatalf("expected tombstone companion edits in receipt, got %+v", receipt.CompanionEdits)
	}
	entries, err = ListTombstones(root, "", "")
	if err != nil {
		t.Fatalf("ListTombstones after apply: %v", err)
	}
	if len(entries) != 1 || entries[0].Target != "internal/deadtool" || entries[0].FilesCount != 1 {
		t.Fatalf("unexpected tombstone entry after apply: %+v", entries)
	}
}

func TestArchiveWithLeaveTombstoneRecordsLedger(t *testing.T) {
	root := setupGoRepo(t)
	pkgDir := filepath.Join(root, "internal", "oldleaf")
	if err := os.MkdirAll(pkgDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(pkgDir, "leaf.go"), []byte("package oldleaf\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	now := time.Date(2026, 12, 5, 15, 0, 0, 0, time.UTC)
	_, err := ArchiveTargets(ArchiveOptions{
		Root:           root,
		Reason:         "retired leaf",
		LeaveTombstone: true,
		ID:             "leaf-arc",
		Now:            now,
	}, []string{"internal/oldleaf"})
	if err != nil {
		t.Fatalf("ArchiveTargets: %v", err)
	}

	entries, err := ListTombstones(root, "", "")
	if err != nil {
		t.Fatalf("ListTombstones: %v", err)
	}
	if len(entries) != 1 || entries[0].RestoreCmd != "fak reap restore leaf-arc" {
		t.Fatalf("unexpected archive tombstone entry: %+v", entries)
	}
}
