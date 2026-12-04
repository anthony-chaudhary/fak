package reap

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func setupGoRepo(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "go.mod"), []byte("module example.com/testrepo\n\ngo 1.26\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	return root
}

func TestArchiveRequiresReason(t *testing.T) {
	root := setupGoRepo(t)
	doc := filepath.Join(root, "docs", "note.md")
	if err := os.MkdirAll(filepath.Dir(doc), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(doc, []byte("# Note\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	if _, err := ArchiveTargets(ArchiveOptions{Root: root}, []string{"docs/note.md"}); err == nil {
		t.Fatal("expected error when Reason is empty")
	}
}

func TestArchiveRefusesLiveGoImportersWithoutForce(t *testing.T) {
	root := setupGoRepo(t)
	deadDir := filepath.Join(root, "internal", "used")
	callerDir := filepath.Join(root, "internal", "caller")
	if err := os.MkdirAll(deadDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(callerDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(deadDir, "used.go"), []byte("package used\n\nfunc Hello() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(callerDir, "caller.go"), []byte("package caller\n\nimport \"example.com/testrepo/internal/used\"\n\nfunc Call() { used.Hello() }\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	if _, err := ArchiveTargets(ArchiveOptions{
		Root:   root,
		Reason: "cleanup",
	}, []string{"internal/used"}); err == nil {
		t.Fatal("expected archive refusal for live .go importer")
	}

	manifest, err := ArchiveTargets(ArchiveOptions{
		Root:        root,
		Reason:      "cleanup",
		ForceReason: "migrating caller next",
		ID:          "forced-1",
		Now:         time.Date(2026, 12, 4, 10, 0, 0, 0, time.UTC),
	}, []string{"internal/used"})
	if err != nil {
		t.Fatalf("expected forced archive to succeed, got %v", err)
	}
	if len(manifest.Files) != 1 || manifest.Files[0].OriginalPath != "internal/used/used.go" {
		t.Fatalf("unexpected manifest: %+v", manifest)
	}
}

func TestArchiveTombstoneListAndRestore(t *testing.T) {
	root := setupGoRepo(t)
	docRel := "docs/legacy.md"
	docAbs := filepath.Join(root, filepath.FromSlash(docRel))
	if err := os.MkdirAll(filepath.Dir(docAbs), 0o755); err != nil {
		t.Fatal(err)
	}
	origContent := "# Legacy Guide\n\nOriginal details.\n"
	if err := os.WriteFile(docAbs, []byte(origContent), 0o644); err != nil {
		t.Fatal(err)
	}

	now := time.Date(2026, 12, 4, 12, 0, 0, 0, time.UTC)
	manifest, err := ArchiveTargets(ArchiveOptions{
		Root:           root,
		Reason:         "superseded",
		LeaveTombstone: true,
		ID:             "docs-1",
		Now:            now,
	}, []string{docRel})
	if err != nil {
		t.Fatalf("archive: %v", err)
	}
	if manifest.Schema != SchemaArchive || len(manifest.Files) != 1 {
		t.Fatalf("unexpected manifest: %+v", manifest)
	}
	wantArchPath := ".archive/2026-12-04-docs-1/docs/legacy.md"
	if manifest.Files[0].ArchivedPath != wantArchPath || !manifest.Files[0].Tombstone {
		t.Fatalf("unexpected archived file entry: %+v", manifest.Files[0])
	}

	tombRaw, err := os.ReadFile(docAbs)
	if err != nil {
		t.Fatalf("read tombstone: %v", err)
	}
	tombLines := strings.Split(strings.TrimSuffix(string(tombRaw), "\n"), "\n")
	if len(tombLines) != 3 {
		t.Fatalf("expected 3-line tombstone, got %d lines:\n%s", len(tombLines), string(tombRaw))
	}

	idx, err := ListArchives(root, "")
	if err != nil {
		t.Fatalf("list archives: %v", err)
	}
	if len(idx.Entries) != 1 || idx.Entries[0].ID != "docs-1" || idx.Entries[0].Restored {
		t.Fatalf("unexpected index: %+v", idx)
	}

	if _, err := RestoreArchive(RestoreOptions{Root: root}, "docs-1"); err == nil {
		t.Fatal("expected restore to refuse overwriting tombstone without Overwrite=true")
	}

	res, err := RestoreArchive(RestoreOptions{Root: root, Overwrite: true, Now: now.Add(time.Hour)}, "docs-1")
	if err != nil {
		t.Fatalf("restore with overwrite: %v", err)
	}
	if len(res.RestoredFiles) != 1 || res.RestoredFiles[0] != docRel {
		t.Fatalf("unexpected restore result: %+v", res)
	}
	restoredRaw, err := os.ReadFile(docAbs)
	if err != nil {
		t.Fatal(err)
	}
	if string(restoredRaw) != origContent {
		t.Fatalf("restored content mismatch: got %q, want %q", string(restoredRaw), origContent)
	}

	idxAfter, err := ListArchives(root, "")
	if err != nil {
		t.Fatal(err)
	}
	if !idxAfter.Entries[0].Restored || idxAfter.Entries[0].RestoredAt == "" {
		t.Fatalf("expected index entry marked restored, got %+v", idxAfter.Entries[0])
	}
}

func TestRestoreArchiveDetectsChecksumMismatch(t *testing.T) {
	root := setupGoRepo(t)
	docAbs := filepath.Join(root, "docs", "tamper.md")
	if err := os.MkdirAll(filepath.Dir(docAbs), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(docAbs, []byte("clean\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	manifest, err := ArchiveTargets(ArchiveOptions{
		Root:   root,
		Reason: "test",
		ID:     "tamper-1",
		Now:    time.Date(2026, 12, 4, 12, 0, 0, 0, time.UTC),
	}, []string{"docs/tamper.md"})
	if err != nil {
		t.Fatal(err)
	}

	archAbs := filepath.Join(root, filepath.FromSlash(manifest.Files[0].ArchivedPath))
	if err := os.WriteFile(archAbs, []byte("corrupted\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	if _, err := RestoreArchive(RestoreOptions{Root: root}, "tamper-1"); err == nil {
		t.Fatal("expected sha256 mismatch error")
	}
}
