package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/reap"
)

func TestReapHelpAndUnknownSubcommand(t *testing.T) {
	var out, errBuf bytes.Buffer
	if rc := runReap(&out, &errBuf, nil); rc != 0 {
		t.Fatalf("runReap() rc = %d, want 0; stderr=%s", rc, errBuf.String())
	}
	if !strings.Contains(out.String(), "usage: fak reap") {
		t.Fatalf("expected usage in stdout, got %q", out.String())
	}

	out.Reset()
	errBuf.Reset()
	if rc := runReap(&out, &errBuf, []string{"help"}); rc != 0 {
		t.Fatalf("runReap(help) rc = %d, want 0", rc)
	}
	if !strings.Contains(out.String(), "subcommands:") {
		t.Fatalf("expected subcommands in help output, got %q", out.String())
	}

	out.Reset()
	errBuf.Reset()
	if rc := runReap(&out, &errBuf, []string{"bogus"}); rc != 2 {
		t.Fatalf("runReap(bogus) rc = %d, want 2", rc)
	}
	if !strings.Contains(errBuf.String(), "unknown subcommand") {
		t.Fatalf("expected unknown subcommand error, got %q", errBuf.String())
	}
}

func TestReapCLIWorkflow(t *testing.T) {
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, "docs"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "go.mod"), []byte("module example.com/test\n\ngo 1.26\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	docA := filepath.Join(root, "docs", "a.md")
	docB := filepath.Join(root, "docs", "b.md")
	if err := os.WriteFile(docA, []byte("# Duplicate\nsame body\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(docB, []byte("# Duplicate\nsame body\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	t.Run("census_json_and_human", func(t *testing.T) {
		var out, errBuf bytes.Buffer
		if rc := runReap(&out, &errBuf, []string{"census", "--root", root, "--json"}); rc != 0 {
			t.Fatalf("census --json rc=%d stderr=%s", rc, errBuf.String())
		}
		var rep reap.CensusReport
		if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
			t.Fatalf("unmarshal census json: %v\n%s", err, out.String())
		}
		if rep.Schema != reap.SchemaCensus || !rep.OK || rep.Verdict != "ACTION" {
			t.Fatalf("unexpected census report: %+v", rep)
		}

		out.Reset()
		errBuf.Reset()
		if rc := runReap(&out, &errBuf, []string{"census", "--root", root}); rc != 0 {
			t.Fatalf("census human rc=%d stderr=%s", rc, errBuf.String())
		}
		if !strings.Contains(out.String(), "reap-census: verdict=ACTION") {
			t.Fatalf("unexpected human census output: %s", out.String())
		}
	})

	t.Run("check_and_plan", func(t *testing.T) {
		var out, errBuf bytes.Buffer
		if rc := runReap(&out, &errBuf, []string{"check", "--root", root, "--json", "docs/b.md"}); rc != 0 {
			t.Fatalf("check --json rc=%d stderr=%s", rc, errBuf.String())
		}
		var results []reap.CheckResult
		if err := json.Unmarshal(out.Bytes(), &results); err != nil {
			t.Fatalf("unmarshal check json: %v", err)
		}
		if len(results) != 1 || results[0].Verdict != reap.VerdictAllowR0 {
			t.Fatalf("unexpected check results: %+v", results)
		}

		out.Reset()
		errBuf.Reset()
		if rc := runReap(&out, &errBuf, []string{"plan", "--root", root, "--json", "docs/b.md"}); rc != 0 {
			t.Fatalf("plan --json rc=%d stderr=%s", rc, errBuf.String())
		}
		var plan reap.DeletePlan
		if err := json.Unmarshal(out.Bytes(), &plan); err != nil {
			t.Fatalf("unmarshal plan json: %v", err)
		}
		if plan.Blocked || len(plan.ContentHashes) != 1 {
			t.Fatalf("unexpected plan: %+v", plan)
		}
	})

	t.Run("sunset_register_and_list", func(t *testing.T) {
		var out, errBuf bytes.Buffer
		if rc := runReap(&out, &errBuf, []string{
			"sunset", "--root", root, "--target", "docs/a.md",
			"--owner", "@tester", "--until", "2099-01-01", "--json",
		}); rc != 0 {
			t.Fatalf("sunset --json rc=%d stderr=%s", rc, errBuf.String())
		}
		var entry reap.SunsetEntry
		if err := json.Unmarshal(out.Bytes(), &entry); err != nil {
			t.Fatalf("unmarshal sunset json: %v", err)
		}
		if entry.Target != "docs/a.md" || entry.Owner != "@tester" {
			t.Fatalf("unexpected sunset entry: %+v", entry)
		}

		out.Reset()
		errBuf.Reset()
		if rc := runReap(&out, &errBuf, []string{"sunset", "--root", root, "--list", "--json"}); rc != 0 {
			t.Fatalf("sunset --list rc=%d stderr=%s", rc, errBuf.String())
		}
		var entries []reap.SunsetEntry
		if err := json.Unmarshal(out.Bytes(), &entries); err != nil {
			t.Fatalf("unmarshal sunset list: %v", err)
		}
		if len(entries) != 1 {
			t.Fatalf("expected 1 sunset entry, got %d", len(entries))
		}
	})

	t.Run("archive_restore_and_apply", func(t *testing.T) {
		var out, errBuf bytes.Buffer
		if rc := runReap(&out, &errBuf, []string{
			"archive", "--root", root, "--reason", "retire duplicate", "--id", "test-arc", "--json", "docs/b.md",
		}); rc != 0 {
			t.Fatalf("archive --json rc=%d stderr=%s", rc, errBuf.String())
		}
		var manifest reap.ArchiveManifest
		if err := json.Unmarshal(out.Bytes(), &manifest); err != nil {
			t.Fatalf("unmarshal archive manifest: %v", err)
		}
		if manifest.ID != "test-arc" || len(manifest.Files) != 1 {
			t.Fatalf("unexpected manifest: %+v", manifest)
		}
		if _, err := os.Stat(docB); !os.IsNotExist(err) {
			t.Fatalf("expected %s to be moved to archive", docB)
		}

		out.Reset()
		errBuf.Reset()
		if rc := runReap(&out, &errBuf, []string{"restore", "--root", root, "--json", "test-arc"}); rc != 0 {
			t.Fatalf("restore --json rc=%d stderr=%s", rc, errBuf.String())
		}
		var res reap.RestoreResult
		if err := json.Unmarshal(out.Bytes(), &res); err != nil {
			t.Fatalf("unmarshal restore result: %v", err)
		}
		if len(res.RestoredFiles) != 1 {
			t.Fatalf("unexpected restore result: %+v", res)
		}
		if _, err := os.Stat(docB); err != nil {
			t.Fatalf("expected %s to be restored: %v", docB, err)
		}

		out.Reset()
		errBuf.Reset()
		if rc := runReap(&out, &errBuf, []string{"apply", "--root", root, "--dry-run", "--json", "docs/b.md"}); rc != 0 {
			t.Fatalf("apply --dry-run rc=%d stderr=%s", rc, errBuf.String())
		}
		var receipt reap.ApplyReceipt
		if err := json.Unmarshal(out.Bytes(), &receipt); err != nil {
			t.Fatalf("unmarshal apply receipt: %v", err)
		}
		if !receipt.DryRun || len(receipt.RemovedFiles) != 1 {
			t.Fatalf("unexpected dry-run receipt: %+v", receipt)
		}
	})

	t.Run("tombstone_record_list_and_query", func(t *testing.T) {
		var out, errBuf bytes.Buffer
		if rc := runReap(&out, &errBuf, []string{
			"tombstone", "--root", root,
			"--target", "cmd/fak-old",
			"--commit", "abc1234",
			"--parent-commit", "def5678",
			"--summary", "Old diagnostic CLI",
			"--reason", "0 importers across repos",
			"--reusable-value", "HIGH: reusable probe logic",
			"--ref", "docs/GUIDE.md,docs/OTHER.md",
			"--files", "2",
			"--lines", "150",
			"--json",
		}); rc != 0 {
			t.Fatalf("tombstone --json rc=%d stderr=%s", rc, errBuf.String())
		}
		var entry reap.TombstoneEntry
		if err := json.Unmarshal(out.Bytes(), &entry); err != nil {
			t.Fatalf("unmarshal tombstone json: %v", err)
		}
		if entry.Target != "cmd/fak-old" || entry.FilesCount != 2 || len(entry.References) != 2 {
			t.Fatalf("unexpected tombstone entry: %+v", entry)
		}

		out.Reset()
		errBuf.Reset()
		if rc := runReap(&out, &errBuf, []string{"tombstone", "--root", root, "--list", "--query", "probe", "--json"}); rc != 0 {
			t.Fatalf("tombstone --list --query rc=%d stderr=%s", rc, errBuf.String())
		}
		var entries []reap.TombstoneEntry
		if err := json.Unmarshal(out.Bytes(), &entries); err != nil {
			t.Fatalf("unmarshal tombstone list: %v", err)
		}
		if len(entries) != 1 || entries[0].Target != "cmd/fak-old" {
			t.Fatalf("unexpected tombstone query list: %+v", entries)
		}
	})
}
