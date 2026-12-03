package scratchjanitor

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestScanSelectsOnlyOldUnreferencedSessions(t *testing.T) {
	root := t.TempDir()
	now := time.Date(2026, time.August, 14, 12, 0, 0, 0, time.UTC)
	old := makeSession(t, root, "project-a", "old", now.Add(-8*24*time.Hour))
	fresh := makeSession(t, root, "project-a", "fresh", now.Add(-6*24*time.Hour))
	referenced := makeSession(t, root, "project-b", "referenced", now.Add(-9*24*time.Hour))

	result, err := Scan(Config{
		Root:       root,
		MaxAge:     DefaultMaxAge,
		Now:        func() time.Time { return now },
		Referenced: map[string]bool{filepath.Join(referenced, "."): true},
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.Mode != "dry-run" {
		t.Fatalf("mode = %q, want dry-run", result.Mode)
	}
	if len(result.Candidates) != 1 {
		t.Fatalf("candidates = %#v, want one", result.Candidates)
	}
	candidate := result.Candidates[0]
	if candidate.Project != "project-a" || candidate.Session != "old" {
		t.Fatalf("candidate = %#v, want project-a/old", candidate)
	}
	if candidate.Path != old || candidate.ScratchpadPath != old {
		t.Fatalf("candidate paths = %q, %q; want %q", candidate.Path, candidate.ScratchpadPath, old)
	}
	if candidate.AgeSeconds != int64((8*24*time.Hour)/time.Second) {
		t.Fatalf("age_seconds = %d", candidate.AgeSeconds)
	}
	if _, err := os.Stat(old); err != nil {
		t.Fatalf("dry-run removed old session: %v", err)
	}
	if _, err := os.Stat(fresh); err != nil {
		t.Fatalf("fresh session missing: %v", err)
	}
	if len(result.Actions) != 0 {
		t.Fatalf("dry-run actions = %#v, want none", result.Actions)
	}
}

func TestScanApplyRemovesCandidate(t *testing.T) {
	root := t.TempDir()
	now := time.Date(2026, time.August, 14, 12, 0, 0, 0, time.UTC)
	old := makeSession(t, root, "project", "session", now.Add(-8*24*time.Hour))

	result, err := Scan(Config{
		Root:   root,
		MaxAge: DefaultMaxAge,
		Now:    func() time.Time { return now },
		Apply:  true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.Mode != "apply" {
		t.Fatalf("mode = %q, want apply", result.Mode)
	}
	if len(result.Actions) != 1 || result.Actions[0].Action != "removed" {
		t.Fatalf("actions = %#v, want one removal", result.Actions)
	}
	if _, err := os.Stat(old); !os.IsNotExist(err) {
		t.Fatalf("candidate still exists after apply: %v", err)
	}
}

func TestStrictAgeBoundaryIsExcluded(t *testing.T) {
	root := t.TempDir()
	now := time.Date(2026, time.August, 14, 12, 0, 0, 0, time.UTC)
	makeSession(t, root, "project", "boundary", now.Add(-DefaultMaxAge))

	result, err := Scan(Config{
		Root:   root,
		MaxAge: DefaultMaxAge,
		Now:    func() time.Time { return now },
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Candidates) != 0 {
		t.Fatalf("boundary candidate selected: %#v", result.Candidates)
	}
}

func makeSession(t *testing.T, root, project, session string, modTime time.Time) string {
	t.Helper()
	path := filepath.Join(root, project, session)
	if err := os.MkdirAll(path, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(path, modTime, modTime); err != nil {
		t.Fatal(err)
	}
	absolute, err := filepath.Abs(filepath.Clean(path))
	if err != nil {
		t.Fatal(err)
	}
	return filepath.Clean(absolute)
}

func TestDryRunCandidateContentSummaryMixedDirectory(t *testing.T) {
	root := t.TempDir()
	now := time.Date(2026, time.August, 14, 12, 0, 0, 0, time.UTC)
	oldMod := now.Add(-8 * 24 * time.Hour)
	session := makeSession(t, root, "project-a", "mixed", oldMod)

	files := map[string][]byte{
		"triage.md":            []byte("# Triage\nkeep this note\n"),
		"nested/readme.txt":    []byte("plain text note"),
		"run.py":               []byte("print('ok')\n"),
		"helper":               []byte("#!/usr/bin/env bash\necho hi\n"),
		"session.jsonl":        []byte("{\"turn\":1}\n"),
		"nested/run.log":       []byte("step 1 ok\n"),
		"artifact.bin":         []byte{0x01, 0x02, 0x03, 0x04},
		"config.yaml":          []byte("mode: fast\n"),
		"nested/extensionless": []byte("plain data without shebang"),
	}
	var wantBytes int64
	for rel, content := range files {
		full := filepath.Join(session, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, content, 0o600); err != nil {
			t.Fatal(err)
		}
		wantBytes += int64(len(content))
	}
	// Reset session directory mtime after creating children.
	if err := os.Chtimes(session, oldMod, oldMod); err != nil {
		t.Fatal(err)
	}

	result, err := Scan(Config{
		Root:   root,
		MaxAge: DefaultMaxAge,
		Now:    func() time.Time { return now },
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Candidates) != 1 {
		t.Fatalf("candidates = %#v, want 1", result.Candidates)
	}
	got := result.Candidates[0]
	if got.Files != len(files) {
		t.Fatalf("files = %d, want %d", got.Files, len(files))
	}
	if got.Bytes != wantBytes {
		t.Fatalf("bytes = %d, want %d", got.Bytes, wantBytes)
	}
	wantKinds := KindCensus{
		Notes:       2,
		Scripts:     2,
		Transcripts: 2,
		Binaries:    1,
		Other:       2,
	}
	if got.Kinds != wantKinds {
		t.Fatalf("kinds = %+v, want %+v", got.Kinds, wantKinds)
	}

	raw, err := json.Marshal(got)
	if err != nil {
		t.Fatal(err)
	}
	var decoded struct {
		Files int            `json:"files"`
		Bytes int64          `json:"bytes"`
		Kinds map[string]int `json:"kinds"`
	}
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatal(err)
	}
	if decoded.Files != len(files) || decoded.Bytes != wantBytes {
		t.Fatalf("json files/bytes = %d/%d, want %d/%d", decoded.Files, decoded.Bytes, len(files), wantBytes)
	}
	for _, key := range []string{"notes", "scripts", "transcripts", "binaries", "other"} {
		if _, ok := decoded.Kinds[key]; !ok {
			t.Fatalf("json kinds missing %q: %s", key, string(raw))
		}
	}
}

func TestDryRunCandidateContentSummaryEmptyDirectoryReportsZeroes(t *testing.T) {
	root := t.TempDir()
	now := time.Date(2026, time.August, 14, 12, 0, 0, 0, time.UTC)
	makeSession(t, root, "project-a", "empty", now.Add(-8*24*time.Hour))

	result, err := Scan(Config{
		Root:   root,
		MaxAge: DefaultMaxAge,
		Now:    func() time.Time { return now },
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Candidates) != 1 {
		t.Fatalf("candidates = %#v, want 1", result.Candidates)
	}
	got := result.Candidates[0]
	if got.Files != 0 || got.Bytes != 0 || got.Kinds != (KindCensus{}) {
		t.Fatalf("empty candidate = %+v, want all zeroes", got)
	}

	raw, err := json.Marshal(got)
	if err != nil {
		t.Fatal(err)
	}
	var decoded map[string]any
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{"files", "bytes", "kinds"} {
		if _, ok := decoded[key]; !ok {
			t.Fatalf("empty candidate JSON missing %q: %s", key, string(raw))
		}
	}
}

func TestDryRunCandidateBinaryNotCountedAsNote(t *testing.T) {
	root := t.TempDir()
	now := time.Date(2026, time.August, 14, 12, 0, 0, 0, time.UTC)
	oldMod := now.Add(-8 * 24 * time.Hour)
	session := makeSession(t, root, "project-a", "binaries", oldMod)

	payloads := map[string][]byte{
		"disguised.md":  {0x7f, 'E', 'L', 'F', 0x02, 0x01, 0x01, 0x00},
		"nul-notes.txt": {'h', 'e', 'l', 'l', 'o', 0x00, 'w', 'o', 'r', 'l', 'd'},
		"noext-png":     {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n', 0x00},
	}
	for name, data := range payloads {
		if err := os.WriteFile(filepath.Join(session, name), data, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Chtimes(session, oldMod, oldMod); err != nil {
		t.Fatal(err)
	}

	result, err := Scan(Config{
		Root:   root,
		MaxAge: DefaultMaxAge,
		Now:    func() time.Time { return now },
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Candidates) != 1 {
		t.Fatalf("candidates = %#v, want 1", result.Candidates)
	}
	got := result.Candidates[0]
	if got.Kinds.Notes != 0 {
		t.Fatalf("notes = %d, want 0 (binaries must not be counted as notes)", got.Kinds.Notes)
	}
	if got.Kinds.Binaries != len(payloads) {
		t.Fatalf("binaries = %d, want %d", got.Kinds.Binaries, len(payloads))
	}
	if got.Files != len(payloads) {
		t.Fatalf("files = %d, want %d", got.Files, len(payloads))
	}
}
