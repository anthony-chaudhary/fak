package stopfailure

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestResetAndArchiveCandidates(t *testing.T) {
	root := t.TempDir()
	stopDir := filepath.Join(root, ".dos", "stop-failures")
	streamDir := filepath.Join(root, ".dos", "streams")
	claudeHome := filepath.Join(root, "home")
	claudeProject := filepath.Join(claudeHome, ".claude", "projects", DefaultTranscriptNamespace)
	for _, dir := range []string{stopDir, streamDir, claudeProject} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}

	now := time.Date(2026, 6, 26, 12, 0, 0, 0, time.UTC)
	writeMarker(t, stopDir, "recent", `{"total":1,"consecutive":1}`, now.Add(-time.Hour))
	writeMarker(t, stopDir, "recent2", `{"total":1,"consecutive":1}`, now.Add(-2*time.Hour))
	writeMarker(t, stopDir, "stale", `{"total":2,"consecutive":2}`, now.Add(-8*time.Hour))
	writeMarker(t, stopDir, "claudeonly", `{"total":1,"consecutive":1}`, now.Add(-7*time.Hour))
	writeMarker(t, stopDir, "progressed", `{"total":4,"consecutive":4}`, now.Add(-2*time.Hour))
	writeMarker(t, stopDir, "markeronly", `{"total":1,"consecutive":1}`, now.Add(-9*time.Hour))
	writeActivity(t, streamDir, "stale", now.Add(-9*time.Hour))
	writeActivity(t, claudeProject, "claudeonly", now.Add(-8*time.Hour))
	writeActivity(t, streamDir, "progressed", now.Add(-time.Hour))

	opts := Options{
		Root:         root,
		Now:          now,
		RecentWindow: 6 * time.Hour,
		SinceWindow:  24 * time.Hour,
		ClaudeHome:   claudeHome,
	}
	plan, err := BuildPlan(opts)
	if err != nil {
		t.Fatal(err)
	}
	if got := plan.Counts[ActionRecentReview]; got != 2 {
		t.Fatalf("recent count = %d, want 2", got)
	}
	if got := plan.Counts[ActionStaleReset]; got != 2 {
		t.Fatalf("stale reset count = %d, want 2", got)
	}
	if got := plan.Counts[ActionProgressAfterMarker]; got != 1 {
		t.Fatalf("progress-after-marker count = %d, want 1", got)
	}
	if got := plan.Counts[ActionStaleMarkerOnlyArchive]; got != 1 {
		t.Fatalf("marker-only archive count = %d, want 1", got)
	}
	progressRows := plan.Candidates[ActionProgressAfterMarker]
	if len(progressRows) != 1 || progressRows[0].SessionID != "progressed" || !progressRows[0].ProgressAfterMark {
		t.Fatalf("progress-after-marker rows = %#v", progressRows)
	}

	reset, err := ResetStale(opts, true)
	if err != nil {
		t.Fatal(err)
	}
	if len(reset.Updated) != 3 {
		t.Fatalf("reset updated = %d, want 3", len(reset.Updated))
	}
	assertMissingMarker(t, stopDir, "stale")
	assertMissingMarker(t, stopDir, "claudeonly")
	assertMissingMarker(t, stopDir, "progressed")
	assertConsecutive(t, stopDir, "recent", 1)
	assertConsecutive(t, stopDir, "markeronly", 1)

	cleared, err := ClearReviewed(opts, []string{"recent"}, true)
	if err != nil {
		t.Fatal(err)
	}
	if len(cleared.Updated) != 1 {
		t.Fatalf("clear updated = %d, want 1", len(cleared.Updated))
	}
	assertMissingMarker(t, stopDir, "recent")
	assertConsecutive(t, stopDir, "recent2", 1)

	archived, err := ArchiveMarkerOnly(opts, true)
	if err != nil {
		t.Fatal(err)
	}
	if len(archived.Archived) != 1 {
		t.Fatalf("archived = %d, want 1", len(archived.Archived))
	}
	if _, err := os.Stat(filepath.Join(stopDir, "markeronly.json")); !os.IsNotExist(err) {
		t.Fatalf("active markeronly should be moved, err=%v", err)
	}
	if _, err := os.Stat(filepath.Join(stopDir, "archive", "markeronly.json")); err != nil {
		t.Fatalf("archive marker missing: %v", err)
	}
}

func writeMarker(t *testing.T, dir, session, body string, mtime time.Time) {
	t.Helper()
	path := filepath.Join(dir, session+".json")
	if err := os.WriteFile(path, []byte(body+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(path, mtime, mtime); err != nil {
		t.Fatal(err)
	}
}

func writeActivity(t *testing.T, dir, session string, mtime time.Time) {
	t.Helper()
	path := filepath.Join(dir, session+".jsonl")
	if err := os.WriteFile(path, []byte("{}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(path, mtime, mtime); err != nil {
		t.Fatal(err)
	}
}

func assertMissingMarker(t *testing.T, stopDir, session string) {
	t.Helper()
	_, err := os.Stat(filepath.Join(stopDir, session+".json"))
	if !os.IsNotExist(err) {
		t.Fatalf("%s marker still exists; err=%v", session, err)
	}
}
func assertConsecutive(t *testing.T, dir, session string, want int) {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(dir, session+".json"))
	if err != nil {
		t.Fatal(err)
	}
	var doc map[string]int
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	if got := doc["consecutive"]; got != want {
		t.Fatalf("%s consecutive=%d, want %d", session, got, want)
	}
}

// fak-test:runtime fast est=5ms lane=default
func TestClaudeProjectSlugMatchesClaudeCodeDirs(t *testing.T) {
	cases := map[string]string{
		`C:\Users\dev\OneDrive\Desktop\work\fak-private`: "C--Users-dev-OneDrive-Desktop-work-fak-private",
		`C:\Users\dev\OneDrive\Desktop\work\fak`:         "C--Users-dev-OneDrive-Desktop-work-fak",
		`C:\work\fak`:                                    DefaultTranscriptNamespace,
		"C:/work/fak":                                    DefaultTranscriptNamespace,
		"/home/u/src/fak_x":                              "-home-u-src-fak-x",
		"":                                               DefaultTranscriptNamespace,
	}
	for root, want := range cases {
		if got := ClaudeProjectSlug(root); got != want {
			t.Errorf("ClaudeProjectSlug(%q) = %q, want %q", root, got, want)
		}
	}
}

// fak-test:runtime fast est=5ms lane=default
func TestNamespaceMatchesIsExactOrLaneBoundary(t *testing.T) {
	fak := ClaudeProjectSlug(`C:\Users\dev\OneDrive\Desktop\work\fak`)
	private := ClaudeProjectSlug(`C:\Users\dev\OneDrive\Desktop\work\fak-private`)
	if NamespaceMatches(private, fak) {
		t.Fatalf("slug %q must not claim the sibling %q (bare prefix collision)", fak, private)
	}
	if NamespaceMatches(fak, private) {
		t.Fatalf("slug %q must not claim %q", private, fak)
	}
	if !NamespaceMatches(private, private) {
		t.Fatal("exact slug must match")
	}
	lane := ClaudeProjectSlug(`C:\Users\dev\OneDrive\Desktop\work\fak-private\.worktrees\ticket-x`)
	if lane != private+"--worktrees-ticket-x" || !NamespaceMatches(lane, private) {
		t.Fatalf("lane dir %q must match workspace slug %q", lane, private)
	}
	if NamespaceMatches(private+"-worktrees-ticket-x", private) || NamespaceMatches("", private) || NamespaceMatches(private, "") {
		t.Fatal("non-lane suffix or empty input must not match")
	}
}
