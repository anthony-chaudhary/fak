package reap

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestSunsetTargetValidation(t *testing.T) {
	root := t.TempDir()
	cases := []struct {
		name string
		opts SunsetOptions
	}{
		{
			name: "missing_owner",
			opts: SunsetOptions{Root: root, Target: "docs/old.md", Until: "2026-12-31"},
		},
		{
			name: "missing_target",
			opts: SunsetOptions{Root: root, Owner: "alice", Until: "2026-12-31"},
		},
		{
			name: "bad_date",
			opts: SunsetOptions{Root: root, Target: "docs/old.md", Owner: "alice", Until: "2026/12/31"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := SunsetTarget(tc.opts); err == nil {
				t.Fatalf("expected error for %s, got nil", tc.name)
			}
		})
	}
}

func TestSunsetTargetUpsertSortAndList(t *testing.T) {
	root := t.TempDir()

	if entries, err := ListSunsets(root, "", time.Date(2026, 6, 1, 0, 0, 0, 0, time.UTC), false); err != nil || len(entries) != 0 {
		t.Fatalf("expected empty list on missing registry, got len=%d err=%v", len(entries), err)
	}

	if _, err := SunsetTarget(SunsetOptions{
		Root:        root,
		Target:      "internal/zeta/z.go",
		Owner:       "bob",
		Until:       "2026-06-10",
		Replacement: "internal/newz",
	}); err != nil {
		t.Fatalf("sunset zeta: %v", err)
	}

	if _, err := SunsetTarget(SunsetOptions{
		Root:   root,
		Target: "docs/alpha.md",
		Owner:  "alice",
		Until:  "2026-06-01",
	}); err != nil {
		t.Fatalf("sunset alpha: %v", err)
	}

	if _, err := SunsetTarget(SunsetOptions{
		Root:   root,
		Target: "docs/alpha.md",
		Owner:  "alice",
		Until:  "2026-06-05",
		Reason: "extended",
	}); err != nil {
		t.Fatalf("upsert alpha: %v", err)
	}

	all, err := ListSunsets(root, "", time.Date(2026, 6, 6, 0, 0, 0, 0, time.UTC), false)
	if err != nil {
		t.Fatalf("list all: %v", err)
	}
	if len(all) != 2 {
		t.Fatalf("expected 2 entries, got %d", len(all))
	}
	if all[0].Target != "docs/alpha.md" || all[0].Until != "2026-06-05" || all[1].Target != "internal/zeta/z.go" {
		t.Fatalf("unexpected sorted entries: %+v", all)
	}

	expiredOnJune5, err := ListSunsets(root, "", time.Date(2026, 6, 5, 12, 0, 0, 0, time.UTC), true)
	if err != nil {
		t.Fatalf("list expired june 5: %v", err)
	}
	if len(expiredOnJune5) != 0 {
		t.Fatalf("expected 0 expired on until day, got %+v", expiredOnJune5)
	}

	expiredOnJune6, err := ListSunsets(root, "", time.Date(2026, 6, 6, 0, 0, 0, 0, time.UTC), true)
	if err != nil {
		t.Fatalf("list expired june 6: %v", err)
	}
	if len(expiredOnJune6) != 1 || expiredOnJune6[0].Target != "docs/alpha.md" {
		t.Fatalf("expected docs/alpha.md expired on june 6, got %+v", expiredOnJune6)
	}
}

func TestSunsetStampIdempotentGoAndMarkdown(t *testing.T) {
	root := t.TempDir()
	goPath := filepath.Join(root, "internal", "old", "old.go")
	mdPath := filepath.Join(root, "docs", "old.md")
	if err := os.MkdirAll(filepath.Dir(goPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(mdPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(goPath, []byte("package old\n\nfunc Foo() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(mdPath, []byte("# Old Doc\n\nBody.\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	for _, until := range []string{"2026-07-01", "2026-08-01"} {
		eGo, err := SunsetTarget(SunsetOptions{
			Root:        root,
			Target:      "internal/old/old.go",
			Owner:       "alice",
			Until:       until,
			Replacement: "internal/new",
			Stamp:       true,
		})
		if err != nil || !eGo.Stamped {
			t.Fatalf("stamp go (%s): entry=%+v err=%v", until, eGo, err)
		}

		eMd, err := SunsetTarget(SunsetOptions{
			Root:        root,
			Target:      "docs/old.md",
			Owner:       "alice",
			Until:       until,
			Replacement: "docs/new.md",
			Stamp:       true,
		})
		if err != nil || !eMd.Stamped {
			t.Fatalf("stamp md (%s): entry=%+v err=%v", until, eMd, err)
		}
	}

	goRaw, err := os.ReadFile(goPath)
	if err != nil {
		t.Fatal(err)
	}
	goText := string(goRaw)
	if strings.Count(goText, "// fak:sunset ") != 1 {
		t.Fatalf("expected 1 sunset line in go file, got:\n%s", goText)
	}
	if !strings.Contains(goText, "// fak:sunset owner=alice until=2026-08-01 replacement=internal/new") {
		t.Fatalf("unexpected go stamp content:\n%s", goText)
	}

	mdRaw, err := os.ReadFile(mdPath)
	if err != nil {
		t.Fatal(err)
	}
	mdText := string(mdRaw)
	if strings.Count(mdText, "> **Sunset:** ") != 1 {
		t.Fatalf("expected 1 sunset line in md file, got:\n%s", mdText)
	}
	if !strings.Contains(mdText, "> **Sunset:** owner=alice until=2026-08-01 replacement=docs/new.md") {
		t.Fatalf("unexpected md stamp content:\n%s", mdText)
	}
}
