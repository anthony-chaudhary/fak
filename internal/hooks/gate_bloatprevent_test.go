package hooks

import (
	"bytes"
	"strings"
	"testing"
)

func bloatDiff(files map[string][]byte, added []string, index []string) *StagedDiff {
	cache := make(map[string]fileEntry, len(files))
	for rel, data := range files {
		cache[rel] = fileEntry{data: data, exists: true}
	}
	return &StagedDiff{
		AddedPaths: added,
		IndexPaths: index,
		fileCache:  cache,
	}
}

func TestGateBloatPrevent(t *testing.T) {
	oversize := bytes.Repeat([]byte("a"), bloatBlobMaxBytes+1)
	atLimit := bytes.Repeat([]byte("b"), bloatBlobMaxBytes)
	docContent := []byte("# Architecture\n\nCanonical doc body.\n")
	uniqueDoc := []byte("# New Note\n\nDistinct body.\n")

	validTest := []byte("package foo\nimport \"testing\"\nfunc TestOk(t *testing.T) {\n\tif false {\n\t\tt.Fatal(\"boom\")\n\t}\n}\n")
	cmpTest := []byte("package foo\nimport \"testing\"\nfunc TestCmp(t *testing.T) {\n\t_ = cmp.Diff(1, 2)\n}\n")
	reflectTest := []byte("package foo\nimport (\n\t\"reflect\"\n\t\"testing\"\n)\nfunc TestReflect(t *testing.T) {\n\t_ = reflect.DeepEqual(1, 2)\n}\n")
	vacuousTest := []byte("package foo\nimport \"testing\"\nfunc TestNothing(t *testing.T) {\n\t_ = 1 + 1\n}\n")

	cases := []struct {
		name      string
		files     map[string][]byte
		added     []string
		index     []string
		allowlist map[string]bool
		wantCount int
		wantFile  string
		wantSub   string
	}{
		{
			name:      "rejects oversize json under docs",
			files:     map[string][]byte{"docs/data/dump.json": oversize},
			added:     []string{"docs/data/dump.json"},
			wantCount: 1,
			wantFile:  "docs/data/dump.json",
			wantSub:   "> 524288 bytes",
		},
		{
			name:      "rejects oversize mp4 under experiments",
			files:     map[string][]byte{"experiments/run/clip.mp4": oversize},
			added:     []string{"experiments/run/clip.mp4"},
			wantCount: 1,
			wantFile:  "experiments/run/clip.mp4",
			wantSub:   ".mp4",
		},
		{
			name:      "rejects oversize jsonl m4a gz",
			files: map[string][]byte{
				"docs/a.jsonl":       oversize,
				"experiments/b.m4a":  oversize,
				"experiments/c.gz":   oversize,
			},
			added:     []string{"docs/a.jsonl", "experiments/b.m4a", "experiments/c.gz"},
			wantCount: 3,
		},
		{
			name:      "allows blob at exact 512 KiB limit",
			files:     map[string][]byte{"docs/exact.json": atLimit},
			added:     []string{"docs/exact.json"},
			wantCount: 0,
		},
		{
			name:      "allows oversize blob outside docs and experiments",
			files:     map[string][]byte{"testdata/fixture.json": oversize},
			added:     []string{"testdata/fixture.json"},
			wantCount: 0,
		},
		{
			name:      "allows oversize blob on explicit allowlist",
			files:     map[string][]byte{"experiments/approved.jsonl": oversize},
			added:     []string{"experiments/approved.jsonl"},
			allowlist: map[string]bool{"experiments/approved.jsonl": true},
			wantCount: 0,
		},
		{
			name: "rejects exact sha256 duplicate under docs",
			files: map[string][]byte{
				"docs/arch.md":      docContent,
				"docs/copy/arch.md": docContent,
			},
			added:     []string{"docs/copy/arch.md"},
			index:     []string{"docs/arch.md", "docs/copy/arch.md"},
			wantCount: 1,
			wantFile:  "docs/copy/arch.md",
			wantSub:   "docs/arch.md",
		},
		{
			name: "allows unique doc under docs",
			files: map[string][]byte{
				"docs/arch.md": docContent,
				"docs/note.md": uniqueDoc,
			},
			added:     []string{"docs/note.md"},
			index:     []string{"docs/arch.md", "docs/note.md"},
			wantCount: 0,
		},
		{
			name:      "rejects vacuous new test file",
			files:     map[string][]byte{"internal/foo/foo_test.go": vacuousTest},
			added:     []string{"internal/foo/foo_test.go"},
			wantCount: 1,
			wantFile:  "internal/foo/foo_test.go",
			wantSub:   "assertion primitives",
		},
		{
			name:      "allows new test with t.Fatal",
			files:     map[string][]byte{"internal/foo/foo_test.go": validTest},
			added:     []string{"internal/foo/foo_test.go"},
			wantCount: 0,
		},
		{
			name:      "allows new test with cmp.Diff",
			files:     map[string][]byte{"internal/foo/cmp_test.go": cmpTest},
			added:     []string{"internal/foo/cmp_test.go"},
			wantCount: 0,
		},
		{
			name:      "allows new test with reflect.DeepEqual",
			files:     map[string][]byte{"internal/foo/reflect_test.go": reflectTest},
			added:     []string{"internal/foo/reflect_test.go"},
			wantCount: 0,
		},
		{
			name:      "rejects standalone cmd/fak score wrapper",
			files:     map[string][]byte{"cmd/fak/my_score_cmd.go": []byte("package main\n")},
			added:     []string{"cmd/fak/my_score_cmd.go"},
			wantCount: 1,
			wantFile:  "cmd/fak/my_score_cmd.go",
			wantSub:   "standardScorecardSpecs",
		},
		{
			name:      "allows cmd/fak/score.go",
			files:     map[string][]byte{"cmd/fak/score.go": []byte("package main\n")},
			added:     []string{"cmd/fak/score.go"},
			wantCount: 0,
		},
		{
			name:      "allows non-score cmd/fak file",
			files:     map[string][]byte{"cmd/fak/serve.go": []byte("package main\n")},
			added:     []string{"cmd/fak/serve.go"},
			wantCount: 0,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			d := bloatDiff(tc.files, tc.added, tc.index)
			got, err := checkBloatPrevent(d, tc.allowlist)
			if err != nil {
				t.Fatalf("checkBloatPrevent returned error: %v", err)
			}
			if len(got) != tc.wantCount {
				t.Fatalf("got %d findings, want %d: %+v", len(got), tc.wantCount, got)
			}
			if tc.wantCount == 0 {
				return
			}
			if got[0].Gate != bloatPreventGate {
				t.Errorf("gate = %q, want %q", got[0].Gate, bloatPreventGate)
			}
			if tc.wantFile != "" && got[0].File != tc.wantFile {
				t.Errorf("file = %q, want %q", got[0].File, tc.wantFile)
			}
			if tc.wantSub != "" && !strings.Contains(got[0].Detail, tc.wantSub) {
				t.Errorf("detail %q missing %q", got[0].Detail, tc.wantSub)
			}
		})
	}
}

func TestGateBloatPreventEnvAllowlist(t *testing.T) {
	t.Setenv(bloatBlobAllowlistEnv, "docs/approved.json, experiments/ok.gz")
	oversize := bytes.Repeat([]byte("z"), bloatBlobMaxBytes+1)
	d := bloatDiff(map[string][]byte{
		"docs/approved.json":  oversize,
		"experiments/ok.gz":   oversize,
		"docs/rejected.json":  oversize,
	}, []string{"docs/approved.json", "experiments/ok.gz", "docs/rejected.json"}, nil)

	got, err := CheckBloatPrevent(d)
	if err != nil {
		t.Fatalf("CheckBloatPrevent returned error: %v", err)
	}
	if len(got) != 1 || got[0].File != "docs/rejected.json" {
		t.Fatalf("got %+v, want single finding for docs/rejected.json", got)
	}
}
