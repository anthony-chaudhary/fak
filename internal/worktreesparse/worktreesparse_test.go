package worktreesparse

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestExtractConeDirs(t *testing.T) {
	conePatterns := []string{
		"/cmd/**",
		"/platform/**",
		"/go.mod",
		"/*.md",
	}
	dirs, ok := ExtractConeDirs(conePatterns)
	if !ok {
		t.Fatalf("expected ExtractConeDirs to accept directory cones + root files")
	}
	if !slices.Equal(dirs, []string{"cmd", "platform"}) {
		t.Fatalf("dirs = %v, want [cmd platform]", dirs)
	}

	nonConePatterns := []string{
		"*.go",
		"/go.mod",
		"internal/**/*.json",
	}
	if dirs, ok := ExtractConeDirs(nonConePatterns); ok || len(dirs) != 0 {
		t.Fatalf("expected ExtractConeDirs to reject non-cone globs, got ok=%v dirs=%v", ok, dirs)
	}

	if _, ok := ExtractConeDirs([]string{"/cmd/**", "!/go.work"}); ok {
		t.Fatalf("expected ExtractConeDirs to reject negation patterns")
	}
}

func TestApplySetsWorktreeConfigBeforeSparseInit(t *testing.T) {
	root := t.TempDir()
	wt := filepath.Join(root, "wt")
	if err := os.WriteFile(filepath.Join(root, ".worktreeinclude"), []byte("*.go\n/go.mod\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	var calls [][]string
	run := func(_ string, args []string) (int, string) {
		calls = append(calls, append([]string(nil), args...))
		return 0, ""
	}

	opts := Resolve(root, Options{})
	if !opts.Sparse || len(opts.SparseCone) != 0 {
		t.Fatalf("unexpected resolved options: %+v", opts)
	}
	if !Apply(wt, root, "abc123", run, opts) {
		t.Fatalf("Apply failed")
	}

	cfgIdx := -1
	initIdx := -1
	setIdx := -1
	for i, c := range calls {
		joined := strings.Join(c, " ")
		if joined == "config extensions.worktreeConfig true" && cfgIdx == -1 {
			cfgIdx = i
		}
		if joined == "sparse-checkout init --no-cone" {
			initIdx = i
		}
		if joined == "sparse-checkout set --no-cone *.go /go.mod" {
			setIdx = i
		}
	}
	if cfgIdx < 0 || initIdx < 0 || setIdx < 0 || cfgIdx > initIdx || initIdx > setIdx {
		t.Fatalf("unexpected call order (cfg=%d init=%d set=%d): %v", cfgIdx, initIdx, setIdx, calls)
	}
}

func TestApplyConeUsesSparseIndexAndFallback(t *testing.T) {
	root := t.TempDir()
	wt := filepath.Join(root, "wt")
	var calls [][]string
	run := func(_ string, args []string) (int, string) {
		calls = append(calls, append([]string(nil), args...))
		if strings.Join(args, " ") == "sparse-checkout init --cone --sparse-index" {
			return 1, "unknown option"
		}
		return 0, ""
	}

	ok := Apply(wt, root, "abc123", run, Options{SparseCone: []string{"/cmd/fak/"}})
	if !ok {
		t.Fatalf("expected fallback to sparse-checkout init --cone to succeed")
	}
	wantFallbackInit := false
	wantConeSet := false
	wantIndexSparse := false
	for _, c := range calls {
		joined := strings.Join(c, " ")
		if joined == "sparse-checkout init --cone" {
			wantFallbackInit = true
		}
		if joined == "sparse-checkout set --cone cmd/fak" {
			wantConeSet = true
		}
		if joined == "config --worktree index.sparse true" {
			wantIndexSparse = true
		}
	}
	if !wantFallbackInit || !wantConeSet || !wantIndexSparse {
		t.Fatalf("missing cone calls (fallbackInit=%v coneSet=%v indexSparse=%v): %v", wantFallbackInit, wantConeSet, wantIndexSparse, calls)
	}
}
