package workerworktree

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestPrepareWithOptionsSparseCone(t *testing.T) {
	t.Setenv(PoolCapEnv, "0")
	root := t.TempDir()
	wtRoot := t.TempDir()
	var calls [][]string
	git := func(_ string, args []string) (int, string) {
		calls = append(calls, append([]string(nil), args...))
		if len(args) > 0 && args[0] == "rev-parse" {
			return 0, "abc123def456"
		}
		return 0, ""
	}

	res := PrepareWithOptions(root, "cmd", "sparsecone1", "abc123def456", wtRoot, git, PrepareOptions{
		SparseCone: []string{"internal/workerworktree", "cmd/fak"},
	})
	if !res.OK {
		t.Fatalf("PrepareWithOptions sparse-cone failed: %+v", res)
	}

	wantAdd := false
	wantInit := false
	wantSet := false
	wantCheckout := false
	for _, c := range calls {
		if slices.Contains(c, "--no-checkout") && slices.Contains(c, "worktree") {
			wantAdd = true
		}
		if len(c) == 3 && c[0] == "sparse-checkout" && c[1] == "init" && c[2] == "--cone" {
			wantInit = true
		}
		if len(c) == 4 && c[0] == "sparse-checkout" && c[1] == "set" && c[2] == "internal/workerworktree" && c[3] == "cmd/fak" {
			wantSet = true
		}
		if slices.Contains(c, "checkout") && slices.Contains(c, "--force") && slices.Contains(c, "abc123def456") {
			wantCheckout = true
		}
	}
	if !wantAdd || !wantInit || !wantSet || !wantCheckout {
		t.Fatalf("missing expected sparse-cone git calls (add=%v init=%v set=%v checkout=%v): %v",
			wantAdd, wantInit, wantSet, wantCheckout, calls)
	}
}

func TestPrepareWithOptionsSparseInclude(t *testing.T) {
	t.Setenv(PoolCapEnv, "0")
	root := t.TempDir()
	wtRoot := t.TempDir()
	includeBody := "# comment\n\n*.go\n/go.mod\ncmd/\n"
	if err := os.WriteFile(filepath.Join(root, ".worktreeinclude"), []byte(includeBody), 0o644); err != nil {
		t.Fatal(err)
	}

	var calls [][]string
	git := func(_ string, args []string) (int, string) {
		calls = append(calls, append([]string(nil), args...))
		return 0, ""
	}

	res := PrepareWithOptions(root, "cmd", "sparseinc1", "abc123def456", wtRoot, git, PrepareOptions{
		Sparse: true,
	})
	if !res.OK {
		t.Fatalf("PrepareWithOptions sparse failed: %+v", res)
	}

	wantInit := false
	wantSet := false
	for _, c := range calls {
		if len(c) == 3 && c[0] == "sparse-checkout" && c[1] == "init" && c[2] == "--no-cone" {
			wantInit = true
		}
		if len(c) == 5 && c[0] == "sparse-checkout" && c[1] == "set" && c[2] == "*.go" && c[3] == "/go.mod" && c[4] == "cmd/" {
			wantSet = true
		}
	}
	if !wantInit || !wantSet {
		t.Fatalf("missing expected --no-cone sparse calls (init=%v set=%v): %v", wantInit, wantSet, calls)
	}
}

func TestPrepareWithOptionsSparseFallbackToFullCheckout(t *testing.T) {
	t.Setenv(PoolCapEnv, "0")
	root := t.TempDir()
	wtRoot := t.TempDir()

	var calls [][]string
	git := func(_ string, args []string) (int, string) {
		calls = append(calls, append([]string(nil), args...))
		if len(args) >= 2 && args[0] == "sparse-checkout" && args[1] == "init" {
			return 1, "fatal: sparse-checkout unsupported"
		}
		return 0, ""
	}

	res := PrepareWithOptions(root, "cmd", "sparsefb1", "abc123def456", wtRoot, git, PrepareOptions{
		SparseCone: []string{"internal/workerworktree"},
	})
	if !res.OK {
		t.Fatalf("expected clean fallback to full checkout, got: %+v", res)
	}

	wantDisable := false
	wantFallbackCheckout := false
	wantFallbackReset := false
	for _, c := range calls {
		joined := strings.Join(c, " ")
		if joined == "sparse-checkout disable" {
			wantDisable = true
		}
		if slices.Contains(c, "checkout") && slices.Contains(c, "--force") {
			wantFallbackCheckout = true
		}
		if slices.Contains(c, "reset") && slices.Contains(c, "--hard") {
			wantFallbackReset = true
		}
	}
	if !wantDisable || !wantFallbackCheckout || !wantFallbackReset {
		t.Fatalf("expected fallback calls (disable=%v checkout=%v reset=%v), got: %v",
			wantDisable, wantFallbackCheckout, wantFallbackReset, calls)
	}
}
