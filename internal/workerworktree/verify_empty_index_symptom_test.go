package workerworktree

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestVerifyPreparedWorktreeFailsClosedOnEmptyIndexSymptom is the fail-to-pass
// witness for the fail-open fix. It uses only identifiers that exist on the
// parent commit, so it compiles and runs on both sides: the parent verifies an
// empty index as ready (test fails), the fix refuses it (test passes).
func TestVerifyPreparedWorktreeFailsClosedOnEmptyIndexSymptom(t *testing.T) {
	base := strings.Repeat("d", 40)
	wt := filepath.Join(t.TempDir(), "fak-worker-wt-symptom")
	gitDir := filepath.Join(wt, ".gitdir")
	if err := os.MkdirAll(gitDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(wt, "main.go"), []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	git := func(_ string, args []string) (int, string) {
		switch strings.Join(args, " ") {
		case "rev-parse HEAD":
			return 0, base + "\n"
		case "status --porcelain":
			return 0, ""
		case "rev-parse --git-dir":
			return 0, gitDir
		case "ls-files -t":
			return 0, ""
		case "ls-tree -r --name-only HEAD":
			return 0, "main.go\n"
		}
		return 1, "unexpected"
	}
	res := verifyPreparedWorktree(Result{OK: true, Path: wt, BaseSHA: base}, git)
	if res.OK {
		t.Fatalf("empty index with HEAD tracking files must not verify ready, got %+v", res)
	}
}
