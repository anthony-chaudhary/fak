package main

import (
	"bytes"
	"encoding/json"
	"os/exec"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/safesync"
)

// syncRevParse returns a read-only rev-parse result for the fixture clone.
func syncRevParse(t *testing.T, dir, rev string) string {
	t.Helper()
	out, err := exec.Command("git", "-C", dir, "rev-parse", rev).Output()
	if err != nil {
		t.Fatalf("rev-parse %s: %v", rev, err)
	}
	return strings.TrimSpace(string(out))
}

// Regression: --concept-union is an explicit opt-in on execute. Without refs the
// planner refuses UNRESOLVED_REF through the executor and writes nothing.
func TestRunSyncExecuteConceptUnionOptIn(t *testing.T) {
	t.Run("opt-in without refs refuses before writes", func(t *testing.T) {
		clone := syncCLIFixture(t)
		head := syncRevParse(t, clone, "HEAD")
		var out, errb bytes.Buffer
		code := runSync(&out, &errb, []string{"execute", "--concept-union", "--repo", clone, "--remote", "origin", "--branch", "work", "--json"})
		if code != syncExitRefused {
			t.Fatalf("exit = %d, want %d; stderr=%s stdout=%s", code, syncExitRefused, errb.String(), out.String())
		}
		var receipt safesync.ExecutionReceipt
		if err := json.Unmarshal(out.Bytes(), &receipt); err != nil {
			t.Fatalf("decode receipt: %v\n%s", err, out.String())
		}
		if receipt.Status != safesync.ExecuteStatusRefused || receipt.Reason != string(safesync.RefuseUnresolved) {
			t.Fatalf("want REFUSED UNRESOLVED_REF, got %+v", receipt)
		}
		if got := syncRevParse(t, clone, "HEAD"); got != head {
			t.Fatalf("refused execute moved HEAD: %s -> %s", head, got)
		}
	})

	t.Run("opt-in with clean source-only refs refuses at the apply gate", func(t *testing.T) {
		clone := syncCLIFixture(t)
		head := syncRevParse(t, clone, "HEAD")
		tree := syncRevParse(t, clone, "HEAD^{tree}")
		index := syncWriteTree(t, clone)
		var out, errb bytes.Buffer
		code := runSync(&out, &errb, []string{
			"execute", "--concept-union", "--repo", clone, "--remote", "origin", "--branch", "work", "--json",
			"--concept-base-ref", "HEAD", "--concept-ours-ref", "HEAD", "--concept-theirs-ref", "HEAD",
			"--concept-observed-base", tree, "--concept-observed-ours", tree, "--concept-observed-theirs", tree,
			"--concept-observed-index", index,
			"--concept-path", "source:src/keep.go",
		})
		if code != syncExitRefused {
			t.Fatalf("exit = %d, want %d; stderr=%s stdout=%s", code, syncExitRefused, errb.String(), out.String())
		}
		var receipt safesync.ExecutionReceipt
		if err := json.Unmarshal(out.Bytes(), &receipt); err != nil {
			t.Fatalf("decode receipt: %v\n%s", err, out.String())
		}
		if receipt.Reason != string(safesync.RefuseApplyUnsupported) {
			t.Fatalf("want CONCEPT_APPLY_UNSUPPORTED, got %+v", receipt)
		}
		if got := syncRevParse(t, clone, "HEAD"); got != head {
			t.Fatalf("refused execute moved HEAD: %s -> %s", head, got)
		}
	})
}

// syncWriteTree returns the index tree id the planner reads natively. write-tree
// only stores tree objects content-addressed and does not change the index.
func syncWriteTree(t *testing.T, dir string) string {
	t.Helper()
	out, err := exec.Command("git", "-C", dir, "write-tree").Output()
	if err != nil {
		t.Fatalf("write-tree: %v", err)
	}
	return strings.TrimSpace(string(out))
}
