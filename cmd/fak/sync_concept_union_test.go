package main

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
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

// hermeticWaiverGit points git at an empty global and system config and returns a fresh
// git repo as the waiver root. The real git-config lookup is restored, because the commit
// test init stubs it, so the hook is read only from this repo's own config. The
// FAK_COMMIT_WAIVER_HOOK env override is cleared too.
func hermeticWaiverGit(t *testing.T) string {
	t.Helper()
	empty := filepath.Join(t.TempDir(), "gitconfig-empty")
	if err := os.WriteFile(empty, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("GIT_CONFIG_GLOBAL", empty)
	t.Setenv("GIT_CONFIG_NOSYSTEM", "1")
	t.Setenv(commitWaiverHookEnv, "")
	prev := commitWaiverHookLookup
	commitWaiverHookLookup = gitConfigWaiverHook
	t.Cleanup(func() { commitWaiverHookLookup = prev })
	root := t.TempDir()
	if out, err := exec.Command("git", "-C", root, "init", "-q").CombinedOutput(); err != nil {
		t.Fatalf("git init: %v\n%s", err, out)
	}
	return root
}

// Regression (#14090 slice 8, DoD 3): without the explicit acknowledgement the CLI binds
// no waiver, so the safesync guard refuses packets that require witnesses.
func TestConceptVerificationWaiverNilWithoutAcknowledgement(t *testing.T) {
	if (conceptUnionFlags{}).verificationWaiver(hermeticWaiverGit(t), &bytes.Buffer{}) != nil {
		t.Fatal("an unacknowledged run must not bind a verification waiver")
	}
}

// Regression (#14090 slice 8, DoD 3): an acknowledgement with no native waiver hook
// configured must fail closed. It must not report the obligation as recorded.
func TestConceptVerificationWaiverFailsClosedWithoutHook(t *testing.T) {
	root := hermeticWaiverGit(t)
	waiver := conceptUnionFlags{ackDebt: true}.verificationWaiver(root, &bytes.Buffer{})
	if waiver == nil {
		t.Fatal("an acknowledged run must bind the waiver hook")
	}
	err := waiver(context.Background(), safesync.VerificationWaiverRequest{
		MergeSHA:  "0123456789abcdef0123456789abcdef01234567",
		Witnesses: []string{"tests"},
		Kind:      safesync.ConceptVerificationWaiverKind,
	})
	if err == nil {
		t.Fatal("an acknowledged waiver with no native hook configured must not be recorded")
	}
}

// Regression (#14090 slice 8, DoD 3): a configured hook that cannot record the waiver is
// an unacknowledged obligation, so the merge is refused before push.
func TestConceptVerificationWaiverRefusesWhenHookFails(t *testing.T) {
	root := hermeticWaiverGit(t)
	t.Setenv(commitWaiverHookEnv, "fak-waiver-hook-does-not-exist-14090s8")
	waiver := conceptUnionFlags{ackDebt: true}.verificationWaiver(root, &bytes.Buffer{})
	err := waiver(context.Background(), safesync.VerificationWaiverRequest{
		MergeSHA:  "0123456789abcdef0123456789abcdef01234567",
		Witnesses: []string{"tests"},
		Kind:      safesync.ConceptVerificationWaiverKind,
	})
	if err == nil {
		t.Fatal("a waiver hook that fails must leave the obligation unacknowledged")
	}
}

// conceptWaiverArgvEnv names the file the fake waiver hook writes its argv to.
const conceptWaiverArgvEnv = "FAK_TEST_CONCEPT_WAIVER_ARGV"

// TestConceptVerificationWaiverHookHelper is the fake waiver hook. The test binary is
// configured as the hook, and it runs only when re-invoked with conceptWaiverArgvEnv set.
// It records the hook argv that follows the "--" separator and exits 0. Otherwise it skips.
func TestConceptVerificationWaiverHookHelper(t *testing.T) {
	out := os.Getenv(conceptWaiverArgvEnv)
	if out == "" {
		t.Skip("fake waiver hook helper; runs only as the configured hook")
	}
	args := os.Args
	at := -1
	for i, a := range args {
		if a == "--commit" {
			at = i
			break
		}
	}
	if at < 0 {
		t.Fatalf("hook argv has no --commit: %q", args)
	}
	if err := os.WriteFile(out, []byte(strings.Join(args[at:], "\n")+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
}

// Regression (#14090 slice 8, DoD 3 debt binding): the waiver hook must receive the merge
// SHA and each deferred check, so the debt is bound to the actual merge commit.
func TestConceptVerificationWaiverPassesMergeAndDeferredChecks(t *testing.T) {
	root := hermeticWaiverGit(t)
	argvFile := filepath.Join(t.TempDir(), "argv.txt")
	t.Setenv(conceptWaiverArgvEnv, argvFile)
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	// "--" ends the test binary's own flag parsing, so the appended hook args reach os.Args.
	hook := `"` + filepath.ToSlash(self) + `" -test.run=^TestConceptVerificationWaiverHookHelper$ --`
	if out, err := exec.Command("git", "-C", root, "config", "--local", commitWaiverHookGitConfig, hook).CombinedOutput(); err != nil {
		t.Fatalf("git config: %v\n%s", err, out)
	}
	const sha = "0123456789abcdef0123456789abcdef01234567"
	waiver := conceptUnionFlags{ackDebt: true}.verificationWaiver(root, &bytes.Buffer{})
	if err := waiver(context.Background(), safesync.VerificationWaiverRequest{
		MergeSHA:  sha,
		Witnesses: []string{"tests", "build check"},
		Kind:      safesync.ConceptVerificationWaiverKind,
	}); err != nil {
		t.Fatalf("waiver hook refused: %v", err)
	}
	raw, err := os.ReadFile(argvFile)
	if err != nil {
		t.Fatalf("hook did not run: %v", err)
	}
	got := strings.Split(strings.TrimSuffix(string(raw), "\n"), "\n")
	want := []string{
		"--commit", sha,
		"--waiver", safesync.ConceptVerificationWaiverKind,
		"--deferred", "tests",
		"--deferred", "build check",
	}
	if strings.Join(got, "\x00") != strings.Join(want, "\x00") {
		t.Fatalf("hook argv=%q, want %q", got, want)
	}
}

// A waiver with no deferred checks keeps the pre-existing hook argv: no --deferred flags.
func TestConceptVerificationWaiverNoDeferredKeepsArgv(t *testing.T) {
	root := hermeticWaiverGit(t)
	argvFile := filepath.Join(t.TempDir(), "argv.txt")
	t.Setenv(conceptWaiverArgvEnv, argvFile)
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	hook := `"` + filepath.ToSlash(self) + `" -test.run=^TestConceptVerificationWaiverHookHelper$ --`
	if out, err := exec.Command("git", "-C", root, "config", "--local", commitWaiverHookGitConfig, hook).CombinedOutput(); err != nil {
		t.Fatalf("git config: %v\n%s", err, out)
	}
	const sha = "0123456789abcdef0123456789abcdef01234567"
	waiver := conceptUnionFlags{ackDebt: true}.verificationWaiver(root, &bytes.Buffer{})
	if err := waiver(context.Background(), safesync.VerificationWaiverRequest{
		MergeSHA: sha,
		Kind:     safesync.ConceptVerificationWaiverKind,
	}); err != nil {
		t.Fatalf("waiver hook refused: %v", err)
	}
	raw, err := os.ReadFile(argvFile)
	if err != nil {
		t.Fatalf("hook did not run: %v", err)
	}
	want := "--commit\n" + sha + "\n--waiver\n" + safesync.ConceptVerificationWaiverKind + "\n"
	if string(raw) != want {
		t.Fatalf("hook argv=%q, want %q", raw, want)
	}
}
