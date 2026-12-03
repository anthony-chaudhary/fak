package safecommit

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"unicode/utf8"
)

// TestHookRefused_LongPreCommitDoesNotHideCommitMsgRefusal reproduces the exact #14338
// failure shape: 16 per-file CRLF warnings (~1.8 KB) plus a passing multi-gate pre-commit
// report exceed 2000 bytes before commit-msg runs and refuses with TESTL_TEST_DELETED.
// fak-test:runtime fast est=10ms lane=default
func TestHookRefused_LongPreCommitDoesNotHideCommitMsgRefusal(t *testing.T) {
	var blob strings.Builder
	for i := 0; i < 16; i++ {
		fmt.Fprintf(&blob, "warning: in the working copy of 'internal/policy/file_%02d.go', LF will be replaced by CRLF the next time Git touches it\n", i)
	}
	blob.WriteString("==================================================================\n")
	blob.WriteString("🛡️  Running Companion-Aware Pre-Commit Check (fak)...\n")
	blob.WriteString("==================================================================\n")
	blob.WriteString("Companion fak-private detected at: ../fak-private\n")
	blob.WriteString("Running secret leak audit on staged files...\n")
	blob.WriteString("Running 5-Gate boundary verification...\n")
	for g := 0; g < 5; g++ {
		fmt.Fprintf(&blob, "Gate %d: boundary & placement verification passed with 0 violations across staged files\n", g)
	}
	blob.WriteString("✅ Companion 5-Gate boundary & leak checks passed.\n")
	if blob.Len() <= 2014 {
		t.Fatalf("fixture setup: pre-commit prefix must exceed the legacy 2000-byte cut, got %d bytes", blob.Len())
	}
	blob.WriteString("🛡️  Running Test-Lifecycle Check (a deleted or weakened test must be declared)...\n")
	blob.WriteString("fak-testlint lifecycle: REFUSED\n")
	blob.WriteString("  UNDECLARED TESTL_TEST_DELETED: TestDefaultPolicyUnknownToolDefaultDeny\n")
	blob.WriteString("  UNDECLARED TESTL_TEST_DELETED: TestFloor2088UnknownStillDefaultDeny\n")

	g := &fakeGit{reply: onTrunkBase()}
	g.reply["commit"] = reply{out: blob.String(), code: 1}

	res, err := CommitWith(context.Background(), g.run, okLock(nil), baseOpts())
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if res.Reason != ReasonHookRefused {
		t.Fatalf("Reason = %q, want %q", res.Reason, ReasonHookRefused)
	}
	if !strings.HasPrefix(res.Detail, "[refusing hook: commit-msg]\n") {
		t.Fatalf("Detail should identify commit-msg as the refusing stage, got prefix:\n%.160s", res.Detail)
	}
	for _, want := range []string{
		"fak-testlint lifecycle: REFUSED",
		"UNDECLARED TESTL_TEST_DELETED: TestDefaultPolicyUnknownToolDefaultDeny",
		"UNDECLARED TESTL_TEST_DELETED: TestFloor2088UnknownStillDefaultDeny",
	} {
		if !strings.Contains(res.Detail, want) {
			t.Errorf("Detail lost refusing commit-msg diagnostic %q:\n%s", want, res.Detail)
		}
	}
	if strings.Contains(res.Detail, "LF will be replaced by CRLF") {
		t.Errorf("Detail should strip deterministic CRLF warnings, got:\n%s", res.Detail)
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestDetectRefusingHookStage(t *testing.T) {
	cases := []struct {
		name string
		out  string
		want string
	}{
		{
			name: "pre-commit refuses before commit-msg runs",
			out:  "🛡️  Running Companion-Aware Pre-Commit Check (fak)...\n❌ COMMIT BLOCKED: architest structural gate failed!\n",
			want: "pre-commit",
		},
		{
			name: "pre-commit passes then commit-msg refuses",
			out:  "🛡️  Running Companion-Aware Pre-Commit Check (fak)...\n✅ Companion 5-Gate boundary & leak checks passed.\n🛡️  Running Test-Lifecycle Check...\nfak-testlint lifecycle: REFUSED\n",
			want: "commit-msg",
		},
		{
			name: "prepare-commit-msg path marker",
			out:  "error: .githooks/prepare-commit-msg died of signal 11\n",
			want: "prepare-commit-msg",
		},
		{
			name: "generic git or custom single-line error carries no synthetic stage",
			out:  "PUBLIC_LEAK: refusing — token-shaped string in internal/foo/bar.go\n",
			want: "",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := detectRefusingHookStage(tc.out); got != tc.want {
				t.Fatalf("detectRefusingHookStage() = %q, want %q", got, tc.want)
			}
		})
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestStripGitLineEndingWarnings(t *testing.T) {
	in := strings.Join([]string{
		"warning: in the working copy of 'a.go', LF will be replaced by CRLF the next time Git touches it",
		"warning: in the working copy of 'b.sh', CRLF will be replaced by LF the next time Git touches it",
		"warning: LF will be replaced by CRLF in legacy.go.",
		"The file will have its original line endings in your working directory",
		"warning: staged file foo.go has formatting drift",
		"COMMIT BLOCKED: hygiene failure",
	}, "\r\n")

	got := stripGitLineEndingWarnings(in)
	if strings.Contains(got, "will be replaced by") || strings.Contains(got, "original line endings") {
		t.Fatalf("line-ending noise survived stripping:\n%s", got)
	}
	if !strings.Contains(got, "warning: staged file foo.go has formatting drift") {
		t.Fatalf("non-CRLF warning must be preserved:\n%s", got)
	}
	if !strings.Contains(got, "COMMIT BLOCKED: hygiene failure") {
		t.Fatalf("refusal verdict must be preserved:\n%s", got)
	}

	// Fallback: if output is exclusively line-ending warnings, do not erase everything.
	onlyNoise := "warning: in the working copy of 'a.go', LF will be replaced by CRLF the next time Git touches it\n"
	if gotOnly := stripGitLineEndingWarnings(onlyNoise); gotOnly == "" {
		t.Fatal("stripGitLineEndingWarnings should preserve input when stripping would leave Detail empty")
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestTrimHookRefusedDetail_OversizedKeepsHeadStageAndTailVerdict(t *testing.T) {
	var b strings.Builder
	b.WriteString("🛡️  Running Companion-Aware Pre-Commit Check (fak)...\n")
	for i := 0; i < 400; i++ {
		fmt.Fprintf(&b, "pre-commit check line %03d — 🛡️ UTF-8 boundary probe ✅ passed cleanly\n", i)
	}
	b.WriteString("🛡️  Running Test-Lifecycle Check (a deleted or weakened test must be declared)...\n")
	b.WriteString("fak-testlint lifecycle: REFUSED — final tail verdict must survive truncation\n")

	raw := b.String()
	if len(raw) <= maxHookRefusedDetail {
		t.Fatalf("fixture must exceed maxHookRefusedDetail (%d), got %d", maxHookRefusedDetail, len(raw))
	}

	got := formatHookRefusedDetail(raw)
	if len(got) > maxHookRefusedDetail {
		t.Fatalf("len(Detail) = %d, exceeds maxHookRefusedDetail (%d)", len(got), maxHookRefusedDetail)
	}
	if !utf8.ValidString(got) {
		t.Fatal("truncated Detail is not valid UTF-8")
	}
	if !strings.HasPrefix(got, "[refusing hook: commit-msg]\n") {
		t.Fatalf("head lost refusing hook stage prefix:\n%.160s", got)
	}
	if !strings.Contains(got, "… [truncated ") {
		t.Fatalf("expected middle truncation marker in oversized Detail")
	}
	if !strings.Contains(got, "fak-testlint lifecycle: REFUSED — final tail verdict must survive truncation") {
		t.Fatalf("tail refusal verdict was lost:\n%s", got[len(got)-300:])
	}
}

// fak-test:runtime medium est=4s lane=default
func TestHookRefused_RealGitLongPreCommitThenCommitMsgRefusal(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git not on PATH")
	}
	repo := t.TempDir()
	initTempRepo(t, repo)
	hooksDir := filepath.Join(repo, ".git", "hooks")
	tempRepoGit(t, repo, "config", "core.hooksPath", filepath.ToSlash(hooksDir))
	writeTempRepoFile(t, filepath.Join(repo, "f.txt"), "seed\n")
	tempRepoGit(t, repo, "add", "--", "f.txt")
	tempRepoGit(t, repo, "commit", "-qm", "seed")

	writeTempRepoFile(t, filepath.Join(repo, "f.txt"), "updated\n")

	// pre-commit emits >3 KB of passing gate output and exits 0.
	var preScript strings.Builder
	preScript.WriteString("#!/bin/sh\n")
	preScript.WriteString("echo 'Running Companion-Aware Pre-Commit Check (fak)...'\n")
	for i := 0; i < 45; i++ {
		fmt.Fprintf(&preScript, "echo 'Gate %02d: boundary & hygiene scan passed across staged files with zero violations'\n", i)
	}
	preScript.WriteString("exit 0\n")
	preHook := filepath.Join(hooksDir, "pre-commit")
	writeTempRepoFile(t, preHook, preScript.String())
	if err := os.Chmod(preHook, 0o755); err != nil {
		t.Fatal(err)
	}

	// commit-msg runs second and refuses.
	msgHook := filepath.Join(hooksDir, "commit-msg")
	writeTempRepoFile(t, msgHook, "#!/bin/sh\necho 'Running Test-Lifecycle Check...' >&2\necho 'fak-testlint lifecycle: REFUSED (UNDECLARED TESTL_TEST_DELETED)' >&2\nexit 1\n")
	if err := os.Chmod(msgHook, 0o755); err != nil {
		t.Fatal(err)
	}

	res, err := Commit(context.Background(), Options{
		Dir:     repo,
		Paths:   []string{"f.txt"},
		Message: "fix(safecommit): witness commit-msg refusal after verbose pre-commit (fak safecommit)",
	})
	if err != nil {
		t.Fatalf("Commit: %v", err)
	}
	if res.Reason != ReasonHookRefused || res.Committed {
		t.Fatalf("want uncommitted %s, got reason=%q committed=%t", ReasonHookRefused, res.Reason, res.Committed)
	}
	if !strings.HasPrefix(res.Detail, "[refusing hook: commit-msg]\n") {
		t.Fatalf("expected [refusing hook: commit-msg] header, got:\n%.200s", res.Detail)
	}
	if !strings.Contains(res.Detail, "UNDECLARED TESTL_TEST_DELETED") {
		t.Fatalf("Detail hid commit-msg refusal behind pre-commit output:\n%s", res.Detail)
	}
}
