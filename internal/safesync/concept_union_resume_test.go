package safesync

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// Regression (#14090 slice 9, reviewer probe): an interrupted concept apply leaves the
// planned bytes in the worktree. A rerun of the same packet must resume at the commit,
// not refuse DIRTY_WRITE_OVERLAP at step 1. The receipt directory is shared between the
// two runs, as it is in production (the default lives under the git directory).
func TestConceptUnionResumeAfterHookRefusal(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	receiptDir := t.TempDir()
	writeHook(t, fx.dir, "pre-commit", "#!/bin/sh\necho blocked by pre-commit fixture >&2\nexit 1\n")
	packet := fx.packet(t)

	first, err := applyExecutor(fx.dir, receiptDir, &fx.in, nil).Execute(context.Background(), packet)
	if err == nil || first == nil || first.Reason != string(RefuseCommitHook) {
		t.Fatalf("first run: want REFUSED %s, got %+v err=%v", RefuseCommitHook, first, err)
	}
	if got := fx.headSHA(t); got != fx.head {
		t.Fatalf("HEAD moved on the refused first run: %s want %s", got, fx.head)
	}
	requireFile(t, fx.dir, "docs/a.txt", "A2")

	if err := os.Remove(filepath.Join(fx.dir, ".git", "hooks", "pre-commit")); err != nil {
		t.Fatal(err)
	}
	writeHook(t, fx.dir, "pre-commit", "#!/bin/sh\nexit 0\n")

	second, err := applyExecutor(fx.dir, receiptDir, &fx.in, nil).Execute(context.Background(), packet)
	if err != nil {
		t.Fatalf("rerun of the same packet must resume, got err=%v receipt=%+v", err, second)
	}
	if second == nil || second.Status != ExecuteStatusExecuted || !second.Pushed {
		t.Fatalf("rerun: want EXECUTED and pushed, got %+v", second)
	}
	if got := fx.remoteHead(t); got != second.NewHEAD {
		t.Fatalf("remote head %s want resumed merge %s", got, second.NewHEAD)
	}
	requireFile(t, fx.dir, "docs/a.txt", "A2")
	requireFile(t, fx.dir, "docs/b.txt", "B2")
}

// Regression (#14090 slice 9): the resume exemption covers exactly the planned paths.
// Peer dirt, or a planned path whose bytes differ from the plan, still refuses at step 1.
func TestConceptUnionResumeKeepsOtherDirtRefused(t *testing.T) {
	t.Run("peer dirt outside the plan refuses", func(t *testing.T) {
		fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
		receiptDir := t.TempDir()
		writeHook(t, fx.dir, "pre-commit", "#!/bin/sh\nexit 1\n")
		packet := fx.packet(t)
		if _, err := applyExecutor(fx.dir, receiptDir, &fx.in, nil).Execute(context.Background(), packet); err == nil {
			t.Fatal("first run must refuse at the hook")
		}
		if err := os.WriteFile(filepath.Join(fx.dir, "docs", "peer.txt"), []byte("peer"), 0o644); err != nil {
			t.Fatal(err)
		}
		receipt, err := applyExecutor(fx.dir, receiptDir, &fx.in, nil).Execute(context.Background(), packet)
		if err == nil || receipt == nil || receipt.Reason != ReasonDirtyWriteOverlap {
			t.Fatalf("peer dirt must refuse DIRTY_WRITE_OVERLAP, got %+v err=%v", receipt, err)
		}
	})

	t.Run("planned path with bytes other than the plan refuses", func(t *testing.T) {
		fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
		receiptDir := t.TempDir()
		writeHook(t, fx.dir, "pre-commit", "#!/bin/sh\nexit 1\n")
		packet := fx.packet(t)
		if _, err := applyExecutor(fx.dir, receiptDir, &fx.in, nil).Execute(context.Background(), packet); err == nil {
			t.Fatal("first run must refuse at the hook")
		}
		if err := os.WriteFile(filepath.Join(fx.dir, "docs", "a.txt"), []byte("hand edit"), 0o644); err != nil {
			t.Fatal(err)
		}
		receipt, err := applyExecutor(fx.dir, receiptDir, &fx.in, nil).Execute(context.Background(), packet)
		if err == nil || receipt == nil || receipt.Reason != ReasonDirtyWriteOverlap {
			t.Fatalf("a planned path that differs from the plan must refuse DIRTY_WRITE_OVERLAP, got %+v err=%v", receipt, err)
		}
	})
}

// Regression (#14090 slice 9, DoD 3): a commit-msg hook that refuses stops the merge before
// the commit object and the ref update. HEAD and the remote stay on the base.
func TestConceptUnionCommitMsgRefusal(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	writeHook(t, fx.dir, "commit-msg", "#!/bin/sh\necho blocked by commit-msg fixture >&2\nexit 1\n")

	receipt, err := applyExecutor(fx.dir, t.TempDir(), &fx.in, nil).Execute(context.Background(), fx.packet(t))
	if err == nil {
		t.Fatal("failing commit-msg hook must refuse the concept merge")
	}
	if receipt == nil || receipt.Status != ExecuteStatusRefused || receipt.Reason != string(RefuseCommitHook) {
		t.Fatalf("want REFUSED %s, got %+v", RefuseCommitHook, receipt)
	}
	if receipt.Pushed {
		t.Fatal("refused commit-msg must not push")
	}
	if got := fx.headSHA(t); got != fx.head {
		t.Fatalf("HEAD moved despite refused commit-msg: %s want %s", got, fx.head)
	}
	if got := fx.remoteHead(t); got != fx.head {
		t.Fatalf("remote moved despite refused commit-msg: %s want %s", got, fx.head)
	}
}

// Regression (#14090 slice 9, DoD 3): a commit-msg hook may edit the message file in place,
// and the edited text is what the merge commit records.
func TestConceptUnionCommitMsgEditIsCommitted(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	writeHook(t, fx.dir, "commit-msg", "#!/bin/sh\necho 'Hook-Edit: committed-by-commit-msg' >> \"$1\"\nexit 0\n")

	receipt, err := applyExecutor(fx.dir, t.TempDir(), &fx.in, nil).Execute(context.Background(), fx.packet(t))
	if err != nil {
		t.Fatalf("passing commit-msg must publish: %v", err)
	}
	if receipt == nil || receipt.Status != ExecuteStatusExecuted || receipt.NewHEAD == "" {
		t.Fatalf("want EXECUTED with a merge commit, got %+v", receipt)
	}
	msg := gitOutput(t, fx.dir, "log", "-1", "--format=%B", receipt.NewHEAD)
	if !strings.Contains(msg, "Hook-Edit: committed-by-commit-msg") {
		t.Fatalf("the commit-msg edit must be committed, message was:\n%s", msg)
	}
	if !strings.Contains(msg, "Merge-Strategy: concept-union") {
		t.Fatalf("the planned message must survive the edit, message was:\n%s", msg)
	}
}

// Regression (#14090 slice 9, DoD 2): a commit hook that outlives its bounded timeout is
// killed and reported as CONCEPT_COMMIT_HOOK_TIMEOUT with status FAILED, not as a refusal.
// HEAD and the remote stay on the base.
func TestConceptUnionHookTimeoutIsDistinct(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	writeHook(t, fx.dir, "pre-commit", "#!/bin/sh\nsleep 120\nexit 0\n")
	ex := applyExecutor(fx.dir, t.TempDir(), &fx.in, nil)
	ex.opts.ConceptHookTimeout = 2 * time.Second

	start := time.Now()
	receipt, err := ex.Execute(context.Background(), fx.packet(t))
	elapsed := time.Since(start)
	if err == nil {
		t.Fatal("a timed-out pre-commit hook must fail the concept merge")
	}
	if receipt == nil || receipt.Status != ExecuteStatusFailed || receipt.Reason != string(RefuseHookTimeout) {
		t.Fatalf("want FAILED %s, got %+v", RefuseHookTimeout, receipt)
	}
	if elapsed > 90*time.Second {
		t.Fatalf("timed-out hook must be killed at its bound, took %s", elapsed)
	}
	if got := fx.headSHA(t); got != fx.head {
		t.Fatalf("HEAD moved on a timed-out hook: %s want %s", got, fx.head)
	}
	if got := fx.remoteHead(t); got != fx.head {
		t.Fatalf("remote moved on a timed-out hook: %s want %s", got, fx.head)
	}
}

// Regression (#14090 slice 9, DoD 4): a git without the hook subcommand is reported as
// CONCEPT_COMMIT_HOOK_UNAVAILABLE. It is not mistaken for a hook refusal, and it still
// fails closed. The classifier is exercised directly because the subcommand cannot be
// removed from the test git.
func TestConceptUnionHookUnavailableClassification(t *testing.T) {
	unknown := errors.New("git hook: exit status 1: git: 'hook' is not a git command. See 'git --help'.")
	err := classifyConceptHookError("pre-commit", time.Minute, unknown)
	if !errors.Is(err, errConceptHookUnavailable) || errors.Is(err, errConceptHookRefused) {
		t.Fatalf("unknown hook subcommand must classify as unavailable, got %v", err)
	}
	refused := classifyConceptHookError("pre-commit", time.Minute, errors.New("git hook: exit status 1: blocked"))
	if !errors.Is(refused, errConceptHookRefused) || errors.Is(refused, errConceptHookUnavailable) {
		t.Fatalf("a hook exit must classify as refused, got %v", refused)
	}
	timed := classifyConceptHookError("pre-commit", time.Minute, errConceptGitTimeout)
	if !errors.Is(timed, errConceptHookTimeout) || errors.Is(timed, errConceptHookRefused) {
		t.Fatalf("a git deadline must classify as timeout, got %v", timed)
	}
	if classifyConceptHookError("pre-commit", time.Minute, nil) != nil {
		t.Fatal("a passing hook must classify as nil")
	}
	if RefuseHookUnavailable == RefuseCommitHook || RefuseHookTimeout == RefuseCommitHook {
		t.Fatal("hook unavailable and timeout need their own codes")
	}
}

// Regression (#14090 slice 9, reviewer note): a peer-overlap concept packet classified
// owner-handoff-required is refused DIVERGED_OVERLAP on the concept path. It writes no
// receipt and moves no ref. The executor enforces this, and the CLI does not re-disposition
// a blocked packet, so the refusal is intended.
func TestConceptUnionPeerOverlapOwnerHandoffRefusesDiverged(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	receiptDir := t.TempDir()
	packet := fx.packet(t)
	packet.Disposition = DispositionOwnerHandoffRequired
	packet.Dispatchable = false

	receipt, err := applyExecutor(fx.dir, receiptDir, &fx.in, nil).Execute(context.Background(), packet)
	if err == nil || receipt == nil || receipt.Status != ExecuteStatusRefused || receipt.Reason != ReasonDivergedOverlap {
		t.Fatalf("owner-handoff concept packet must refuse DIVERGED_OVERLAP, got %+v err=%v", receipt, err)
	}
	if _, statErr := os.Stat(filepath.Join(receiptDir, conceptApplyReceiptFile)); !errors.Is(statErr, os.ErrNotExist) {
		t.Fatalf("a refused packet must not write an apply receipt, stat err=%v", statErr)
	}
	if got := fx.headSHA(t); got != fx.head {
		t.Fatalf("HEAD moved on a refused owner-handoff packet: %s want %s", got, fx.head)
	}
}

// MarkConceptPacket re-dispositions only allowed packets. A blocked packet is left alone so
// the executor refuses it with its own reason.
func TestMarkConceptPacket(t *testing.T) {
	cases := []struct {
		in, want Disposition
	}{
		{DispositionTrivialSuperset, DispositionSemanticConflictReview},
		{DispositionSafeDisjoint, DispositionSemanticConflictReview},
		{DispositionOwnerAuthorizedPathSuspend, DispositionSemanticConflictReview},
		{DispositionOwnerHandoffRequired, DispositionOwnerHandoffRequired},
		{DispositionWaitForOwner, DispositionWaitForOwner},
		{DispositionSemanticConflictReview, DispositionSemanticConflictReview},
	}
	for _, tc := range cases {
		pkt := &ReconciliationPacket{Disposition: tc.in, Dispatchable: true}
		MarkConceptPacket(pkt)
		if pkt.Disposition != tc.want {
			t.Fatalf("%s: got %s want %s", tc.in, pkt.Disposition, tc.want)
		}
		if tc.in != tc.want && pkt.Dispatchable {
			t.Fatalf("%s: a re-dispositioned concept packet is non-dispatchable", tc.in)
		}
	}
	MarkConceptPacket(nil)
}

// Regression (#14090 slice 9, reviewer finding): a crash after update-ref but before the receipt
// records MergeCommit leaves HEAD on the merge, the receipt in progress with no merge commit, and
// the real index still at the pre-apply tree. The rerun of the same packet must adopt that merge,
// publish it once and read it back. It must not refuse at the LocalHead check.
func TestConceptUnionResumeAfterRefMoveBeforeReceipt(t *testing.T) {
	fx, packet, receiptDir, merge := refMoveWindowFixture(t)
	if got := fx.remoteHead(t); got != fx.head {
		t.Fatalf("setup: remote must still be on the base before the rerun, got %s", got)
	}

	receipt, err := applyExecutor(fx.dir, receiptDir, &fx.in, nil).Execute(context.Background(), packet)
	if err != nil || receipt == nil || receipt.Status != ExecuteStatusExecuted || !receipt.Pushed {
		t.Fatalf("resume: want EXECUTED and pushed, got %+v err=%v", receipt, err)
	}
	if receipt.NewHEAD != merge {
		t.Fatalf("resume: adopted merge %s want the window merge %s", receipt.NewHEAD, merge)
	}
	if got := fx.headSHA(t); got != merge {
		t.Fatalf("resume: HEAD moved off the adopted merge: %s want %s", got, merge)
	}
	// The remote was on the base before the rerun, so the single push publishes the merge.
	if got := fx.remoteHead(t); got != merge {
		t.Fatalf("resume: remote %s want the adopted merge %s", got, merge)
	}
	rec := readApplyReceiptForTest(t, receiptDir)
	if rec.Status != conceptReceiptComplete || rec.MergeCommit != merge {
		t.Fatalf("resume: receipt must be complete with the adopted merge, got status=%s merge=%s", rec.Status, rec.MergeCommit)
	}
	requireFile(t, fx.dir, "docs/a.txt", "A2")
	requireFile(t, fx.dir, "docs/b.txt", "B2")
}

// Regression (#14090 slice 9): a HEAD that moved off the window to an unrelated commit, or to a
// merge whose tree is not the planned merged tree, is not adopted. It refuses PATHSPEC_RACE at the
// LocalHead check, pushes nothing and leaves the receipt in progress with no merge commit.
func TestConceptUnionResumeRefusesOtherHeadMoves(t *testing.T) {
	cases := map[string]func(t *testing.T, fx applyRepo) string{
		"unrelated commit": func(t *testing.T, fx applyRepo) string {
			return strings.TrimSpace(gitOutput(t, fx.dir, "commit-tree", "HEAD^{tree}", "-m", "unrelated"))
		},
		"merge with the base tree": func(t *testing.T, fx applyRepo) string {
			return strings.TrimSpace(gitOutput(t, fx.dir, "commit-tree", fx.head+"^{tree}", "-p", fx.head, "-p", fx.target, "-m", "wrong tree"))
		},
	}
	for name, moveHead := range cases {
		t.Run(name, func(t *testing.T) {
			fx, packet, receiptDir, _ := refMoveWindowFixture(t)
			git(t, fx.dir, "update-ref", "HEAD", moveHead(t, fx))

			receipt, err := applyExecutor(fx.dir, receiptDir, &fx.in, nil).Execute(context.Background(), packet)
			if err == nil || receipt == nil || receipt.Status != ExecuteStatusRefused || receipt.Reason != ReasonPathspecRace {
				t.Fatalf("HEAD moved to %s must refuse PATHSPEC_RACE, got %+v err=%v", name, receipt, err)
			}
			if receipt.Pushed {
				t.Fatal("a refused HEAD move must not push")
			}
			if got := fx.remoteHead(t); got != fx.head {
				t.Fatalf("remote moved on a refused HEAD move: %s want %s", got, fx.head)
			}
			if rec := readApplyReceiptForTest(t, receiptDir); rec.Status != conceptReceiptProgress || rec.MergeCommit != "" {
				t.Fatalf("a refused HEAD move must leave the receipt untouched, got status=%s merge=%s", rec.Status, rec.MergeCommit)
			}
		})
	}
}

// Regression (#14090 slice 9, reviewer note): a post-commit hook that fails or times out does not
// fail the merge, as in git. Its result is recorded as a note on the apply receipt and on the
// execution receipt. The merge is still published.
func TestConceptUnionPostCommitNoteIsRecorded(t *testing.T) {
	cases := []struct {
		name    string
		body    string
		code    string
		timeout time.Duration
	}{
		{"timeout", "#!/bin/sh\nsleep 120\nexit 0\n", "CONCEPT_POST_COMMIT_TIMEOUT", 2 * time.Second},
		{"non-zero exit", "#!/bin/sh\necho post-commit fixture failed >&2\nexit 1\n", "CONCEPT_POST_COMMIT_FAILED", 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
			receiptDir := t.TempDir()
			writeHook(t, fx.dir, "post-commit", tc.body)
			ex := applyExecutor(fx.dir, receiptDir, &fx.in, nil)
			if tc.timeout > 0 {
				ex.opts.ConceptHookTimeout = tc.timeout
			}

			start := time.Now()
			receipt, err := ex.Execute(context.Background(), fx.packet(t))
			elapsed := time.Since(start)
			if err != nil || receipt == nil || receipt.Status != ExecuteStatusExecuted || !receipt.Pushed {
				t.Fatalf("a post-commit failure is non-fatal: want EXECUTED and pushed, got %+v err=%v", receipt, err)
			}
			if tc.timeout > 0 && elapsed > 90*time.Second {
				t.Fatalf("timed-out post-commit hook must be killed at its bound, took %s", elapsed)
			}
			rec := readApplyReceiptForTest(t, receiptDir)
			if len(rec.Notes) != 1 || !strings.HasPrefix(rec.Notes[0], tc.code+":") {
				t.Fatalf("apply receipt must carry note %s, got %v", tc.code, rec.Notes)
			}
			if len(receipt.Notes) != 1 || !strings.HasPrefix(receipt.Notes[0], tc.code+":") {
				t.Fatalf("execution receipt must carry note %s, got %v", tc.code, receipt.Notes)
			}
			if got := fx.remoteHead(t); got != receipt.NewHEAD {
				t.Fatalf("merge must be published despite the post-commit note: remote %s want %s", got, receipt.NewHEAD)
			}
		})
	}
}

// refMoveWindowFixture builds the crash window of the concept apply. A real apply makes the
// merge, then the receipt is rewound to in-progress with no merge commit and the real index is
// reset to the pre-apply tree. That is the state after update-ref and before the index update and
// the receipt write. It returns the packet bound to the pre-move base, the receipt dir and the merge.
func refMoveWindowFixture(t *testing.T) (applyRepo, *ReconciliationPacket, string, string) {
	t.Helper()
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	receiptDir := t.TempDir()
	packet := fx.packet(t)

	plan, err := PlanConceptUnion(fx.in)
	if err != nil {
		t.Fatalf("setup: plan: %v", err)
	}
	applied, err := applyConceptUnion(plan.Trees, plan.Resolutions, conceptApplyOptions{
		enabled: true, Repo: fx.dir, ReceiptDir: receiptDir, TargetSHA: fx.target,
	})
	if err != nil || applied == nil || applied.NewHEAD == "" {
		t.Fatalf("setup: apply: %+v err=%v", applied, err)
	}
	merge := applied.NewHEAD

	receiptPath := filepath.Join(receiptDir, conceptApplyReceiptFile)
	rec, err := readConceptApplyReceipt(receiptPath)
	if err != nil || rec == nil {
		t.Fatalf("setup: read receipt: %v", err)
	}
	rec.Status = conceptReceiptProgress
	rec.MergeCommit = ""
	if err := writeConceptApplyReceipt(receiptPath, *rec); err != nil {
		t.Fatal(err)
	}
	git(t, fx.dir, "read-tree", merge+"^1")
	return fx, packet, receiptDir, merge
}
