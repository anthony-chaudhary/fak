package safesync

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// applyExecutor builds the guarded executor with the apply opt-in bound to receiptDir.
func applyExecutor(repo, receiptDir string, in *ConceptUnionInput, fault func(string) error) *PacketExecutor {
	return NewPacketExecutor(ExecuteOptions{
		Repo:              repo,
		ConceptUnion:      in,
		ConceptApply:      true,
		ConceptReceiptDir: receiptDir,
		conceptApplyFault: fault,
	})
}

// Regression (#14090 slice 6): a clean plan with the explicit apply opt-in writes the
// union bytes into the worktree and marks the receipt complete.
// Slice 7: the write is committed as a real merge commit with both parents, and the
// receipt records the merge SHA and the local readback. Nothing is published.
func TestConceptApplyWritesCleanPlanThroughExecutor(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	receiptDir := t.TempDir()
	receipt, err := applyExecutor(fx.dir, receiptDir, &fx.in, nil).Execute(context.Background(), fx.packet(t))
	if err != nil {
		t.Fatalf("apply: %v", err)
	}
	if receipt == nil || receipt.Status != ExecuteStatusExecuted {
		t.Fatalf("want EXECUTED receipt, got %+v", receipt)
	}
	if !receipt.Pushed || fx.remoteHead(t) != receipt.NewHEAD {
		t.Fatalf("clean merge must be published to the remote branch: pushed=%v remote=%s new=%s", receipt.Pushed, fx.remoteHead(t), receipt.NewHEAD)
	}
	requireFile(t, fx.dir, "docs/a.txt", "A2")
	requireFile(t, fx.dir, "docs/b.txt", "B2")
	rec := readApplyReceiptForTest(t, receiptDir)
	if rec.Status != conceptReceiptComplete {
		t.Fatalf("receipt status = %q, want complete", rec.Status)
	}
	if rec.MergeCommit == "" || rec.MergeCommit != receipt.NewHEAD {
		t.Fatalf("receipt merge commit %q must equal receipt NewHEAD %q", rec.MergeCommit, receipt.NewHEAD)
	}
}

// Regression: a write interrupted mid-apply leaves a durable in-progress receipt that
// records exactly which paths were applied. A rerun with unchanged inputs resumes and
// finishes without rewriting the applied path.
func TestConceptApplyResumesInterruptedReceipt(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	receiptDir := t.TempDir()
	injected := errors.New("injected crash before b.txt")
	_, err := applyExecutor(fx.dir, receiptDir, &fx.in, func(p string) error {
		if p == "docs/b.txt" {
			return injected
		}
		return nil
	}).Execute(context.Background(), fx.packet(t))
	if err == nil {
		t.Fatal("injected mid-apply failure must surface")
	}
	mid := readApplyReceiptForTest(t, receiptDir)
	if mid.Status != conceptReceiptProgress {
		t.Fatalf("interrupted receipt status = %q, want in-progress", mid.Status)
	}
	if !entryApplied(mid, "docs/a.txt") || entryApplied(mid, "docs/b.txt") {
		t.Fatalf("receipt must record a applied and b pending: %+v", mid.Entries)
	}
	if fx.headSHA(t) != fx.head {
		t.Fatal("an interrupted write must not move HEAD")
	}
	requireFile(t, fx.dir, "docs/a.txt", "A2")
	requireFile(t, fx.dir, "docs/b.txt", "b1")

	// Sentinel: an applied path must not be rewritten on resume.
	if err := os.WriteFile(filepath.Join(fx.dir, "docs", "a.txt"), []byte("SENTINEL"), 0o644); err != nil {
		t.Fatal(err)
	}
	receipt, err := applyExecutor(fx.dir, receiptDir, &fx.in, nil).Execute(context.Background(), fx.packet(t))
	if err != nil || receipt == nil || receipt.Status != ExecuteStatusExecuted {
		t.Fatalf("resume: receipt=%+v err=%v", receipt, err)
	}
	requireFile(t, fx.dir, "docs/a.txt", "SENTINEL")
	requireFile(t, fx.dir, "docs/b.txt", "B2")
	if rec := readApplyReceiptForTest(t, receiptDir); rec.Status != conceptReceiptComplete {
		t.Fatalf("resumed receipt status = %q, want complete", rec.Status)
	}
}

// Regression: an interrupted receipt is not resumed when the inputs moved. The rerun
// refuses with a typed STALE_REF and writes nothing for the pending path.
func TestConceptApplyRefusesResumeWhenInputsMoved(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	receiptDir := t.TempDir()
	_, _ = applyExecutor(fx.dir, receiptDir, &fx.in, func(p string) error {
		if p == "docs/b.txt" {
			return errors.New("injected")
		}
		return nil
	}).Execute(context.Background(), fx.packet(t))

	// Ours moves after the interrupted apply: a new commit on HEAD.
	if err := os.WriteFile(filepath.Join(fx.dir, "docs", "a.txt"), []byte("A3"), 0o644); err != nil {
		t.Fatal(err)
	}
	git(t, fx.dir, "commit", "-q", "-am", "ours moved")
	receipt, err := applyExecutor(fx.dir, receiptDir, &fx.in, nil).Execute(context.Background(), fx.packet(t))
	if err == nil || receipt == nil || receipt.Status != ExecuteStatusRefused || receipt.Reason != string(RefuseStaleRef) {
		t.Fatalf("want REFUSED STALE_REF on moved inputs, got receipt=%+v err=%v", receipt, err)
	}
	requireFile(t, fx.dir, "docs/b.txt", "b1")
}

// Regression (slice 7): a planned path with uncommitted peer edits is refused with
// DIRTY_WRITE_OVERLAP before any write, and HEAD does not move.
func TestConceptApplyRefusesDirtyPlannedPath(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	receiptDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(fx.dir, "docs", "a.txt"), []byte("peer edit"), 0o644); err != nil {
		t.Fatal(err)
	}
	receipt, err := applyExecutor(fx.dir, receiptDir, &fx.in, nil).Execute(context.Background(), fx.packet(t))
	if err == nil || receipt == nil || receipt.Reason != ReasonDirtyWriteOverlap {
		t.Fatalf("want DIRTY_WRITE_OVERLAP refusal, got receipt=%+v err=%v", receipt, err)
	}
	if fx.headSHA(t) != fx.head {
		t.Fatal("refusal must not move HEAD")
	}
	requireFile(t, fx.dir, "docs/a.txt", "peer edit")
}

// Regression (slice 7): theirs changes a path the plan does not cover. A merge commit
// would silently drop that change, so the apply refuses before any write.
func TestConceptApplyRefusesTheirsChangeOutsidePlan(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{extraInTheirs: true})
	receiptDir := t.TempDir()
	receipt, err := applyExecutor(fx.dir, receiptDir, &fx.in, nil).Execute(context.Background(), fx.packet(t))
	if err == nil || receipt == nil || receipt.Reason != string(RefuseOutsidePlan) {
		t.Fatalf("want %s refusal, got receipt=%+v err=%v", RefuseOutsidePlan, receipt, err)
	}
	if fx.headSHA(t) != fx.head {
		t.Fatal("refusal must not move HEAD")
	}
	requireFile(t, fx.dir, "docs/a.txt", "a1")
	if !strings.Contains(receipt.Detail, "docs/extra.txt") {
		t.Fatalf("refusal must name the uncovered path: %q", receipt.Detail)
	}
}

// Regression (slice 7): the concept apply path runs no build or test witness and commit
// verification waivers are not wired into the safesync packet path, so a packet that
// requires witnesses is
// refused before any write or push rather than reporting unrun checks as passed.
func TestConceptApplyRefusesUnacknowledgedVerificationDebt(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	receiptDir := t.TempDir()
	packet := fx.packet(t)
	packet.RequiredWitnesses = []string{"build check", "tests"}
	receipt, err := applyExecutor(fx.dir, receiptDir, &fx.in, nil).Execute(context.Background(), packet)
	if err == nil || receipt == nil || receipt.Reason != string(RefuseVerificationDebt) {
		t.Fatalf("want %s refusal, got receipt=%+v err=%v", RefuseVerificationDebt, receipt, err)
	}
	if fx.headSHA(t) != fx.head {
		t.Fatal("debt refusal must not move HEAD")
	}
	requireFile(t, fx.dir, "docs/a.txt", "a1")
	if _, statErr := os.Stat(receiptDir + string(filepath.Separator) + conceptApplyReceiptFile); statErr == nil {
		t.Fatal("debt refusal must write no apply receipt")
	}
}

// Regression (#14090 slice 6): a fault on the first path fires before any write, so the
// in-progress receipt must already exist on disk. A receipt written only after the first
// write would be missing here, and a crash could then leave bytes with no record.
func TestConceptApplyRecordsReceiptBeforeFirstWrite(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	receiptDir := t.TempDir()
	_, err := applyExecutor(fx.dir, receiptDir, &fx.in, func(p string) error {
		if p == "docs/a.txt" {
			return errors.New("injected crash before a.txt")
		}
		return nil
	}).Execute(context.Background(), fx.packet(t))
	if err == nil {
		t.Fatal("injected failure before the first write must surface")
	}
	rec := readApplyReceiptForTest(t, receiptDir)
	if rec.Status != conceptReceiptProgress {
		t.Fatalf("receipt status = %q, want in-progress", rec.Status)
	}
	if entryApplied(rec, "docs/a.txt") || entryApplied(rec, "docs/b.txt") {
		t.Fatalf("no path may be marked applied before the first write: %+v", rec.Entries)
	}
	requireFile(t, fx.dir, "docs/a.txt", "a1")
}

// remoteHead resolves the fixture's branch on the local bare origin.
func (r applyRepo) remoteHead(t *testing.T) string {
	t.Helper()
	return strings.TrimSpace(gitOutput(t, r.remote, "rev-parse", "refs/heads/"+r.branch))
}

// publishExecutor builds the guarded executor with the apply opt-in and a verification
// waiver hook. A nil waiver means no acknowledged obligation is configured.
func publishExecutor(repo, receiptDir string, in *ConceptUnionInput, waiver VerificationWaiverFunc) *PacketExecutor {
	return NewPacketExecutor(ExecuteOptions{
		Repo:               repo,
		ConceptUnion:       in,
		ConceptApply:       true,
		ConceptReceiptDir:  receiptDir,
		VerificationWaiver: waiver,
	})
}

// Regression (#14090 slice 8, DoD 4): a clean concept merge is published through the
// executor's SafePush. The remote branch then holds the merge commit, and the remote
// readback proves both parents are ancestors and every non-generated blob is preserved.
func TestConceptPublishPushesMergeAndReadsBackRemote(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	receipt, err := applyExecutor(fx.dir, t.TempDir(), &fx.in, nil).Execute(context.Background(), fx.packet(t))
	if err != nil {
		t.Fatalf("publish: %v", err)
	}
	if receipt.Status != ExecuteStatusExecuted || !receipt.Pushed {
		t.Fatalf("want EXECUTED pushed receipt, got %+v", receipt)
	}
	if got := fx.remoteHead(t); got != receipt.NewHEAD {
		t.Fatalf("remote %s = %s, want merge %s", fx.branch, got, receipt.NewHEAD)
	}
	rb := receipt.RemoteReadback
	if rb == nil || !rb.ParentsContained || !rb.BlobsPreserved || rb.BlobPaths != 2 {
		t.Fatalf("remote readback must verify parents and both blobs: %+v", rb)
	}
}

// Regression (#14090 slice 8, DoD 3): with required witnesses, an acknowledged waiver
// that fails to record must refuse VERIFICATION_DEBT_UNACKNOWLEDGED before push. The
// remote branch must not move.
func TestConceptPublishRefusesDebtWhenWaiverFails(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	packet := fx.packet(t)
	packet.RequiredWitnesses = []string{"build check", "tests"}
	waiverErr := errors.New("waiver hook refused")
	receipt, err := publishExecutor(fx.dir, t.TempDir(), &fx.in, func(context.Context, VerificationWaiverRequest) error {
		return waiverErr
	}).Execute(context.Background(), packet)
	if err == nil || receipt == nil || receipt.Reason != string(RefuseVerificationDebt) {
		t.Fatalf("want %s refusal, got receipt=%+v err=%v", RefuseVerificationDebt, receipt, err)
	}
	if receipt.Pushed || receipt.Status == ExecuteStatusExecuted {
		t.Fatalf("unacknowledged debt must not publish: %+v", receipt)
	}
	if got := fx.remoteHead(t); got != fx.head {
		t.Fatalf("remote %s moved to %s before an acknowledged waiver", fx.branch, got)
	}
	// The local apply moved HEAD to the merge before the waiver refused. The receipt must
	// record that HEAD went back to the pre-apply head, and the branch must not stay on
	// the unpublished merge.
	if receipt.PreHead != fx.head || receipt.HeadRestored != fx.head {
		t.Fatalf("receipt must record pre-apply head %s restored: pre=%q restored=%q", fx.head, receipt.PreHead, receipt.HeadRestored)
	}
	if got := strings.TrimSpace(gitOutput(t, fx.dir, "rev-parse", "HEAD")); got != fx.head {
		t.Fatalf("local HEAD %s after refused waiver, want pre-apply head %s", got, fx.head)
	}
	if !strings.Contains(receipt.Detail, "HEAD restored to "+fx.head) {
		t.Fatalf("receipt detail must name the restored head: %q", receipt.Detail)
	}
}

// Regression (#14090 slice 8, DoD 3): an acknowledged waiver binds the merge SHA and the
// deferred checks, then the merge proceeds to push. The receipt lists the checks as
// deferred and never reports them as run or passed.
func TestConceptPublishBindsMergeAndDefersChecks(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	packet := fx.packet(t)
	packet.RequiredWitnesses = []string{"build check", "tests"}
	var bound VerificationWaiverRequest
	receipt, err := publishExecutor(fx.dir, t.TempDir(), &fx.in, func(_ context.Context, req VerificationWaiverRequest) error {
		bound = req
		return nil
	}).Execute(context.Background(), packet)
	if err != nil {
		t.Fatalf("acknowledged waiver must proceed: %v", err)
	}
	if receipt.Status != ExecuteStatusExecuted || !receipt.Pushed {
		t.Fatalf("want EXECUTED pushed receipt, got %+v", receipt)
	}
	if bound.MergeSHA == "" || bound.MergeSHA != receipt.NewHEAD {
		t.Fatalf("waiver bound merge %q, want %q", bound.MergeSHA, receipt.NewHEAD)
	}
	const want = "build check,tests"
	if got := strings.Join(bound.Witnesses, ","); got != want {
		t.Fatalf("waiver bound witnesses %q, want %q", got, want)
	}
	if got := strings.Join(receipt.DeferredChecks, ","); got != want {
		t.Fatalf("receipt deferred checks %q, want %q", got, want)
	}
	if receipt.VerificationWaiver != ConceptVerificationWaiverKind {
		t.Fatalf("receipt waiver kind %q, want %q", receipt.VerificationWaiver, ConceptVerificationWaiverKind)
	}
	if !strings.Contains(receipt.Detail, "deferred (not run, not passed): build check, tests") {
		t.Fatalf("receipt must mark checks deferred, never passed: %q", receipt.Detail)
	}
	if got := fx.remoteHead(t); got != receipt.NewHEAD {
		t.Fatalf("remote %s = %s, want merge %s", fx.branch, got, receipt.NewHEAD)
	}
}

// Regression (#14090 slice 8): a remote branch that moved to a commit the merge does not
// contain must not be overwritten. The receipt reports no publish.
func TestConceptPublishRefusesDivergedRemote(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	peer := strings.TrimSpace(gitOutput(t, fx.dir, "commit-tree", strings.TrimSpace(gitOutput(t, fx.dir, "rev-parse", "HEAD^{tree}")), "-p", fx.head, "-m", "peer"))
	git(t, fx.dir, "push", "-q", "origin", peer+":refs/heads/"+fx.branch)
	receipt, err := applyExecutor(fx.dir, t.TempDir(), &fx.in, nil).Execute(context.Background(), fx.packet(t))
	if err == nil && receipt != nil && receipt.Status == ExecuteStatusExecuted {
		t.Fatalf("diverged remote must not report a publish: %+v", receipt)
	}
	if receipt != nil && receipt.Pushed {
		t.Fatalf("diverged remote must not be pushed: %+v", receipt)
	}
	if got := fx.remoteHead(t); got != peer {
		t.Fatalf("remote %s = %s, want the peer commit %s untouched", fx.branch, got, peer)
	}
}

// Regression (#14090 slice 8, DoD 3 negative readback): a remote branch whose non-generated
// blob differs from the planned bytes must fail readback. The check must not pass on a
// remote that holds the merge SHA but not the planned bytes.
func TestConceptReadbackRejectsMutatedRemoteBlob(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	// Plan before publish: after Execute the local trees have moved, so a late plan would
	// refuse with STALE_REF instead of exercising readback.
	plan, err := PlanConceptUnion(fx.in)
	if err != nil {
		t.Fatal(err)
	}
	e := applyExecutor(fx.dir, t.TempDir(), &fx.in, nil)
	receipt, err := e.Execute(context.Background(), fx.packet(t))
	if err != nil || receipt == nil || receipt.Status != ExecuteStatusExecuted {
		t.Fatalf("publish: receipt=%+v err=%v", receipt, err)
	}
	merge := &conceptMerge{Receipt: receipt}
	for _, r := range plan.Resolutions {
		if r.Action != ConceptDelete {
			tampered := r
			tampered.Data = []byte("TAMPERED planned bytes that the remote does not hold\n")
			merge.Paths = append(merge.Paths, tampered)
		}
	}
	if len(merge.Paths) == 0 {
		t.Fatal("fixture plan has no non-generated path to tamper with")
	}
	rb, rbErr := e.readBackConceptMerge(context.Background(), fx.branch, receipt.NewHEAD, merge)
	if rb == nil || rb.BlobPaths != len(merge.Paths) || rb.BlobPaths == 0 {
		t.Fatalf("readback did not exercise the blob check: rb=%+v paths=%d", rb, len(merge.Paths))
	}
	if rbErr == nil || rb.BlobsPreserved {
		t.Fatalf("readback must fail on a blob the remote does not hold: rb=%+v err=%v", rb, rbErr)
	}
	if !strings.Contains(rbErr.Error(), "does not hold the planned bytes") {
		t.Fatalf("readback failed for the wrong reason, want blob mismatch: %v", rbErr)
	}
}

// Regression (#14090 slice 8, DoD 3 negative readback): a published commit whose second
// parent is missing must fail readback. The remote holds a one-parent commit.
func TestConceptReadbackRejectsRemoteMissingParent(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	e := applyExecutor(fx.dir, t.TempDir(), &fx.in, nil)
	receipt, err := e.Execute(context.Background(), fx.packet(t))
	if err != nil || receipt == nil || receipt.Status != ExecuteStatusExecuted {
		t.Fatalf("publish: receipt=%+v err=%v", receipt, err)
	}
	tree := strings.TrimSpace(gitOutput(t, fx.dir, "rev-parse", receipt.NewHEAD+"^{tree}"))
	// The second parent exists locally, so the merge commit resolves both parents. Git
	// cannot publish a commit whose parent the remote lacks, so the missing-parent
	// condition is simulated by making the containment probe for that parent fail.
	second := strings.TrimSpace(gitOutput(t, fx.dir, "commit-tree", tree, "-p", fx.head, "-m", "second parent"))
	merged := strings.TrimSpace(gitOutput(t, fx.dir, "commit-tree", tree, "-p", fx.head, "-p", second, "-m", "merge"))
	git(t, fx.dir, "push", "-q", "-f", "origin", merged+":refs/heads/"+fx.branch)
	probe := func(ctx context.Context, repo string, args ...string) RunResult {
		if len(args) == 4 && args[0] == "merge-base" && args[1] == "--is-ancestor" && args[2] == second {
			return RunResult{Code: 1, Err: errors.New("simulated: remote lacks second parent")}
		}
		return RealRunner(ctx, repo, args...)
	}
	opts := ExecuteOptions{
		Repo:              fx.dir,
		ConceptUnion:      &fx.in,
		ConceptApply:      true,
		ConceptReceiptDir: t.TempDir(),
		Runner:            probe,
	}
	pe := NewPacketExecutor(opts)
	merge := &conceptMerge{Receipt: receipt}
	rb, rbErr := pe.readBackConceptMerge(context.Background(), fx.branch, merged, merge)
	if rbErr == nil {
		t.Fatalf("readback must fail when the merge commit's second parent is not on the remote: rb=%+v", rb)
	}
	if !strings.Contains(rbErr.Error(), "is not contained") {
		t.Fatalf("readback failed for the wrong reason, want parent containment: %v", rbErr)
	}
}
