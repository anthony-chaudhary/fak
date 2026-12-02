package safesync

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
)

// conceptApplyOptions binds the executor's apply opt-in and receipt location. The
// default receipt directory lives under the real git directory, which is resolved
// through Git because .git is a file in a linked worktree.
func (e *PacketExecutor) conceptApplyOptions() (*conceptApplyOptions, error) {
	dir := e.opts.ConceptReceiptDir
	if dir == "" && e.opts.ConceptApply {
		gitDir, err := gitConceptReader{dir: e.opts.Repo}.GitDir()
		if err != nil {
			return nil, err
		}
		dir = filepath.Join(gitDir, "fak-concept-union")
	}
	return &conceptApplyOptions{
		enabled:     e.opts.ConceptApply,
		Repo:        e.opts.Repo,
		ReceiptDir:  dir,
		HookTimeout: e.opts.ConceptHookTimeout,
		Fault:       e.opts.conceptApplyFault,
	}, nil
}

// conceptMerge is a clean concept union that the guard applied locally. The publish
// step needs it to push the merge commit and to read the published branch back.
type conceptMerge struct {
	// Receipt is the APPLIED receipt from the local apply. Its NewHEAD is the merge SHA.
	Receipt *ExecutionReceipt
	// Paths are the planned non-generated resolutions. Generated outputs are regenerated
	// and not byte-compared on readback.
	Paths []ConceptResolution
	// IndexTree is the index tree the plan was derived from. A refused publish restores
	// the real index to it, but only while the index still holds AppliedIndexTree.
	IndexTree string
	// AppliedIndexTree is the real index tree right after the local apply. The apply
	// updates the index entries for the planned paths, so it differs from IndexTree.
	// Any other index tree at refusal time means a peer staged changes in the window,
	// and the reset is skipped.
	AppliedIndexTree string
	// ReceiptPath is the apply receipt the local merge was recorded in. A refused publish
	// rewinds it to in-progress so the rerun recreates the merge.
	ReceiptPath string
}

// guardConceptUnion runs the read-only concept union planner before any executor
// write. A planner refusal is returned as a REFUSED receipt carrying the typed
// ConceptRefusal code. A clean plan is refused CONCEPT_APPLY_UNSUPPORTED unless the
// operator opted in to apply. Required witnesses are refused before any write unless a
// verification waiver hook is configured; the hook itself is consulted with the merge
// SHA by the publish step. With the opt-in, the clean plan's bytes are written to the
// worktree through applyConceptUnion, which keeps an interrupted-state receipt.
// A nil merge with a nil or error receipt means nothing was applied.
func guardConceptUnion(in *ConceptUnionInput, targetSHA string, apply *conceptApplyOptions, requiredWitnesses []string, waiver VerificationWaiverFunc) (*ExecutionReceipt, *conceptMerge, error) {
	if in == nil {
		return nil, nil, nil
	}
	plan, err := PlanConceptUnion(*in)
	if err != nil {
		var refusal *ConceptRefusal
		if !errors.As(err, &refusal) {
			return nil, nil, err
		}
		receipt, rerr := conceptRefusedReceipt(targetSHA, refusal.Code, refusal.Error())
		return receipt, nil, rerr
	}
	if apply == nil || !apply.enabled {
		receipt, rerr := conceptRefusedReceipt(targetSHA, RefuseApplyUnsupported,
			"clean concept union plan; writing it needs the explicit --concept-apply opt-in")
		return receipt, nil, rerr
	}
	if len(requiredWitnesses) > 0 && waiver == nil {
		receipt, rerr := conceptRefusedReceipt(targetSHA, RefuseVerificationDebt, fmt.Sprintf(
			"packet requires witnesses %s and no acknowledged verification waiver is configured; nothing is written or pushed with unrun checks",
			strings.Join(requiredWitnesses, ", ")))
		return receipt, nil, rerr
	}
	opts := *apply
	opts.TargetSHA = targetSHA
	receipt, err := applyConceptUnion(plan.Trees, plan.Resolutions, opts)
	if receipt == nil && err != nil {
		return nil, nil, err
	}
	if receipt != nil && (receipt.Status == ExecuteStatusRefused || receipt.Status == ExecuteStatusFailed) {
		return receipt, nil, &ExecuteError{Reason: receipt.Reason, Detail: receipt.Detail}
	}
	if err != nil {
		return receipt, nil, err
	}
	// Record the index as the apply left it. An empty value makes the publish refusal
	// fail closed: the index is then left alone rather than reset without a baseline.
	appliedTree, _ := gitConceptReader{dir: apply.Repo}.IndexTree()
	kinds := make(map[string]ConceptPathKind, len(in.Paths))
	for _, spec := range in.Paths {
		kinds[spec.Path] = spec.Kind
	}
	var published []ConceptResolution
	for _, r := range plan.Resolutions {
		if kinds[r.Path] != ConceptGenerated {
			published = append(published, r)
		}
	}
	return receipt, &conceptMerge{
		Receipt:          receipt,
		Paths:            published,
		IndexTree:        plan.Trees.Index,
		AppliedIndexTree: appliedTree,
		ReceiptPath:      filepath.Join(apply.ReceiptDir, conceptApplyReceiptFile),
	}, nil
}

func conceptRefusedReceipt(targetSHA string, code ConceptRefusalCode, detail string) (*ExecutionReceipt, error) {
	receipt := &ExecutionReceipt{
		Schema:    ExecuteReceiptSchema,
		Status:    ExecuteStatusRefused,
		TargetSHA: targetSHA,
		Reason:    string(code),
		Detail:    detail,
	}
	return receipt, &ExecuteError{Reason: string(code), Detail: detail}
}

// conceptFailedReceipt is the receipt for a concept apply that could not reach a verdict,
// such as a commit hook killed at its timeout. It is FAILED rather than REFUSED, and it
// still fails closed: nothing is committed past the unfinished step and nothing is pushed.
func conceptFailedReceipt(targetSHA string, code ConceptRefusalCode, detail string) (*ExecutionReceipt, error) {
	receipt := &ExecutionReceipt{
		Schema:    ExecuteReceiptSchema,
		Status:    ExecuteStatusFailed,
		TargetSHA: targetSHA,
		Reason:    string(code),
		Detail:    detail,
	}
	return receipt, &ExecuteError{Reason: string(code), Detail: detail}
}

// MarkConceptPacket records the operator's --concept-union opt-in on a packet. The
// concept path accepts only semantic-conflict-review, so an allowed disposition
// (trivial-superset, safe-disjoint or owner-authorized-path-suspend) is re-dispositioned
// to it. The planner and the hook-running merge remain the write gates. A packet already
// blocked (owner-handoff-required, wait-for-owner) is left unchanged, so the executor
// refuses it with its own reason.
func MarkConceptPacket(pkt *ReconciliationPacket) {
	if pkt == nil || !isAllowedDisposition(pkt.Disposition) {
		return
	}
	pkt.Disposition = DispositionSemanticConflictReview
	pkt.Dispatchable = false
}

// dropPaths returns paths without the entries named in drop, compared slash-normalized.
func dropPaths(paths []string, drop map[string]bool) []string {
	if len(drop) == 0 {
		return paths
	}
	out := make([]string, 0, len(paths))
	for _, p := range paths {
		if !drop[filepath.ToSlash(p)] {
			out = append(out, p)
		}
	}
	return out
}

// ConceptVerificationWaiverKind is the waiver kind recorded for a concept merge that
// defers required witnesses. The native waiver hook receives it as the --waiver value.
const ConceptVerificationWaiverKind = "concept-verification-debt"

// VerificationWaiverRequest names the local merge commit and the witnesses it defers.
type VerificationWaiverRequest struct {
	MergeSHA  string
	Witnesses []string
	Kind      string
}

// VerificationWaiverFunc records an acknowledged verification waiver for a merge commit.
// A nil return means the obligation is acknowledged and durably recorded. Any error
// means it is not, and the merge is refused before push.
type VerificationWaiverFunc func(ctx context.Context, req VerificationWaiverRequest) error

// executeConceptUnion runs the concept path. The guard plans, checks the opt-in and the
// waiver, then applies the merge locally. A clean apply is published by publishConceptMerge.
func (e *PacketExecutor) executeConceptUnion(ctx context.Context, packet *ReconciliationPacket, apply *conceptApplyOptions, branch string) (*ExecutionReceipt, error) {
	// The plan runs against the adoption input when an interrupted apply left HEAD on its merge.
	in := e.opts.ConceptUnion
	if adopt := e.conceptAdoptionInput(packet, apply); adopt != nil {
		in = adopt
	}
	refusal, merge, err := guardConceptUnion(in, packet.TargetSHA, apply, packet.RequiredWitnesses, e.opts.VerificationWaiver)
	if merge == nil {
		return refusal, err
	}
	return e.publishConceptMerge(ctx, packet, branch, merge)
}

// publishConceptMerge is the publish step for a local concept merge. It binds the merge
// SHA and any deferred checks to the waiver, pushes with SafePush, and reads the remote
// branch back. Deferred checks are recorded as deferred and never run or reported passed.
func (e *PacketExecutor) publishConceptMerge(ctx context.Context, packet *ReconciliationPacket, branch string, merge *conceptMerge) (*ExecutionReceipt, error) {
	run := e.opts.Runner
	repo := e.opts.Repo
	receipt := merge.Receipt
	mergeSHA := receipt.NewHEAD

	var deferred []string
	if len(packet.RequiredWitnesses) > 0 {
		deferred = append([]string(nil), packet.RequiredWitnesses...)
		req := VerificationWaiverRequest{MergeSHA: mergeSHA, Witnesses: deferred, Kind: ConceptVerificationWaiverKind}
		if err := e.opts.VerificationWaiver(ctx, req); err != nil {
			// The local apply already moved HEAD to the merge. Move it back to the
			// pre-apply head with a compare-and-swap on the merge, so no unpublished
			// merge stays on the branch. The planned bytes remain as uncommitted edits.
			restored, rerr := e.restoreConceptHead(ctx, receipt.PreHead, mergeSHA)
			// The receipt still names the refused merge as complete. Rewind it, and the index
			// it staged, so the acknowledged rerun recreates the merge instead of reusing it.
			var werr error
			if rerr == nil {
				werr = e.rewindConceptReceipt(ctx, merge)
			}
			refused := &ExecutionReceipt{
				Schema:                ExecuteReceiptSchema,
				Status:                ExecuteStatusRefused,
				LocalCommitsContained: receipt.LocalCommitsContained,
				PeerBytesPreserved:    receipt.PeerBytesPreserved,
				TargetSHA:             packet.TargetSHA,
				NewHEAD:               mergeSHA,
				PreHead:               receipt.PreHead,
				HeadRestored:          restored,
				Reason:                string(RefuseVerificationDebt),
				Detail: fmt.Sprintf("verification debt for %s not acknowledged (%s): %v; local merge %s is not pushed",
					strings.Join(deferred, ", "), ConceptVerificationWaiverKind, err, mergeSHA),
			}
			if rerr != nil {
				refused.Detail += fmt.Sprintf("; HEAD restore to %s failed, branch still on the unpublished merge: %v", receipt.PreHead, rerr)
			} else {
				refused.Detail += fmt.Sprintf("; HEAD restored to %s", restored)
			}
			var stale *ConceptRefusal
			switch {
			case errors.As(werr, &stale) && stale.Code == RefuseStaleIndex:
				refused.Detail += fmt.Sprintf("; %s: %s; index and receipt left untouched, the rerun refuses until the index is repaired", stale.Code, stale.Detail)
			case werr != nil:
				refused.Detail += fmt.Sprintf("; receipt rewind failed, the rerun will refuse until it is repaired: %v", werr)
			}
			return refused, &ExecuteError{Reason: refused.Reason, Detail: refused.Detail}
		}
	}

	pushRes, pushErr := SafePush(ctx, PushOptions{
		Repo:           repo,
		Remote:         e.opts.Remote,
		Branch:         branch,
		SourceRef:      mergeSHA,
		TargetRef:      "refs/heads/" + branch,
		MaxRetries:     e.opts.MaxPushRetries,
		VelocityBudget: e.opts.PushVelocityBudget,
		Runner:         run,
		Now:            e.opts.Now,
	})
	if pushErr != nil || !pushRes.Pushed {
		failed := &ExecutionReceipt{
			Schema:                ExecuteReceiptSchema,
			Status:                ExecuteStatusFailed,
			LocalCommitsContained: receipt.LocalCommitsContained,
			PeerBytesPreserved:    receipt.PeerBytesPreserved,
			TargetSHA:             packet.TargetSHA,
			NewHEAD:               mergeSHA,
			DeferredChecks:        deferred,
			VerificationWaiver:    waiverKindIf(deferred),
			Reason:                pushRes.Reason,
			Detail:                "push of concept merge failed; local merge retained, nothing published",
		}
		if failed.Reason == "" {
			failed.Reason = "PUSH_FAILED"
		}
		if pushErr != nil {
			failed.Detail = fmt.Sprintf("push of concept merge failed: %v", pushErr)
		}
		return failed, &ExecuteError{Reason: failed.Reason, Detail: failed.Detail}
	}

	rb, rbErr := e.readBackConceptMerge(ctx, branch, mergeSHA, merge)
	receipt.Pushed = true
	receipt.DeferredChecks = deferred
	receipt.VerificationWaiver = waiverKindIf(deferred)
	receipt.RemoteReadback = rb
	receipt.Status = ExecuteStatusExecuted
	receipt.Detail = fmt.Sprintf("%d path(s) merged as %s and published to %s/%s", len(merge.Paths), mergeSHA, e.opts.Remote, branch)
	if len(deferred) > 0 {
		receipt.Detail += "; deferred (not run, not passed): " + strings.Join(deferred, ", ")
	}
	if rbErr != nil || !rb.ParentsContained || !rb.BlobsPreserved {
		receipt.Status = ExecuteStatusFailed
		receipt.Reason = "REMOTE_READBACK_MISMATCH"
		receipt.Detail = fmt.Sprintf("published %s but remote readback failed: %v", mergeSHA, rbErr)
		return receipt, fmt.Errorf("remote readback failed: %s", receipt.Detail)
	}
	return receipt, nil
}

// boundedRunner gives every git call in a readback or restore its own conceptGitTimeout,
// so a wedged remote cannot hang the publish step.
func boundedRunner(run Runner) Runner {
	return func(ctx context.Context, repo string, args ...string) RunResult {
		cctx, cancel := context.WithTimeout(ctx, conceptGitTimeout)
		defer cancel()
		return run(cctx, repo, args...)
	}
}

// restoreConceptHead moves the branch from the local merge back to the pre-apply head.
// The update is a compare-and-swap on the merge SHA, so a branch that moved since the
// apply is not overwritten. It returns the head it restored.
func (e *PacketExecutor) restoreConceptHead(ctx context.Context, pre, merge string) (string, error) {
	if !conceptRevOK(pre) {
		return "", fmt.Errorf("pre-apply head %q is not a usable revision", pre)
	}
	run := boundedRunner(e.opts.Runner)
	if _, err := checked(ctx, run, e.opts.Repo, "update-ref", "-m", "fak concept merge: waiver refused, restore pre-apply head", "HEAD", pre, merge); err != nil {
		return "", err
	}
	return pre, nil
}

// rewindConceptReceipt undoes the local merge record after a refused publish. The apply
// updated the real index entries for the planned paths and marked the receipt complete
// with the merge SHA. Both are reset so the rerun recreates the merge. The index is reset
// with read-tree of the plan-time index tree only when the real index still holds the tree
// the apply left (AppliedIndexTree). A peer that staged changes inside the refusal window
// changes that tree, so the reset is skipped. The index and receipt are then left untouched
// and STALE_INDEX is returned. Worktree bytes are never touched.
func (e *PacketExecutor) rewindConceptReceipt(ctx context.Context, merge *conceptMerge) error {
	if merge.ReceiptPath == "" {
		return nil
	}
	run := boundedRunner(e.opts.Runner)
	current, err := checked(ctx, run, e.opts.Repo, "write-tree")
	if err != nil {
		return &ConceptRefusal{Code: RefuseStaleIndex, Detail: fmt.Sprintf("index tree unreadable, not reset: %v", err)}
	}
	if now := strings.TrimSpace(string(current)); merge.AppliedIndexTree == "" || now != merge.AppliedIndexTree {
		return &ConceptRefusal{Code: RefuseStaleIndex, Detail: fmt.Sprintf("index tree is %s, the apply left %s; a peer changed the index during the refusal window, not reset", now, merge.AppliedIndexTree)}
	}
	if merge.IndexTree != "" {
		if _, err := checked(ctx, run, e.opts.Repo, "read-tree", merge.IndexTree); err != nil {
			return fmt.Errorf("restore index to %s: %w", merge.IndexTree, err)
		}
	}
	rec, err := readConceptApplyReceipt(merge.ReceiptPath)
	if err != nil {
		return err
	}
	if rec == nil {
		return nil
	}
	rec.Status = conceptReceiptProgress
	rec.MergeCommit = ""
	return writeConceptApplyReceipt(merge.ReceiptPath, *rec)
}

// readBackConceptMerge checks the published branch independently of the push. The remote
// head is asked from the remote with ls-remote, never from a remote-tracking ref that the
// push may have moved. The exact branch is then fetched into a private ref, and the fetch
// error is checked. Both parents of the merge must be ancestors of the fetched head, and
// each non-generated planned path must hold exactly the planned bytes. Any failed check
// returns an error with the readback so far.
func (e *PacketExecutor) readBackConceptMerge(ctx context.Context, branch, mergeSHA string, merge *conceptMerge) (*RemoteReadback, error) {
	run := boundedRunner(e.opts.Runner)
	repo := e.opts.Repo
	remoteRef := "refs/heads/" + branch
	rb := &RemoteReadback{Ref: e.opts.Remote + "/" + branch, BlobPaths: len(merge.Paths)}

	ls := run(ctx, repo, "ls-remote", e.opts.Remote, remoteRef)
	if ls.Err != nil || ls.Code != 0 {
		return rb, fmt.Errorf("ls-remote %s %s failed (code %d): %v %s", e.opts.Remote, remoteRef, ls.Code, ls.Err, strings.TrimSpace(string(ls.Stderr)))
	}
	remoteSHA := ""
	for _, line := range strings.Split(strings.TrimSpace(string(ls.Stdout)), "\n") {
		if f := strings.Fields(line); len(f) == 2 && f[1] == remoteRef {
			remoteSHA = f[0]
			break
		}
	}
	if remoteSHA == "" {
		return rb, fmt.Errorf("remote %s has no %s", e.opts.Remote, remoteRef)
	}
	rb.RemoteSHA = remoteSHA
	if remoteSHA != mergeSHA {
		return rb, fmt.Errorf("remote %s is %s, want merge %s", remoteRef, remoteSHA, mergeSHA)
	}

	// The fetched copy lives under a private name keyed by the merge SHA. A stale copy is
	// overwritten by the forced fetch, and the copy is removed after the readback.
	tmp := "refs/fak/concept-readback/" + mergeSHA
	defer func() {
		// Removal is best effort. A leftover private ref is overwritten by the next readback.
		_ = run(ctx, repo, "update-ref", "-d", tmp)
	}()
	fetch := run(ctx, repo, "fetch", "--no-tags", "--quiet", e.opts.Remote, "+"+remoteRef+":"+tmp)
	if fetch.Err != nil || fetch.Code != 0 {
		return rb, fmt.Errorf("fetch %s %s failed (code %d): %v %s", e.opts.Remote, remoteRef, fetch.Code, fetch.Err, strings.TrimSpace(string(fetch.Stderr)))
	}
	fetched, err := rev(ctx, run, repo, tmp)
	if err != nil {
		return rb, fmt.Errorf("resolve fetched %s: %w", tmp, err)
	}
	if fetched != remoteSHA {
		return rb, fmt.Errorf("fetched %s is %s, ls-remote said %s", remoteRef, fetched, remoteSHA)
	}

	rb.ParentsContained = true
	for i := 1; i <= 2; i++ {
		parent, err := rev(ctx, run, repo, mergeSHA+"^"+fmt.Sprint(i))
		if err != nil {
			return rb, fmt.Errorf("resolve parent %d of %s: %w", i, mergeSHA, err)
		}
		if mb := run(ctx, repo, "merge-base", "--is-ancestor", parent, tmp); mb.Err != nil || mb.Code != 0 {
			rb.ParentsContained = false
		}
	}
	if !rb.ParentsContained {
		return rb, fmt.Errorf("a parent of %s is not contained in %s", mergeSHA, remoteRef)
	}

	rb.BlobsPreserved = true
	badPath := ""
	for _, r := range merge.Paths {
		got, gerr := rev(ctx, run, repo, tmp+":"+r.Path)
		if r.Action == ConceptDelete {
			if gerr == nil {
				rb.BlobsPreserved = false
				badPath = r.Path
				break
			}
			continue
		}
		if gerr != nil || got != conceptBlobID(r.Data) {
			rb.BlobsPreserved = false
			badPath = r.Path
			break
		}
	}
	if !rb.BlobsPreserved {
		return rb, fmt.Errorf("remote %s does not hold the planned bytes for %s", remoteRef, badPath)
	}
	return rb, nil
}

// waiverKindIf names the waiver kind only when checks were deferred.
func waiverKindIf(deferred []string) string {
	if len(deferred) == 0 {
		return ""
	}
	return ConceptVerificationWaiverKind
}
