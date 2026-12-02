package safesync

import (
	"crypto/sha1"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

// ConceptStatusApplied is the receipt status for a clean union whose bytes were
// written to the worktree and recorded as a local merge commit. It is not a publish.
const ConceptStatusApplied = "APPLIED"

// ConceptApplyReceiptSchema versions the interrupted-state receipt file.
const ConceptApplyReceiptSchema = "fak.sync.concept-union-apply.v1"

const (
	conceptReceiptProgress  = "in-progress"
	conceptReceiptComplete  = "complete"
	conceptApplyReceiptFile = "apply.json"
)

// ConceptTreeIDs are the four tree ids the planner derived its plan from.
type ConceptTreeIDs struct {
	Base   string `json:"base"`
	Ours   string `json:"ours"`
	Theirs string `json:"theirs"`
	Index  string `json:"index"`
}

// conceptApplyEntry is one planned path and the blob it will hold, with its applied flag.
type conceptApplyEntry struct {
	Path    string        `json:"path"`
	Action  ConceptAction `json:"action"`
	Blob    string        `json:"blob"`
	Applied bool          `json:"applied"`
}

// conceptApplyReceipt is written before the first write and rewritten after each path.
type conceptApplyReceipt struct {
	Schema  string              `json:"schema"`
	Status  string              `json:"status"`
	Digest  string              `json:"digest"`
	Target  string              `json:"target_sha"`
	Head    string              `json:"head_sha,omitempty"`
	Entries []conceptApplyEntry `json:"entries"`
	// MergeCommit is the local merge commit the apply created. It is empty until the
	// commit exists, so a rerun knows whether the commit step still has to run.
	MergeCommit string `json:"merge_commit,omitempty"`
}

// conceptApplyOptions binds one guarded apply to its repository and receipt directory.
type conceptApplyOptions struct {
	enabled    bool
	Repo       string
	ReceiptDir string
	TargetSHA  string
	// Fault, when set, is consulted before each path is written. Tests inject a
	// failure here to interrupt the apply mid-way.
	Fault func(path string) error
}

// conceptBlobID is the Git blob object id of data, computed without Git.
func conceptBlobID(data []byte) string {
	h := sha1.New()
	fmt.Fprintf(h, "blob %d\x00", len(data))
	h.Write(data)
	return hex.EncodeToString(h.Sum(nil))
}

// describeConceptPlan returns the digest that pins a plan to its inputs, and the
// ordered entries the receipt will track. A delete has an empty blob id.
func describeConceptPlan(trees ConceptTreeIDs, resolutions []ConceptResolution, target string) (string, []conceptApplyEntry) {
	entries := make([]conceptApplyEntry, 0, len(resolutions))
	h := sha256.New()
	fmt.Fprintf(h, "%s|%s|%s|%s|%s\n", trees.Base, trees.Ours, trees.Theirs, trees.Index, target)
	for _, r := range resolutions {
		blob := ""
		if r.Action != ConceptDelete {
			blob = conceptBlobID(r.Data)
		}
		fmt.Fprintf(h, "%s|%s|%s\n", r.Path, r.Action, blob)
		entries = append(entries, conceptApplyEntry{Path: r.Path, Action: r.Action, Blob: blob})
	}
	return hex.EncodeToString(h.Sum(nil)), entries
}

// applyConceptUnion writes a clean plan's union bytes into the worktree and records them
// as a local merge commit with parents HEAD and the target. A durable in-progress
// receipt is written before the first write. Each path is marked applied after its
// write. The commit and its local readback come next, and the receipt is marked complete
// last. A rerun with an in-progress receipt resumes only when the planned inputs are
// unchanged. Otherwise it refuses with STALE_REF and writes nothing. The merge is
// published by the executor's publish step, not here.
func applyConceptUnion(trees ConceptTreeIDs, resolutions []ConceptResolution, opts conceptApplyOptions) (*ExecutionReceipt, error) {
	digest, entries := describeConceptPlan(trees, resolutions, opts.TargetSHA)
	data := map[string][]byte{}
	planned := map[string]bool{}
	for _, r := range resolutions {
		data[r.Path] = r.Data
		planned[r.Path] = true
	}
	if err := os.MkdirAll(opts.ReceiptDir, 0o755); err != nil {
		return nil, fmt.Errorf("concept apply receipt dir: %w", err)
	}
	receiptPath := filepath.Join(opts.ReceiptDir, conceptApplyReceiptFile)

	prior, err := readConceptApplyReceipt(receiptPath)
	if err != nil {
		return nil, err
	}
	var rec conceptApplyReceipt
	if prior != nil && prior.Status == conceptReceiptProgress {
		if prior.Digest != digest {
			return conceptRefusedReceipt(opts.TargetSHA, RefuseStaleRef, "inputs moved since the interrupted apply; interrupted receipt not resumed")
		}
		// The receipt's revisions are later passed to git. A leading dash would parse as
		// an option, so a receipt that carries one is refused before any git call.
		if !conceptRevOK(prior.Head) || (prior.MergeCommit != "" && !conceptRevOK(prior.MergeCommit)) {
			return conceptRefusedReceipt(opts.TargetSHA, RefuseUnresolved, "interrupted receipt carries an invalid head or merge commit; receipt not resumed")
		}
		rec = *prior
	} else {
		head, refusal := preflightConceptMerge(opts.Repo, trees, planned, opts.TargetSHA)
		if refusal != nil {
			return conceptRefusedReceipt(opts.TargetSHA, refusal.Code, refusal.Detail)
		}
		dirty, err := conceptWorktreeHits(opts.Repo, planned)
		if err != nil {
			return nil, err
		}
		if len(dirty) > 0 {
			return conceptRefusedReceipt(opts.TargetSHA, RefuseDirtyOverlap, "planned path(s) have uncommitted edits: "+strings.Join(dirty, ", "))
		}
		rec = conceptApplyReceipt{Schema: ConceptApplyReceiptSchema, Status: conceptReceiptProgress, Digest: digest, Target: opts.TargetSHA, Head: head, Entries: entries}
		if err := writeConceptApplyReceipt(receiptPath, rec); err != nil {
			return nil, err
		}
	}

	peers, err := conceptPeerPaths(opts.Repo, planned)
	if err != nil {
		return nil, err
	}
	peerBefore, err := snapshotFileBytes(opts.Repo, peers)
	if err != nil {
		return nil, fmt.Errorf("snapshot peer bytes: %w", err)
	}

	for i := range rec.Entries {
		e := &rec.Entries[i]
		if e.Applied {
			continue
		}
		if opts.Fault != nil {
			if ferr := opts.Fault(e.Path); ferr != nil {
				return &ExecutionReceipt{
					Schema: ExecuteReceiptSchema, Status: ExecuteStatusFailed, TargetSHA: opts.TargetSHA,
					Reason: "CONCEPT_APPLY_INTERRUPTED", Detail: fmt.Sprintf("apply interrupted at %s: %v; receipt left in-progress", e.Path, ferr),
				}, ferr
			}
		}
		if err := writeConceptPath(opts.Repo, e.Path, e.Action, data[e.Path]); err != nil {
			return nil, err
		}
		e.Applied = true
		if err := writeConceptApplyReceipt(receiptPath, rec); err != nil {
			return nil, err
		}
	}

	if rec.MergeCommit == "" {
		merge, err := commitConceptMerge(opts.Repo, rec.Head, opts.TargetSHA, rec.Entries, data, opts.ReceiptDir)
		if err != nil {
			return nil, err
		}
		rec.MergeCommit = merge
		if err := writeConceptApplyReceipt(receiptPath, rec); err != nil {
			return nil, err
		}
	}

	// Local readback: the merge commit must contain both the pre-apply HEAD and the
	// target, and peer dirty bytes outside the plan must be unchanged.
	contained := conceptIsAncestor(opts.Repo, rec.Head, rec.MergeCommit) && conceptIsAncestor(opts.Repo, opts.TargetSHA, rec.MergeCommit)
	peerAfter, err := snapshotFileBytes(opts.Repo, peers)
	if err != nil {
		return nil, fmt.Errorf("snapshot peer bytes after apply: %w", err)
	}
	preserved := verifySnapshotsEqual(peerBefore, peerAfter)
	receipt := &ExecutionReceipt{
		Schema: ExecuteReceiptSchema, Status: ConceptStatusApplied, TargetSHA: opts.TargetSHA,
		LocalCommitsContained: contained, PeerBytesPreserved: preserved, Pushed: false, NewHEAD: rec.MergeCommit, PreHead: rec.Head,
		Detail: fmt.Sprintf("%d path(s) merged into local commit %s (parents %s, %s); not published", len(rec.Entries), rec.MergeCommit, rec.Head, opts.TargetSHA),
	}
	if !contained {
		receipt.Status = ExecuteStatusFailed
		receipt.Reason = "LOCAL_COMMITS_NOT_CONTAINED"
		receipt.Detail = "merge commit does not contain the pre-apply HEAD and the target"
		return receipt, &ExecuteError{Reason: receipt.Reason, Detail: receipt.Detail}
	}
	if !preserved {
		receipt.Status = ExecuteStatusFailed
		receipt.Reason = "PEER_BYTES_CORRUPTED"
		receipt.Detail = "peer dirty bytes were modified during the apply"
		return receipt, &ExecuteError{Reason: receipt.Reason, Detail: receipt.Detail}
	}

	rec.Status = conceptReceiptComplete
	if err := writeConceptApplyReceipt(receiptPath, rec); err != nil {
		return nil, err
	}
	return receipt, nil
}

// conceptRevOK reports whether a receipt revision is safe to hand to git: it must be
// set and must not begin with a dash.
func conceptRevOK(rev string) bool {
	return rev != "" && !strings.HasPrefix(rev, "-")
}

// writeConceptPath writes or deletes one planned path inside the repository.
func writeConceptPath(repo, rel string, action ConceptAction, data []byte) error {
	if strings.HasPrefix(rel, "/") || strings.Contains(rel, "..") {
		return &ConceptRefusal{Code: RefuseInvalidPath, Path: rel, Detail: "path escapes the repository"}
	}
	dst := filepath.Join(repo, filepath.FromSlash(rel))
	if action == ConceptDelete {
		if err := os.Remove(dst); err != nil && !errors.Is(err, fs.ErrNotExist) {
			return err
		}
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	return os.WriteFile(dst, data, 0o644)
}

func readConceptApplyReceipt(path string) (*conceptApplyReceipt, error) {
	b, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var rec conceptApplyReceipt
	if err := json.Unmarshal(b, &rec); err != nil {
		return nil, fmt.Errorf("concept apply receipt %s: %w", path, err)
	}
	return &rec, nil
}

// writeConceptApplyReceipt replaces the receipt atomically. The temp file gets a unique
// name in the receipt directory, so two writers or a leftover file cannot collide on a
// fixed name.
func writeConceptApplyReceipt(path string, rec conceptApplyReceipt) error {
	b, err := json.MarshalIndent(rec, "", "  ")
	if err != nil {
		return err
	}
	f, err := os.CreateTemp(filepath.Dir(path), filepath.Base(path)+".*.tmp")
	if err != nil {
		return err
	}
	tmp := f.Name()
	if _, err := f.Write(append(b, '\n')); err != nil {
		_ = f.Close()
		_ = os.Remove(tmp)
		return err
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return nil
}
