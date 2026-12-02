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
// written to the worktree. It is not a commit or a publish.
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
	Entries []conceptApplyEntry `json:"entries"`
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

// applyConceptUnion writes a clean plan's union bytes into the worktree. A durable
// in-progress receipt is written before the first write. Each path is marked applied
// after its write, and the receipt is marked complete at the end. A rerun with an
// in-progress receipt resumes only when the planned inputs are unchanged. Otherwise it
// refuses with STALE_REF and writes nothing.
func applyConceptUnion(trees ConceptTreeIDs, resolutions []ConceptResolution, opts conceptApplyOptions) (*ExecutionReceipt, error) {
	digest, entries := describeConceptPlan(trees, resolutions, opts.TargetSHA)
	data := map[string][]byte{}
	for _, r := range resolutions {
		data[r.Path] = r.Data
	}
	if err := os.MkdirAll(opts.ReceiptDir, 0o755); err != nil {
		return nil, fmt.Errorf("concept apply receipt dir: %w", err)
	}
	receiptPath := filepath.Join(opts.ReceiptDir, conceptApplyReceiptFile)

	rec := conceptApplyReceipt{Schema: ConceptApplyReceiptSchema, Status: conceptReceiptProgress, Digest: digest, Target: opts.TargetSHA, Entries: entries}
	prior, err := readConceptApplyReceipt(receiptPath)
	if err != nil {
		return nil, err
	}
	if prior != nil && prior.Status == conceptReceiptProgress {
		if prior.Digest != digest {
			return conceptApplyRefused(opts, RefuseStaleRef, "inputs moved since the interrupted apply; interrupted receipt not resumed"), &ConceptRefusal{Code: RefuseStaleRef, Detail: "interrupted receipt digest differs"}
		}
		rec = *prior
	} else if err := writeConceptApplyReceipt(receiptPath, rec); err != nil {
		return nil, err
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

	rec.Status = conceptReceiptComplete
	if err := writeConceptApplyReceipt(receiptPath, rec); err != nil {
		return nil, err
	}
	return &ExecutionReceipt{
		Schema: ExecuteReceiptSchema, Status: ConceptStatusApplied, TargetSHA: opts.TargetSHA,
		Detail: fmt.Sprintf("%d path(s) written to the worktree; no commit or publish performed", len(rec.Entries)),
	}, nil
}

func conceptApplyRefused(opts conceptApplyOptions, code ConceptRefusalCode, detail string) *ExecutionReceipt {
	return &ExecutionReceipt{Schema: ExecuteReceiptSchema, Status: ExecuteStatusRefused, TargetSHA: opts.TargetSHA, Reason: string(code), Detail: detail}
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

// writeConceptApplyReceipt replaces the receipt atomically through a temp file.
func writeConceptApplyReceipt(path string, rec conceptApplyReceipt) error {
	b, err := json.MarshalIndent(rec, "", "  ")
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, append(b, '\n'), 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}
