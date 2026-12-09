package codetools

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/mddoc"
	"github.com/anthony-chaudhary/fak/internal/strmatch"
)

// mutation.go owns the side-effecting filesystem engines. They do not invoke a shell.
type writeEngine struct{ t *Toolset }

func (writeEngine) Caps() []abi.Capability { return nil }
func (writeEngine) WeightBearing() bool    { return false }
func (e writeEngine) Complete(ctx context.Context, c *abi.ToolCall) (*abi.Result, error) {
	in := bytesOf(ctx, c.Args)
	out, bad := e.t.Write(ctx, in)
	return result(ctx, c, in, out, bad, EngineWrite), nil
}

type editEngine struct{ t *Toolset }

func (editEngine) Caps() []abi.Capability { return nil }
func (editEngine) WeightBearing() bool    { return false }
func (e editEngine) Complete(ctx context.Context, c *abi.ToolCall) (*abi.Result, error) {
	in := bytesOf(ctx, c.Args)
	out, bad := e.t.Edit(ctx, in)
	return result(ctx, c, in, out, bad, EngineEdit), nil
}

type mutationResult struct {
	Path         string `json:"path"`
	Bytes        int    `json:"bytes"`
	Replacements int    `json:"replacements,omitempty"`
	Version      string `json:"version"`
	// Warnings are advisory post-mutation checks (today: Go formatting and
	// syntax). The mutation already published; a warning never refuses it.
	Warnings []string `json:"warnings,omitempty"`
}

func (t *Toolset) write(ctx context.Context, body []byte) ([]byte, bool) {
	RecordSubprocessAvoided()
	if r := canceled(ctx); r != nil {
		return r.JSON(), true
	}
	var a WriteArgs
	if r := decodeArgs(body, &a); r != nil {
		return r.JSON(), true
	}
	if r := a.Validate(); r != nil {
		return r.JSON(), true
	}
	if int64(len(a.Content)) > t.limits.MaxWriteBytes {
		return refuse(CodeTooLarge, "Write content exceeds byte bound").JSON(), true
	}
	initial, r := t.resolveMutation(a.FilePath)
	if r != nil {
		return r.JSON(), true
	}
	if r := fileAdmissionRefusal(initial.Rel); r != nil {
		return r.JSON(), true
	}
	return t.withMutationLock(initial.Key, func() ([]byte, bool) {
		target, r := t.resolveMutation(a.FilePath)
		if r != nil {
			return r.JSON(), true
		}
		if target.Key != initial.Key {
			return staleVersion("Write target identity changed before mutation")
		}
		return t.writeLocked(ctx, a, target)
	})
}

func (t *Toolset) writeLocked(ctx context.Context, a WriteArgs, target mutationTarget) ([]byte, bool) {
	info, statErr := os.Lstat(target.Abs)
	exists := statErr == nil
	if statErr != nil && !errors.Is(statErr, fs.ErrNotExist) {
		return refuse(CodeIO, statErr.Error()).JSON(), true
	}
	if exists && info.IsDir() {
		return refuse(CodeIsDir, "Write target is a directory").JSON(), true
	}
	if exists && info.Mode()&os.ModeSymlink != 0 {
		return refuse(CodeSymlinkEscape, "Write refuses a symlink target").JSON(), true
	}
	if a.Mode == "create" && exists {
		return refuse(CodeExists, "Write create target already exists").JSON(), true
	}
	if a.Mode == "overwrite" && !exists {
		return staleVersion("Write target no longer exists")
	}
	if a.Mode == "upsert" && exists && a.ExpectedVersion == "" {
		return staleVersion("Write upsert must present expected_version for an existing target")
	}
	if a.Mode == "upsert" && !exists && a.ExpectedVersion != "" {
		return staleVersion("Write target no longer exists")
	}

	var observed fileObservation
	if exists {
		var r *Refusal
		observed, r = observeFile(ctx, target.Abs, 0)
		if r != nil {
			return r.JSON(), true
		}
		if observed.Version != a.ExpectedVersion {
			return staleVersion("Write target changed since it was read")
		}
	}
	if r := canceled(ctx); r != nil {
		return r.JSON(), true
	}
	fresh, r := t.resolveMutation(a.FilePath)
	if r != nil {
		return r.JSON(), true
	}
	if fresh.Key != target.Key {
		return staleVersion("Write target identity changed before publication")
	}
	if exists {
		current, r := observeFile(ctx, fresh.Abs, 0)
		if r != nil {
			return r.JSON(), true
		}
		if current.Version != observed.Version {
			return staleVersion("Write target changed before publication")
		}
	} else if _, err := os.Lstat(fresh.Abs); err == nil {
		if a.Mode == "create" {
			return refuse(CodeExists, "Write create target already exists").JSON(), true
		}
		return staleVersion("Write target appeared before publication")
	} else if !errors.Is(err, fs.ErrNotExist) {
		return refuse(CodeIO, err.Error()).JSON(), true
	}
	if err := atomicReplace(fresh.Abs, []byte(a.Content), exists, 0); err != nil {
		if !exists && errors.Is(err, fs.ErrExist) {
			if a.Mode == "create" {
				return refuse(CodeExists, "Write create target already exists").JSON(), true
			}
			return staleVersion("Write target appeared before publication")
		}
		return refuse(CodeIO, err.Error()).JSON(), true
	}
	after, r := observeFile(context.WithoutCancel(ctx), fresh.Abs, 0)
	if r != nil {
		return r.JSON(), true
	}
	warnings := append(goSourceWarnings(fresh.Rel, []byte(a.Content)), commentHygieneWarnings(fresh.Rel, []byte(a.Content))...)
	warnings = append(warnings, markdownWarnings(fresh.Rel, []byte(a.Content), t.root)...)
	return okJSON(mutationResult{Path: fresh.Rel, Bytes: len(a.Content), Version: after.Version, Warnings: warnings}), false
}

func (t *Toolset) edit(ctx context.Context, body []byte) ([]byte, bool) {
	RecordSubprocessAvoided()
	if r := canceled(ctx); r != nil {
		return r.JSON(), true
	}
	var a EditArgs
	if r := decodeArgs(body, &a); r != nil {
		return r.JSON(), true
	}
	if r := a.Validate(); r != nil {
		return r.JSON(), true
	}
	initial, r := t.resolveMutation(a.FilePath)
	if r != nil {
		return r.JSON(), true
	}
	if r := fileAdmissionRefusal(initial.Rel); r != nil {
		return r.JSON(), true
	}
	return t.withMutationLock(initial.Key, func() ([]byte, bool) {
		target, r := t.resolveMutation(a.FilePath)
		if r != nil {
			return r.JSON(), true
		}
		if target.Key != initial.Key {
			return staleVersion("Edit target identity changed before mutation")
		}
		return t.editLocked(ctx, a, target)
	})
}

func (t *Toolset) editLocked(ctx context.Context, a EditArgs, target mutationTarget) ([]byte, bool) {
	info, err := os.Lstat(target.Abs)
	if errors.Is(err, fs.ErrNotExist) {
		return staleVersion("Edit target no longer exists")
	}
	if err != nil {
		return refuse(CodeIO, err.Error()).JSON(), true
	}
	if info.IsDir() {
		return refuse(CodeIsDir, "Edit target is a directory").JSON(), true
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return refuse(CodeSymlinkEscape, "Edit refuses a symlink target").JSON(), true
	}
	observed, r := observeFile(ctx, target.Abs, t.limits.MaxWriteBytes)
	if r != nil {
		return r.JSON(), true
	}
	if observed.Truncated {
		return refuse(CodeTooLarge, "Edit target exceeds byte bound").JSON(), true
	}
	if observed.Version != a.ExpectedVersion {
		return staleVersion("Edit target changed since it was read")
	}
	b := observed.Content
	if a.Section != "" {
		op := mddoc.EditOp(a.SectionOp)
		if op == "" {
			op = mddoc.OpReplace
		}
		next, _, err := mddoc.ApplySectionEdit(b, a.Section, op, a.NewString)
		if err != nil {
			return refuse(CodeEditConflict, err.Error()).JSON(), true
		}
		if int64(len(next)) > t.limits.MaxWriteBytes {
			return refuse(CodeTooLarge, "Edit result exceeds byte bound").JSON(), true
		}
		if r := canceled(ctx); r != nil {
			return r.JSON(), true
		}
		return t.finishEdit(ctx, a, target, info, observed, next, 1)
	}
	if a.StartLine > 0 {
		next, err := mddoc.ApplyLineRangeEdit(b, a.StartLine, a.EndLine, a.NewString)
		if err != nil {
			return refuse(CodeEditConflict, err.Error()).JSON(), true
		}
		if int64(len(next)) > t.limits.MaxWriteBytes {
			return refuse(CodeTooLarge, "Edit result exceeds byte bound").JSON(), true
		}
		if r := canceled(ctx); r != nil {
			return r.JSON(), true
		}
		return t.finishEdit(ctx, a, target, info, observed, next, 1)
	}
	oldBytes := []byte(a.OldString)
	newBytes := []byte(a.NewString)
	n := bytes.Count(b, oldBytes)
	if n == 0 {
		// Tolerant fallback. The dominant LLM edit failure is drift, not wrong
		// intent: the same block re-emitted with relative-indentation or
		// tabs-vs-spaces differences, or trailing whitespace trimmed. Exact match
		// always wins (this branch is unreachable when n >= 1); a UNIQUE
		// relative-indentation match is applied in place, and an ambiguous match
		// still refuses rather than guessing which occurrence the model meant.
		if tolerant, ok := strmatch.MatchAndReplaceRelativeIndent(string(b), a.OldString, a.NewString); ok {
			next := []byte(tolerant)
			if int64(len(next)) > t.limits.MaxWriteBytes {
				return refuse(CodeTooLarge, "Edit result exceeds byte bound").JSON(), true
			}
			return t.finishEdit(ctx, a, target, info, observed, next, 1)
		}
		if count, comparable := strmatch.RelativeIndentMatchCount(string(b), a.OldString); comparable && count >= 2 {
			r := refuse(CodeEditConflict, fmt.Sprintf("Edit old_string matched 0 exact bytes and %d relative-indentation-tolerant candidates; want exactly 1, so the edit is too ambiguous to apply; file not changed. Extend old_string with more unique surrounding context for one explicit Edit retry. If unresolved, stop; do not guess.", count)+nearestHint(string(b), a.OldString))
			populateZeroMatchConflict(r, string(b), a.OldString)
			return r.JSON(), true
		}
		r := refuse(CodeEditConflict, "Edit old_string matched 0 occurrences"+nearestHint(string(b), a.OldString)+"; file not changed. Read the same authorized file_path with bounded offset and limit around the intended edit; use the returned version as expected_version and current exact text with unique surrounding context for one explicit Edit retry. If unresolved, stop; do not guess or retry automatically.")
		populateZeroMatchConflict(r, string(b), a.OldString)
		return r.JSON(), true
	}
	if !a.ReplaceAll && n != 1 {
		lines := matchLineNumbers(b, oldBytes, 10)
		r := refuse(CodeEditConflict, fmt.Sprintf("Edit old_string matched %d occurrences at lines %v; want exactly 1; file not changed. Read the same authorized file_path with bounded offset and limit around the intended edit; use the returned version as expected_version and extend old_string with exact unique surrounding context for one explicit Edit retry. If unresolved, stop; do not guess or retry automatically.", n, lines))
		count := n
		r.MatchCount = &count
		r.MatchLines = lines
		if len(lines) > 0 {
			r.SuggestedOffset, r.SuggestedLimit = suggestedWindow(lines[0], a.OldString)
		}
		return r.JSON(), true
	}
	limit := 1
	repCount := 1
	if a.ReplaceAll {
		limit = -1
		repCount = n
	}
	newLen := len(b) + repCount*(len(newBytes)-len(oldBytes))
	if int64(newLen) > t.limits.MaxWriteBytes {
		return refuse(CodeTooLarge, "Edit result exceeds byte bound").JSON(), true
	}
	if r := canceled(ctx); r != nil {
		return r.JSON(), true
	}

	buf := AcquireBuffer(newLen)
	defer ReleaseBuffer(buf)

	w := 0
	rem := b
	for i := 0; limit < 0 || i < limit; i++ {
		idx := bytes.Index(rem, oldBytes)
		if idx < 0 {
			break
		}
		copy(buf[w:], rem[:idx])
		w += idx
		copy(buf[w:], newBytes)
		w += len(newBytes)
		rem = rem[idx+len(oldBytes):]
	}
	copy(buf[w:], rem)
	w += len(rem)
	next := buf[:w]

	return t.finishEdit(ctx, a, target, info, observed, next, repCount)
}

// finishEdit performs the shared publication tail for every admitted Edit: reject a
// changed workspace or file version observed since the read (the stale-version
// guard), atomically replace the bytes, then observe the result to return its new
// version. The exact-match path and the tolerant relative-indentation path converge
// here so neither can bypass the safety checks.
func (t *Toolset) finishEdit(ctx context.Context, a EditArgs, target mutationTarget, info fs.FileInfo, observed fileObservation, next []byte, repCount int) ([]byte, bool) {
	fresh, r := t.resolveMutation(a.FilePath)
	if r != nil {
		return r.JSON(), true
	}
	if fresh.Key != target.Key {
		return staleVersion("Edit target identity changed before publication")
	}
	current, r := observeFile(ctx, fresh.Abs, 0)
	if r != nil {
		return r.JSON(), true
	}
	if current.Version != observed.Version {
		return staleVersion("Edit target changed before publication")
	}

	if err := atomicReplace(fresh.Abs, next, true, info.Mode().Perm()); err != nil {
		return refuse(CodeIO, err.Error()).JSON(), true
	}
	after, r := observeFile(context.WithoutCancel(ctx), fresh.Abs, 0)
	if r != nil {
		return r.JSON(), true
	}
	warnings := append(goSourceWarnings(fresh.Rel, next), commentHygieneWarnings(fresh.Rel, addedEditLines(a.OldString, a.NewString))...)
	warnings = append(warnings, markdownWarnings(fresh.Rel, next, t.root)...)
	return okJSON(mutationResult{Path: fresh.Rel, Bytes: len(next), Replacements: repCount, Version: after.Version, Warnings: warnings}), false
}

func fileAdmissionRefusal(rel string) *Refusal {
	ext := filepath.Ext(rel)
	switch strings.ToLower(ext) {
	case ".bat", ".cmd", ".ps1", ".py", ".sh":
		return refuse(CodeFileAdmission, fmt.Sprintf("script extension %s refused by FILE_ADMISSION; use native Go tooling instead of .py/.ps1/.sh/.bat/.cmd scripts", ext))
	}
	return nil
}

// nearestHint renders a bounded, content-free location hint for an edit whose
// old_string matched nothing: the 1-based line of the best-matching region and a
// coarse similarity percentage. It names a LOCATION only — never file content —
// so the Refusal contract ("detail carries no content") holds, while a stale or
// wrong-revision old_string becomes actionable (re-read here) instead of a dead
// end. Returns "" when no comparable region exists.
func populateZeroMatchConflict(r *Refusal, content, oldString string) {
	zero := 0
	r.MatchCount = &zero
	if line, score, ok := strmatch.NearestLineHint(content, oldString); ok {
		r.NearestLine = line
		r.SimilarityPct = score
		r.SuggestedOffset, r.SuggestedLimit = suggestedWindow(line, oldString)
	}
}

func suggestedWindow(centerLine int, oldString string) (int, int) {
	offset := centerLine - 10
	if offset < 1 {
		offset = 1
	}
	limit := bytes.Count([]byte(oldString), []byte{'\n'}) + 21
	if limit < 30 {
		limit = 30
	}
	return offset, limit
}

func matchLineNumbers(content, needle []byte, maxLines int) []int {
	if len(needle) == 0 || maxLines <= 0 {
		return nil
	}
	var lines []int
	pos := 0
	line := 1
	for len(lines) < maxLines {
		idx := bytes.Index(content[pos:], needle)
		if idx < 0 {
			break
		}
		line += bytes.Count(content[pos:pos+idx], []byte{'\n'})
		lines = append(lines, line)
		step := idx + len(needle)
		line += bytes.Count(content[pos+idx:pos+step], []byte{'\n'})
		pos += step
	}
	return lines
}

func nearestHint(content, oldString string) string {
	line, score, ok := strmatch.NearestLineHint(content, oldString)
	if !ok {
		return ""
	}
	if score >= 100 {
		return fmt.Sprintf(" (an ordered line-content match exists near line %d, but not as one contiguous exact block; re-read there and use the returned exact text)", line)
	}
	return fmt.Sprintf(" (closest line-content match is near line %d, similarity ~%d%%, so old_string looks stale or from a different revision; re-read there)", line, score)
}

func staleVersion(detail string) ([]byte, bool) {
	return refuse(CodeStaleVersion, detail).JSON(), true
}

func atomicReplace(path string, body []byte, existed bool, perm fs.FileMode) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	f, err := os.CreateTemp(dir, ".fak-write-*")
	if err != nil {
		return err
	}
	tmp := f.Name()
	defer os.Remove(tmp)
	ok := false
	defer func() {
		if !ok {
			_ = f.Close()
		}
	}()
	if existed && perm != 0 {
		_ = f.Chmod(perm)
	}
	if _, err = f.Write(body); err == nil {
		err = f.Sync()
	}
	if closeErr := f.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		return err
	}
	if existed {
		if err = renameReplacing(tmp, path); err != nil {
			return err
		}
	} else {
		// Linking an already-synced temp file publishes a create atomically without the
		// overwrite-on-Rename race that would violate create-if-absent semantics.
		if err = os.Link(tmp, path); err != nil {
			return err
		}
		_ = os.Remove(tmp)
	}
	ok = true
	return nil
}
