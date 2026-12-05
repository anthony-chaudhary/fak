package safesync

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/sysproc"
)

// Refusals added with the merge-commit apply (#14090 slice 7). They are closed codes
// like the planner's, so a receipt never carries free text as its reason.
const (
	// RefuseOutsidePlan: theirs changed a path the union plan does not cover. A merge
	// commit would drop that change, so the apply refuses before any write.
	RefuseOutsidePlan ConceptRefusalCode = "THEIRS_OUTSIDE_PLAN"
	// RefuseVerificationDebt: the packet requires witnesses the concept apply path does
	// not run. Commit verification waivers are not wired into the safesync packet path,
	// so nothing can acknowledge them here and the apply stays fail-closed.
	RefuseVerificationDebt ConceptRefusalCode = "VERIFICATION_DEBT_UNACKNOWLEDGED"
	// RefuseDirtyOverlap: a planned path has uncommitted peer edits.
	RefuseDirtyOverlap ConceptRefusalCode = ConceptRefusalCode(ReasonDirtyWriteOverlap)
	// RefuseCommitHook: a repository commit hook refused the planned merge. Nothing was
	// committed, HEAD did not move, and nothing is pushed.
	RefuseCommitHook ConceptRefusalCode = "CONCEPT_COMMIT_HOOK_REFUSED"
	// RefuseHookUnavailable: the installed git has no `hook` subcommand, so the hooks
	// cannot be run. It is a refusal, not a silent skip: the merge stays fail-closed.
	RefuseHookUnavailable ConceptRefusalCode = "CONCEPT_COMMIT_HOOK_UNAVAILABLE"
	// RefuseHookTimeout: a commit hook outlived its bounded timeout and its process tree
	// was killed. The receipt is FAILED, not REFUSED: the hook never returned a verdict.
	RefuseHookTimeout ConceptRefusalCode = "CONCEPT_COMMIT_HOOK_TIMEOUT"
)

// ConceptCommitHookTimeoutDefault bounds one commit hook run. It is longer than the
// plain git call budget because a real pre-commit suite can run for minutes. Override
// it with ExecuteOptions.ConceptHookTimeout.
const ConceptCommitHookTimeoutDefault = 10 * time.Minute

// conceptKillWaitDelay bounds how long a killed git call may wait for its output pipes.
// Descendants that inherited the pipes can hold them open after the kill; past this
// delay Wait returns and the call is reported as timed out.
const conceptKillWaitDelay = 5 * time.Second

// conceptHookUnavailableMarker is the text git prints for an unknown subcommand. It is
// the only signal that tells a missing `hook` subcommand apart from a hook exit status.
const conceptHookUnavailableMarker = "is not a git command"

var (
	// errConceptHookRefused marks a pre-commit or commit-msg hook that refused the merge
	// before any commit object or ref was written.
	errConceptHookRefused = errors.New("concept merge commit hook refused")
	// errConceptHookUnavailable marks a git without the `hook` subcommand.
	errConceptHookUnavailable = errors.New("git hook subcommand unavailable")
	// errConceptHookTimeout marks a commit hook killed at its bounded timeout.
	errConceptHookTimeout = errors.New("concept merge commit hook timed out")
	// errConceptGitTimeout marks a git call killed at its bounded timeout.
	errConceptGitTimeout = errors.New("concept git call timed out")
)

// runConceptHook runs one commit hook through git's own hook runner, so core.hooksPath
// and the installed hook set apply exactly as they do for git commit. A missing hook
// subcommand, a non-zero hook exit and a hook past timeout are reported as three
// distinct errors. Each one fails closed.
func runConceptHook(repo string, env []string, timeout time.Duration, name string, args ...string) error {
	argv := []string{"hook", "run", "--ignore-missing", name}
	if len(args) > 0 {
		argv = append(argv, "--")
		argv = append(argv, args...)
	}
	_, err := conceptGitOutTimeout(timeout, repo, env, nil, argv...)
	return classifyConceptHookError(name, timeout, err)
}

// classifyConceptHookError maps the error of one `git hook run` call to the typed hook
// errors. A nil error means the hook passed.
func classifyConceptHookError(name string, timeout time.Duration, err error) error {
	switch {
	case err == nil:
		return nil
	case errors.Is(err, errConceptGitTimeout):
		return fmt.Errorf("%w: %s did not return within %s: %v", errConceptHookTimeout, name, timeout, err)
	case strings.Contains(err.Error(), conceptHookUnavailableMarker):
		return fmt.Errorf("%w: %s: %v", errConceptHookUnavailable, name, err)
	default:
		return fmt.Errorf("%w: %s: %v", errConceptHookRefused, name, err)
	}
}

// conceptMergeIdentity is recorded on the merge commit the concept apply creates.
var conceptMergeIdentity = []string{
	"GIT_AUTHOR_NAME=fak-concept-union",
	"GIT_AUTHOR_EMAIL=concept-union@fak.invalid",
	"GIT_COMMITTER_NAME=fak-concept-union",
	"GIT_COMMITTER_EMAIL=concept-union@fak.invalid",
}

// conceptNullSHA is the all-zero object id that removes an entry in --index-info.
const conceptNullSHA = "0000000000000000000000000000000000000000"

// conceptGitOut runs one git command in dir with optional extra environment and stdin.
// Stdin is always set, so git never inherits the parent's stdin: a nil or empty stdin
// is an empty reader, which is what a zero-byte blob must hash. It returns trimmed
// stdout. Errors carry git's stderr so a refusal names its cause.
func conceptGitOut(dir string, env []string, stdin []byte, args ...string) (string, error) {
	return conceptGitOutTimeout(conceptGitTimeout, dir, env, stdin, args...)
}

// conceptGitOutTimeout is conceptGitOut with an explicit deadline. A deadline kills the
// git process and, on Windows, its whole process tree (see killConceptProcessTree), so a
// commit hook's child processes cannot outlive the call. The error wraps
// errConceptGitTimeout so the caller can report the timeout distinctly.
func conceptGitOutTimeout(timeout time.Duration, dir string, env []string, stdin []byte, args ...string) (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, "git", append([]string{"-C", dir}, args...)...)
	sysproc.ConfigureBackground(cmd)
	cmd.Env = append(append(os.Environ(), conceptMergeIdentity...), env...)
	cmd.Stdin = bytes.NewReader(stdin)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	cmd.Cancel = func() error { return killConceptProcessTree(cmd.Process) }
	cmd.WaitDelay = conceptKillWaitDelay
	if err := cmd.Run(); err != nil {
		if ctx.Err() == context.DeadlineExceeded {
			return "", fmt.Errorf("%w: git %s: timed out after %s", errConceptGitTimeout, args[0], timeout)
		}
		return "", fmt.Errorf("git %s: %w: %s", args[0], err, strings.TrimSpace(stderr.String()))
	}
	return strings.TrimSpace(stdout.String()), nil
}

// killConceptProcessTree ends a timed-out git process and the processes it started. On
// Windows, exec.Cmd.Process.Kill ends only the direct child, so the hook's shell and its
// children would keep running. taskkill /T walks the tree first, then Kill is the
// fallback for the root. On other platforms only the direct child is killed. Descendants
// that inherited the output pipes are then abandoned after conceptKillWaitDelay, not
// killed, because a process-group kill needs a platform-specific file.
func killConceptProcessTree(p *os.Process) error {
	if p == nil {
		return nil
	}
	if runtime.GOOS == "windows" {
		killCmd := exec.Command("taskkill", "/T", "/F", "/PID", strconv.Itoa(p.Pid))
		sysproc.ConfigureBackground(killCmd)
		_ = killCmd.Run()
	}
	return p.Kill()
}

// preflightConceptMerge checks, before any write, that the merge the union stands for
// is the one the plan was derived from. It returns the current HEAD commit.
//   - HEAD's tree must be the planned ours tree (the plan is still current).
//   - target must be the planned theirs tree.
//   - every path theirs changed relative to base must be a planned path, since the
//     merge commit takes theirs only for planned paths and would drop anything else.
func preflightConceptMerge(repo string, trees ConceptTreeIDs, planned map[string]bool, target string) (string, *ConceptRefusal) {
	if target == "" || strings.HasPrefix(target, "-") {
		return "", &ConceptRefusal{Code: RefuseUnresolved, Detail: "merge target SHA is empty or not a revision"}
	}
	head, err := conceptGitOut(repo, nil, nil, "rev-parse", "--verify", "--quiet", "HEAD^{commit}")
	if err != nil {
		return "", &ConceptRefusal{Code: RefuseUnresolved, Detail: err.Error()}
	}
	headTree, err := conceptGitOut(repo, nil, nil, "rev-parse", "--verify", "--quiet", "HEAD^{tree}")
	if err != nil {
		return "", &ConceptRefusal{Code: RefuseUnresolved, Detail: err.Error()}
	}
	if headTree != trees.Ours {
		return "", &ConceptRefusal{Code: RefuseStaleRef, Detail: "HEAD tree moved since the plan was read"}
	}
	targetTree, err := conceptGitOut(repo, nil, nil, "rev-parse", "--verify", "--quiet", target+"^{tree}")
	if err != nil {
		return "", &ConceptRefusal{Code: RefuseUnresolved, Detail: err.Error()}
	}
	if targetTree != trees.Theirs {
		return "", &ConceptRefusal{Code: RefuseStaleRef, Detail: "merge target tree differs from the planned theirs tree"}
	}
	out, err := conceptGitOut(repo, nil, nil, "diff", "--no-renames", "--name-only", "-z", trees.Base, target)
	if err != nil {
		return "", &ConceptRefusal{Code: RefuseUnresolved, Detail: err.Error()}
	}
	for _, p := range strings.Split(out, "\x00") {
		if p == "" {
			continue
		}
		if !planned[p] {
			return "", &ConceptRefusal{Code: RefuseOutsidePlan, Path: p,
				Detail: fmt.Sprintf("theirs changed %s, which the union plan does not cover", p)}
		}
	}
	return head, nil
}

// commitConceptMerge records the applied union as a merge commit with parents head and
// target, and moves HEAD to it with a compare-and-swap on head. The tree is built in a
// private index that starts from head, so peer staged changes are not committed. The
// real index is then updated for the planned paths only, so it matches the new HEAD.
//
// If HEAD is already the merge an earlier attempt created (conceptAdoptableMerge), that
// commit is adopted rather than repeated. The earlier attempt only lost its receipt write.
//
// It returns the merge SHA and a note. The note is empty unless the post-commit hook
// failed or timed out. Post-commit is non-fatal, as it is for git, so its failure never
// fails the merge. The note records it on the receipt instead of dropping it.
func commitConceptMerge(repo, head, target string, entries []conceptApplyEntry, data map[string][]byte, scratchDir string, hookTimeout time.Duration) (string, string, error) {
	index, err := conceptIndexInfo(repo, data, entries)
	if err != nil {
		return "", "", err
	}
	if merge, err := conceptAdoptableMerge(repo, head, target, entries, data, scratchDir); err == nil {
		_, err = conceptGitOut(repo, nil, index, "update-index", "--index-info")
		return merge, "", err
	}

	// Hooks read the planned index through GIT_INDEX_FILE, the same as git commit reads
	// the staged index.
	env, cleanup, err := conceptPrivateIndex(scratchDir)
	if err != nil {
		return "", "", err
	}
	defer cleanup()
	tree, err := conceptBuildTree(repo, head, index, env)
	if err != nil {
		return "", "", err
	}
	// pre-commit runs before any commit object exists. A refusal here leaves HEAD and
	// the remote untouched.
	if err := runConceptHook(repo, env, hookTimeout, "pre-commit"); err != nil {
		return "", "", err
	}
	msgFile, err := os.CreateTemp(scratchDir, "merge-msg-*")
	if err != nil {
		return "", "", err
	}
	msgPath := msgFile.Name()
	_ = msgFile.Close()
	defer func() { _ = os.Remove(msgPath) }()
	msg := fmt.Sprintf("Merge %s (concept union)\n\nMerge-Strategy: concept-union\n", target)
	if err := os.WriteFile(msgPath, []byte(msg), 0o600); err != nil {
		return "", "", err
	}
	// commit-msg may edit the message file in place. Its contents are what is committed.
	if err := runConceptHook(repo, nil, hookTimeout, "commit-msg", msgPath); err != nil {
		return "", "", err
	}
	finalMsg, err := os.ReadFile(msgPath)
	if err != nil {
		return "", "", err
	}
	merge, err := conceptGitOut(repo, nil, finalMsg, "commit-tree", tree, "-p", head, "-p", target, "-F", "-")
	if err != nil {
		return "", "", err
	}
	if _, err := conceptGitOut(repo, nil, nil, "update-ref", "-m", "concept union merge", "HEAD", merge, head); err != nil {
		return "", "", err
	}
	// The real index gets the same entries, so the planned paths are not left staged.
	if _, err := conceptGitOut(repo, nil, index, "update-index", "--index-info"); err != nil {
		return "", "", err
	}
	// post-commit runs after the ref moved, as it does for git commit. It is bounded by the
	// same hook timeout. Its result is recorded as a note, and the merge stands either way.
	var note string
	if perr := runConceptHook(repo, nil, hookTimeout, "post-commit"); perr != nil {
		note = conceptPostCommitNote(perr)
	}
	return merge, note, nil
}

// conceptPostCommitNote names a post-commit failure for the apply receipt. The merge is
// kept in every case.
func conceptPostCommitNote(err error) string {
	switch {
	case errors.Is(err, errConceptHookTimeout):
		return "CONCEPT_POST_COMMIT_TIMEOUT: post-commit hook killed at its bound; merge kept: " + err.Error()
	case errors.Is(err, errConceptHookUnavailable):
		return "CONCEPT_POST_COMMIT_UNAVAILABLE: git has no hook subcommand; merge kept: " + err.Error()
	default:
		return "CONCEPT_POST_COMMIT_FAILED: post-commit hook exited non-zero; merge kept: " + err.Error()
	}
}

// conceptPrivateIndex creates a private index file in scratchDir. It returns the environment
// that points git at it and a cleanup that removes it.
func conceptPrivateIndex(scratchDir string) ([]string, func(), error) {
	f, err := os.CreateTemp(scratchDir, "merge-index-*")
	if err != nil {
		return nil, nil, err
	}
	name := f.Name()
	_ = f.Close()
	return []string{"GIT_INDEX_FILE=" + name}, func() { _ = os.Remove(name) }, nil
}

// conceptBuildTree returns the tree that head plus the planned index lines produce. It works
// only in the private index named by env, so the real index is not touched.
func conceptBuildTree(repo, head string, index []byte, env []string) (string, error) {
	if _, err := conceptGitOut(repo, env, nil, "read-tree", head); err != nil {
		return "", err
	}
	if _, err := conceptGitOut(repo, env, index, "update-index", "--index-info"); err != nil {
		return "", err
	}
	return conceptGitOut(repo, env, nil, "write-tree")
}

// conceptAdoptableMerge reports whether HEAD is the merge commit an interrupted apply created
// on head. This is the crash window after update-ref and before the receipt records the merge.
// HEAD qualifies only when its first parent is head, its second parent is target, and its tree
// is the tree the planned union writes onto head. Any other HEAD movement does not qualify.
// It returns HEAD.
func conceptAdoptableMerge(repo, head, target string, entries []conceptApplyEntry, data map[string][]byte, scratchDir string) (string, error) {
	if p1, err := conceptGitOut(repo, nil, nil, "rev-parse", "--verify", "--quiet", "HEAD^1"); err != nil || p1 != head {
		return "", fmt.Errorf("HEAD first parent is not the receipt head %s", head)
	}
	if p2, err := conceptGitOut(repo, nil, nil, "rev-parse", "--verify", "--quiet", "HEAD^2"); err != nil || p2 != target {
		return "", fmt.Errorf("HEAD second parent is not the merge target %s", target)
	}
	merge, err := conceptGitOut(repo, nil, nil, "rev-parse", "--verify", "--quiet", "HEAD^{commit}")
	if err != nil {
		return "", err
	}
	headTree, err := conceptGitOut(repo, nil, nil, "rev-parse", "--verify", "--quiet", "HEAD^{tree}")
	if err != nil {
		return "", err
	}
	index, err := conceptIndexInfo(repo, data, entries)
	if err != nil {
		return "", err
	}
	env, cleanup, err := conceptPrivateIndex(scratchDir)
	if err != nil {
		return "", err
	}
	defer cleanup()
	planned, err := conceptBuildTree(repo, head, index, env)
	if err != nil {
		return "", err
	}
	if headTree != planned {
		return "", fmt.Errorf("HEAD tree %s is not the planned merged tree %s", headTree, planned)
	}
	return merge, nil
}

// conceptIndexInfo renders the planned entries as --index-info lines: a blob line for
// each write and a null-id line for each delete.
func conceptIndexInfo(repo string, data map[string][]byte, entries []conceptApplyEntry) ([]byte, error) {
	var b bytes.Buffer
	for _, e := range entries {
		if e.Action == ConceptDelete {
			fmt.Fprintf(&b, "0 %s\t%s\n", conceptNullSHA, e.Path)
			continue
		}
		blob, err := conceptGitOut(repo, nil, data[e.Path], "hash-object", "-w", "--stdin")
		if err != nil {
			return nil, err
		}
		fmt.Fprintf(&b, "100644 %s\t%s\n", blob, e.Path)
	}
	return b.Bytes(), nil
}

// conceptIsAncestor reports whether a is an ancestor of b (or equal to it).
func conceptIsAncestor(repo, a, b string) bool {
	_, err := conceptGitOut(repo, nil, nil, "merge-base", "--is-ancestor", a, b)
	return err == nil
}

// conceptDirtyWorktreePaths lists every uncommitted worktree path, bounded by
// conceptGitTimeout so a wedged repository cannot hang the apply.
func conceptDirtyWorktreePaths(repo string) ([]string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), conceptGitTimeout)
	defer cancel()
	dirty, err := workingTreeDirtyPaths(ctx, RealRunner, repo)
	if err != nil {
		return nil, err
	}
	if ctx.Err() == context.DeadlineExceeded {
		return nil, fmt.Errorf("git status: timed out after %s", conceptGitTimeout)
	}
	return dirty, nil
}

// conceptPeerPaths lists the dirty paths outside the plan. Their bytes are snapshotted
// before and after the apply as the peer readback.
func conceptPeerPaths(repo string, planned map[string]bool) ([]string, error) {
	dirty, err := conceptDirtyWorktreePaths(repo)
	if err != nil {
		return nil, err
	}
	var peers []string
	for _, p := range dirty {
		if !planned[filepath.ToSlash(p)] {
			peers = append(peers, p)
		}
	}
	return peers, nil
}

// conceptWorktreeHits returns the planned paths with uncommitted worktree edits.
func conceptWorktreeHits(repo string, planned map[string]bool) ([]string, error) {
	dirty, err := conceptDirtyWorktreePaths(repo)
	if err != nil {
		return nil, err
	}
	var hits []string
	for _, p := range dirty {
		if planned[filepath.ToSlash(p)] {
			hits = append(hits, p)
		}
	}
	return hits, nil
}
