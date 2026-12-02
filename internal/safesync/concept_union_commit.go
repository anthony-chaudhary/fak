package safesync

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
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
)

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
	ctx, cancel := context.WithTimeout(context.Background(), conceptGitTimeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, "git", append([]string{"-C", dir}, args...)...)
	cmd.Env = append(append(os.Environ(), conceptMergeIdentity...), env...)
	cmd.Stdin = bytes.NewReader(stdin)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		if ctx.Err() == context.DeadlineExceeded {
			return "", fmt.Errorf("git %s: timed out after %s", args[0], conceptGitTimeout)
		}
		return "", fmt.Errorf("git %s: %w: %s", args[0], err, strings.TrimSpace(stderr.String()))
	}
	return strings.TrimSpace(stdout.String()), nil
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
// If HEAD already has target as its second parent, an earlier attempt finished the
// commit and only lost its receipt write. That commit is adopted rather than repeated.
func commitConceptMerge(repo, head, target string, entries []conceptApplyEntry, data map[string][]byte, scratchDir string) (string, error) {
	index, err := conceptIndexInfo(repo, data, entries)
	if err != nil {
		return "", err
	}
	if second, err := conceptGitOut(repo, nil, nil, "rev-parse", "--verify", "--quiet", "HEAD^2"); err == nil && second == target {
		merge, err := conceptGitOut(repo, nil, nil, "rev-parse", "--verify", "HEAD")
		if err != nil {
			return "", err
		}
		_, err = conceptGitOut(repo, nil, index, "update-index", "--index-info")
		return merge, err
	}

	f, err := os.CreateTemp(scratchDir, "merge-index-*")
	if err != nil {
		return "", err
	}
	privateIndex := f.Name()
	_ = f.Close()
	defer func() { _ = os.Remove(privateIndex) }()
	env := []string{"GIT_INDEX_FILE=" + privateIndex}

	if _, err := conceptGitOut(repo, env, nil, "read-tree", head); err != nil {
		return "", err
	}
	if _, err := conceptGitOut(repo, env, index, "update-index", "--index-info"); err != nil {
		return "", err
	}
	tree, err := conceptGitOut(repo, env, nil, "write-tree")
	if err != nil {
		return "", err
	}
	msg := fmt.Sprintf("Merge %s (concept union)\n\nMerge-Strategy: concept-union", target)
	merge, err := conceptGitOut(repo, nil, nil, "commit-tree", tree, "-p", head, "-p", target, "-m", msg)
	if err != nil {
		return "", err
	}
	if _, err := conceptGitOut(repo, nil, nil, "update-ref", "-m", "concept union merge", "HEAD", merge, head); err != nil {
		return "", err
	}
	// The real index gets the same entries, so the planned paths are not left staged.
	if _, err := conceptGitOut(repo, nil, index, "update-index", "--index-info"); err != nil {
		return "", err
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
