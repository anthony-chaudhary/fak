// Package runtimestate is the single resolver for where fak's runtime-state
// writers (nightrun ledgers, gateway usage ledgers, the perf log) append.
//
// Writers must never anchor to the process working directory. A cwd-relative
// write forks an append-only ledger into whatever directory the process was
// launched from, which is the failure this package exists to stop. Resolution
// therefore has no cwd fallback: when no explicit override and no go.mod
// ancestor exists, WriterRoot returns a typed UnresolvedError and callers
// refuse the write.
package runtimestate

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// LedgerRootEnv is the explicit, absolute control-plane override for the
// runtime-state root. It wins over every other resolution step.
const LedgerRootEnv = "FAK_LEDGER_ROOT"

// WorkspaceRootEnv names the workspace checkout that owns the runtime state
// when the process is not started inside it.
const WorkspaceRootEnv = "FAK_WORKSPACE_ROOT"

// ErrUnresolved is matched by errors.Is for every refusal from WriterRoot.
var ErrUnresolved = errors.New("runtime state root unresolved")

// UnresolvedError reports a writer that had no trustworthy root to anchor to.
// Start is the directory the walk began from, for diagnostics only; it is never
// used as the write root.
type UnresolvedError struct {
	Start string
}

func (e *UnresolvedError) Error() string {
	return fmt.Sprintf("runtime state root unresolved from %q: set %s or run inside a go.mod checkout; refusing cwd fallback", e.Start, LedgerRootEnv)
}

// Is makes errors.Is(err, ErrUnresolved) hold for an *UnresolvedError.
func (e *UnresolvedError) Is(target error) bool { return target == ErrUnresolved }

// WriterRoot returns the directory runtime-state writers must append under.
// Resolution order: FAK_LEDGER_ROOT, FAK_WORKSPACE_ROOT (with go.mod), then the
// nearest go.mod ancestor of the working directory mapped to its primary
// checkout. It never returns the bare working directory.
func WriterRoot() (string, error) {
	if explicit := strings.TrimSpace(os.Getenv(LedgerRootEnv)); explicit != "" && filepath.IsAbs(explicit) {
		return filepath.Clean(explicit), nil
	}
	if ws := strings.TrimSpace(os.Getenv(WorkspaceRootEnv)); ws != "" && filepath.IsAbs(ws) {
		if _, err := os.Stat(filepath.Join(ws, "go.mod")); err == nil {
			return filepath.Clean(ws), nil
		}
	}
	wd, err := os.Getwd()
	if err != nil {
		return "", &UnresolvedError{Start: "<getwd failed>"}
	}
	dir := wd
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return PrimaryCheckout(dir), nil
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "", &UnresolvedError{Start: wd}
		}
		dir = parent
	}
}

// Join resolves rel (a slash-separated path under the root) to an absolute
// writer path and creates its parent directory. It returns an UnresolvedError
// rather than a cwd-relative path when the root cannot be resolved.
func Join(rel string) (string, error) {
	root, err := WriterRoot()
	if err != nil {
		return "", err
	}
	p := filepath.Join(root, filepath.FromSlash(rel))
	if dir := filepath.Dir(p); dir != "" && dir != "." {
		_ = os.MkdirAll(dir, 0o755)
	}
	return p, nil
}

// PrimaryCheckout maps a checkout root to the primary checkout that owns the
// shared git common directory. Linked worktrees resolve through .git/commondir
// so every worker appends to one ledger instead of forking its own.
func PrimaryCheckout(localRoot string) string {
	localRoot = filepath.Clean(localRoot)
	gitMarker := filepath.Join(localRoot, ".git")
	if info, err := os.Stat(gitMarker); err == nil && info.IsDir() {
		return localRoot // the primary checkout already owns the common directory
	}
	marker, err := os.ReadFile(gitMarker)
	if err != nil {
		return localRoot
	}
	gitDirText := strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(string(marker)), "gitdir:"))
	if gitDirText == "" {
		return localRoot
	}
	gitDir := gitDirText
	if !filepath.IsAbs(gitDir) {
		gitDir = filepath.Join(localRoot, gitDir)
	}
	commonText, err := os.ReadFile(filepath.Join(filepath.Clean(gitDir), "commondir"))
	if err != nil {
		return localRoot
	}
	common := strings.TrimSpace(string(commonText))
	if !filepath.IsAbs(common) {
		common = filepath.Join(gitDir, common)
	}
	common = filepath.Clean(common)
	if filepath.Base(common) != ".git" {
		return localRoot
	}
	return filepath.Dir(common)
}
