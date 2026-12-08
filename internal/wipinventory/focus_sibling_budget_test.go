package wipinventory

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// slowSiblingRunner answers the focus target instantly and parks a sibling's
// status probe far past any reasonable reap deadline, the shape of a large
// dirty worker checkout that starves a focused capture.
type slowSiblingRunner struct {
	root, target, sibling string
	siblingDelay          time.Duration
}

func (r slowSiblingRunner) Run(dir string, args ...string) ([]byte, error) {
	switch args[0] {
	case "worktree":
		return []byte(fmt.Sprintf("worktree %s\nHEAD main\nbranch refs/heads/main\n\nworktree %s\nHEAD 001\ndetached\n\nworktree %s\nHEAD 002\ndetached\n",
			filepath.ToSlash(r.root), filepath.ToSlash(r.sibling), filepath.ToSlash(r.target))), nil
	case "status":
		if strings.EqualFold(filepath.Clean(filepath.FromSlash(dir)), filepath.Clean(r.sibling)) {
			time.Sleep(r.siblingDelay)
		}
		return nil, nil
	}
	return nil, nil
}

// TestFocusedCaptureNotStarvedBySlowSibling is red on a Collect that awaits every
// sibling probe before returning: it takes at least the sibling delay. With the
// bounded sibling probe the focus target is proven and Collect returns within the
// budget, and the slow sibling is reported only as advisory.
func TestFocusedCaptureNotStarvedBySlowSibling(t *testing.T) {
	root := t.TempDir()
	workerRoot := t.TempDir()
	target := filepath.Join(workerRoot, workerMarker+"-target")
	sibling := filepath.Join(workerRoot, workerMarker+"-sibling")
	for _, dir := range []string{target, sibling} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	runner := slowSiblingRunner{root: root, target: target, sibling: sibling, siblingDelay: 5 * time.Second}
	start := time.Now()
	rep := Collect(root, time.Now(), runner, Options{WorkerRoot: workerRoot, Focus: target})
	elapsed := time.Since(start)
	if rep.Focus == nil || !rep.Focus.Tracked.Known || !rep.Focus.Untracked.Known {
		t.Fatalf("focus target not proven: %+v", rep.Focus)
	}
	if elapsed >= 3*time.Second {
		t.Fatalf("focused capture waited on a slow sibling: took %s (sibling delay %s)", elapsed, runner.siblingDelay)
	}
}
