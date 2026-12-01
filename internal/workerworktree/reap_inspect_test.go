package workerworktree

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestInspectReapPreservesAndRejectsUnanchoredSource pins the exact single-worker
// reap preview: InspectReap is read-only, proves tracked/nonignored content only
// for an anchored tip, and refuses an unanchored tip (clean or dirty) before any
// release. ReapChecked must refuse the same sources without removing them.
func TestInspectReapPreservesAndRejectsUnanchoredSource(t *testing.T) {
	t.Run("clean anchored tip is content proven and preserved", func(t *testing.T) {
		f := newReapProofFixture(t)
		res := InspectReap(f.repo, f.wt, "", nil)
		if !res.OK || res.Code != ReapCodeContentProven || res.Removed || !res.Preserved {
			t.Fatalf("clean anchored preview = %+v, want content proven and nonremoved", res)
		}
		if _, err := os.Stat(f.wt); err != nil {
			t.Fatalf("preview removed the worktree: %v", err)
		}
	})

	t.Run("clean unanchored commit is refused by preview and apply", func(t *testing.T) {
		f := newReapProofFixture(t)
		writeReapProofFile(t, f.wt, "unique.txt", "unique committed work\n")
		reapProofGit(t, f.wt, "add", "unique.txt")
		reapProofGit(t, f.wt, "commit", "-q", "-m", "unique worker commit")
		assertUnanchoredRefused(t, f, "", false)
	})

	t.Run("dirty unanchored base is refused even with supersession", func(t *testing.T) {
		f := newReapProofFixture(t)
		writeReapProofFile(t, f.wt, "unique.txt", "unique committed work\n")
		reapProofGit(t, f.wt, "add", "unique.txt")
		reapProofGit(t, f.wt, "commit", "-q", "-m", "unique worker commit")
		writeReapProofFile(t, f.wt, "target.txt", "dirty worker bytes\n")
		writeReapProofFile(t, f.repo, "target.txt", "dirty worker bytes\n")
		assertUnanchoredRefused(t, f, commitReapProofTrunk(t, f), true)
	})

	t.Run("dirty anchored source still needs supersession", func(t *testing.T) {
		f := newReapProofFixture(t)
		writeReapProofFile(t, f.wt, "target.txt", "landed\n")
		res := InspectReap(f.repo, f.wt, "", nil)
		if res.OK || res.Code != ReapCodeDirtyWorktreeRefused || !res.Preserved || res.Removed {
			t.Fatalf("dirty anchored preview without supersession = %+v", res)
		}
		if _, err := os.Stat(f.wt); err != nil {
			t.Fatalf("preview removed dirty source: %v", err)
		}
	})
}

// assertUnanchoredRefused checks that both the read-only preview and the apply
// route refuse an unanchored tip with ReapCodeUnanchoredTip and keep the source.
func assertUnanchoredRefused(t *testing.T, f reapProofFixture, supersededBy string, dirty bool) {
	t.Helper()
	head := strings.TrimSpace(reapProofGit(t, f.wt, "rev-parse", "HEAD"))
	for name, res := range map[string]Result{
		"preview": InspectReap(f.repo, f.wt, supersededBy, nil),
		"apply":   ReapChecked(f.repo, f.wt, supersededBy, nil),
	} {
		if res.OK || res.Removed || !res.Preserved || res.Code != ReapCodeUnanchoredTip {
			t.Fatalf("%s on unanchored head %s (dirty=%v) = %+v, want %s preserved",
				name, head, dirty, res, ReapCodeUnanchoredTip)
		}
	}
	if _, err := os.Stat(filepath.Join(f.wt, ".git")); err != nil {
		t.Fatalf("refused unanchored worktree lost its pointer: %v", err)
	}
	if _, err := os.Stat(f.wt); err != nil {
		t.Fatalf("refused unanchored worktree was not preserved: %v", err)
	}
}
