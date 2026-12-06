package workerworktree

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestLandPureRenameIncludesNoRenamesAndBothSides(t *testing.T) {
	runGitOrFail := func(dir string, args ...string) string {
		t.Helper()
		rc, out := defaultGit(dir, args)
		if rc != 0 {
			t.Fatalf("git %v in %s failed (rc=%d): %s", args, dir, rc, out)
		}
		return strings.TrimSpace(out)
	}

	initRepo := func(rel string, body []byte) (string, string, string, string) {
		root := t.TempDir()
		runGitOrFail(root, "init", "-b", "main")
		runGitOrFail(root, "config", "user.name", "Test User")
		runGitOrFail(root, "config", "user.email", "test@example.com")
		runGitOrFail(root, "config", "commit.gpgsign", "false")
		full := filepath.Join(root, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatalf("mkdir %s: %v", rel, err)
		}
		if err := os.WriteFile(full, body, 0o644); err != nil {
			t.Fatalf("write %s: %v", rel, err)
		}
		runGitOrFail(root, "add", rel)
		runGitOrFail(root, "commit", "-m", "init")
		baseSHA := runGitOrFail(root, "rev-parse", "HEAD")

		wtPath := filepath.Join(t.TempDir(), WorktreeMarker+"-rename-test")
		runGitOrFail(root, "worktree", "add", "--detach", wtPath, baseSHA)

		msgFile := filepath.Join(t.TempDir(), "msg.txt")
		if err := os.WriteFile(msgFile, []byte("fix: pure rename land\n"), 0o644); err != nil {
			t.Fatalf("write commit msg: %v", err)
		}
		return root, wtPath, baseSHA, msgFile
	}

	const payload = "alpha\nbravo\ncharlie\ndelta\necho\nfoxtrot\n"

	t.Run("pure_rename_passes_no_renames_to_all_wt_diffs_and_lands_both_sides", func(t *testing.T) {
		root, wtPath, baseSHA, msgFile := initRepo("alpha.txt", []byte(payload))
		runGitOrFail(wtPath, "mv", "alpha.txt", "renamed.txt")

		var wtDiffNameOnlyCalls [][]string
		recordingGit := func(dir string, args []string) (int, string) {
			if samePath(dir, wtPath) && slices.Contains(args, "diff") && slices.Contains(args, "--name-only") {
				wtDiffNameOnlyCalls = append(wtDiffNameOnlyCalls, append([]string(nil), args...))
			}
			return defaultGit(dir, args)
		}

		res := Land(root, wtPath, baseSHA, msgFile, []string{"alpha.txt", "renamed.txt"}, nil, recordingGit)
		if !res.OK || !res.Committed {
			t.Fatalf("Land failed on pure rename: %+v", res)
		}
		if _, err := os.Stat(filepath.Join(root, "alpha.txt")); !os.IsNotExist(err) {
			t.Fatalf("old path alpha.txt still exists after rename land: err=%v", err)
		}
		got, err := os.ReadFile(filepath.Join(root, "renamed.txt"))
		if err != nil {
			t.Fatalf("read renamed.txt: %v", err)
		}
		if string(got) != payload {
			t.Fatalf("renamed.txt = %q, want %q", string(got), payload)
		}
		if len(wtDiffNameOnlyCalls) < 2 {
			t.Fatalf("expected at least 2 wtPath diff --name-only calls, got %d: %v", len(wtDiffNameOnlyCalls), wtDiffNameOnlyCalls)
		}
		for _, call := range wtDiffNameOnlyCalls {
			if !slices.Contains(call, "--no-renames") {
				t.Fatalf("wtPath diff --name-only call missing --no-renames: %v", call)
			}
		}
	})

	t.Run("pure_rename_from_outside_lane_counts_dropped_old_path", func(t *testing.T) {
		root, wtPath, baseSHA, msgFile := initRepo("outside/beta.txt", []byte(payload))
		if err := os.MkdirAll(filepath.Join(wtPath, "inside"), 0o755); err != nil {
			t.Fatalf("mkdir inside: %v", err)
		}
		runGitOrFail(wtPath, "mv", "outside/beta.txt", "inside/beta.txt")

		res := Land(root, wtPath, baseSHA, msgFile, []string{"inside/beta.txt"}, nil, defaultGit)
		if !res.OK || !res.Committed {
			t.Fatalf("Land failed: %+v", res)
		}
		if res.DroppedOutOfLane != 1 {
			t.Fatalf("DroppedOutOfLane = %d, want 1 for pure rename out of outside/beta.txt", res.DroppedOutOfLane)
		}
	})
}
