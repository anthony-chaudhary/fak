package selfupdatecmd

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/selfinstall"
	"github.com/anthony-chaudhary/fak/internal/selfupdate"
)

func TestSelfUpdateGreenFallbackAndExplicitRevisionContract(t *testing.T) {
	dir := t.TempDir()
	repoRoot := filepath.Join(dir, "repo")
	if err := os.MkdirAll(repoRoot, 0o755); err != nil {
		t.Fatal(err)
	}
	commitA := strings.Repeat("1", 40)
	commitB := strings.Repeat("2", 40)
	commitC := strings.Repeat("3", 40)
	t.Setenv("FAK_TRUNK_GREEN_LEDGER", filepath.Join(dir, "trunk-green.jsonl"))

	if err := selfupdate.RecordTrunkVerdict(repoRoot, commitA, selfupdate.TrunkVerdictGreen, "smoke", "", time.Now()); err != nil {
		t.Fatalf("RecordTrunkVerdict A: %v", err)
	}

	gitRunner := func(_ context.Context, _, name string, args ...string) (string, bool) {
		if name != "git" || len(args) == 0 {
			return "", false
		}
		switch args[0] {
		case "rev-parse":
			return strings.TrimSuffix(args[len(args)-1], "^{commit}"), true
		case "rev-list":
			return commitB + "\n" + commitA + "\n", true
		case "worktree":
			if len(args) >= 4 && args[1] == "add" {
				_ = os.MkdirAll(args[3], 0o755)
				return "", true
			}
			if len(args) >= 2 && args[1] == "remove" {
				_ = os.RemoveAll(args[len(args)-1])
				return "", true
			}
			return "", true
		default:
			return "", true
		}
	}

	wrappedInstall := func(_ context.Context, _ selfinstall.Runner, swap selfinstall.Swapper, opts selfinstall.Options) selfinstall.Result {
		if opts.ExpectedCommit == commitB || opts.ExpectedCommit == commitC {
			return selfinstall.Result{Installed: false, Stage: selfinstall.StageBuild, Detail: "broken trunk"}
		}
		cand := filepath.Join(dir, "cand-"+opts.ExpectedCommit)
		_ = os.WriteFile(cand, []byte("ok"), 0o755)
		if swap != nil {
			_ = swap(cand, opts.Target)
		}
		return selfinstall.Result{
			Installed:    true,
			Stage:        selfinstall.StageSmoke,
			Detail:       "ok",
			SourceCommit: opts.ExpectedCommit,
		}
	}

	t.Run("red_trunk_falls_back_to_green_ancestor", func(t *testing.T) {
		out, err := buildSourceWithGreenFallback(context.Background(), gitRunner, gitRunner, repoRoot, dir, filepath.Join(dir, "fak"), commitB, nil, true, wrappedInstall)
		if err != nil {
			t.Fatalf("buildSourceWithGreenFallback failed: %v", err)
		}
		if out.cleanup != nil {
			defer out.cleanup()
		}
		if out.selectedRev != commitA || out.fallbackFrom != commitB {
			t.Fatalf("selected=%s fallbackFrom=%s, want %s from %s", out.selectedRev, out.fallbackFrom, commitA, commitB)
		}
		verdicts, err := selfupdate.LoadTrunkVerdicts(repoRoot)
		if err != nil {
			t.Fatal(err)
		}
		if verdicts[commitB].Verdict != selfupdate.TrunkVerdictRed || verdicts[commitA].Verdict != selfupdate.TrunkVerdictGreen {
			t.Fatalf("unexpected verdicts: %+v", verdicts)
		}
	})

	t.Run("explicit_revision_never_substitutes", func(t *testing.T) {
		out, err := buildSourceWithGreenFallback(context.Background(), gitRunner, gitRunner, repoRoot, dir, filepath.Join(dir, "fak"), commitB, nil, false, wrappedInstall)
		if err == nil || out.selectedRev != commitB {
			t.Fatalf("expected failure on explicit red revision without substitution, got out=%+v err=%v", out, err)
		}
	})

	t.Run("no_green_ancestor_fails_loudly", func(t *testing.T) {
		emptyLedger := filepath.Join(dir, "none-green.jsonl")
		t.Setenv("FAK_TRUNK_GREEN_LEDGER", emptyLedger)
		_, err := buildSourceWithGreenFallback(context.Background(), gitRunner, gitRunner, repoRoot, dir, filepath.Join(dir, "fak"), commitC, nil, true, wrappedInstall)
		if err == nil || !strings.Contains(err.Error(), "no green ancestor found") {
			t.Fatalf("expected loud error when no green ancestor exists, got %v", err)
		}
	})
}
