package gitgate

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

func makeTempGitRepo(t *testing.T, markers ...string) string {
	t.Helper()
	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, ".git"), 0o755); err != nil {
		t.Fatalf("mkdir .git: %v", err)
	}
	for _, m := range markers {
		if err := os.WriteFile(filepath.Join(dir, m), []byte("marker\n"), 0o644); err != nil {
			t.Fatalf("write marker %s: %v", m, err)
		}
	}
	return dir
}

func TestGitGateExternalRepoAllowsWorkflowOpsBlocksUniversalHazards(t *testing.T) {
	extDir := makeTempGitRepo(t)
	t.Setenv(ProfileEnv, "")
	t.Chdir(extDir)

	g := New()
	ctx := context.Background()

	allowed := []string{
		"git checkout -b feature/external",
		"git switch -c feature/external",
		"git worktree add ../wt-ext",
		"git stash",
		"git stash push -m wip",
		"git add .",
		"git add -A",
		"git commit -a -m msg",
		"git commit --amend --no-edit",
		"git pull --rebase origin main",
		"git rebase origin/main",
	}
	for _, cmd := range allowed {
		if law, denied := g.Classify(cmd); denied {
			t.Errorf("external repo must allow %q by default, got deny: %q", cmd, law)
		}
		if v := g.Adjudicate(ctx, cmdCall("Bash", "command", cmd)); v.Kind != abi.VerdictDefer {
			t.Errorf("external repo Adjudicate(%q) = %v, want Defer", cmd, v.Kind)
		}
	}

	universalBlocked := []string{
		"git push --force origin main",
		"git push -f",
		"git reset --hard",
		"git clean -f",
		"git push --mirror origin",
		"git push --prune origin refs/heads/*",
		"git commit --no-verify -m msg",
		"git push --no-verify",
		"git tag -f v1.0.0",
		"git checkout .",
		"git restore .",
	}
	for _, cmd := range universalBlocked {
		law, denied := g.Classify(cmd)
		if !denied {
			t.Errorf("external repo must still block universal hazard %q", cmd)
			continue
		}
		for _, forbidden := range []string{"AGENTS.md", "CLAUDE.md", "fak worktree"} {
			if strings.Contains(law, forbidden) {
				t.Errorf("universal refusal for %q leaked monorepo reference %q: %q", cmd, forbidden, law)
			}
		}
	}
}

func TestGitGateSharedTrunkProfileOptInAndAutoDetect(t *testing.T) {
	extDir := makeTempGitRepo(t)
	t.Chdir(extDir)

	t.Setenv(ProfileEnv, "shared-trunk")
	g := New()
	for _, cmd := range []string{
		"git checkout -b feature",
		"git switch -c feature",
		"git worktree add ../wt",
		"git stash",
		"git add .",
		"git commit -a -m msg",
		"git commit --amend",
		"git pull --rebase",
	} {
		if _, denied := g.Classify(cmd); !denied {
			t.Errorf("FAK_GITGATE_PROFILE=shared-trunk must refuse %q", cmd)
		}
	}

	t.Setenv(ProfileEnv, "")
	gExplicit := NewWithProfile(ProfileSharedTrunk)
	if _, denied := gExplicit.Classify("git checkout -b feature"); !denied {
		t.Fatal("NewWithProfile(ProfileSharedTrunk) must refuse checkout -b")
	}

	fakMarked := makeTempGitRepo(t, ".fak")
	if _, denied := g.Classify("git -C " + fakMarked + " checkout -b feature"); !denied {
		t.Fatal("target repo with .fak marker must auto-enable shared-trunk rules")
	}
	v := g.Adjudicate(context.Background(), cmdCallWithWorkdir("Bash", "git stash", fakMarked))
	if v.Kind != abi.VerdictDeny {
		t.Fatalf("workdir with .fak marker must auto-enable shared-trunk rules, got %v", v.Kind)
	}

	dosMarked := makeTempGitRepo(t, "dos.toml")
	t.Chdir(dosMarked)
	if law, denied := g.Classify("git -C " + extDir + " checkout -b feature"); denied {
		t.Fatalf("external -C target must stay allowed from marked cwd, got deny %q", law)
	}

	t.Setenv(ProfileEnv, "external")
	if law, denied := g.Classify("git checkout -b feature"); denied {
		t.Fatalf("FAK_GITGATE_PROFILE=external must allow checkout -b, got %q", law)
	}
	if _, denied := g.Classify("git push --force"); !denied {
		t.Fatal("FAK_GITGATE_PROFILE=external must still block universal force-push")
	}
}

func cmdCallWithWorkdir(tool, cmd, workdir string) *abi.ToolCall {
	return &abi.ToolCall{
		Tool: tool,
		Args: abi.Ref{
			Kind:   abi.RefInline,
			Inline: []byte(`{"command":` + quoteJSON(cmd) + `,"workdir":` + quoteJSON(workdir) + `}`),
		},
	}
}
