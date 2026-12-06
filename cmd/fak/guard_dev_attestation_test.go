package main

import (
	"context"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/adjudicator"
	_ "github.com/anthony-chaudhary/fak/internal/blob"
)

func TestInstallGuardDevAttestationBindsLiveLaneAndFailsAfterRelease(t *testing.T) {
	oldDefault := adjudicator.Default
	adjudicator.Default = adjudicator.New(adjudicator.DevAgentPolicy())
	t.Cleanup(func() { adjudicator.Default = oldDefault })
	root := t.TempDir()
	wt := filepath.Join(root, "fak-worker-wt-issue-9850-abc")
	if err := os.MkdirAll(wt, 0o755); err != nil {
		t.Fatal(err)
	}
	ownerDir := filepath.Join(root, ".fak-worker-owners")
	if err := os.MkdirAll(ownerDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(ownerDir, filepath.Base(wt)+".json"), []byte(`{"schema":"fak-worker-worktree-owner/1","pid":`+strconv.Itoa(os.Getppid())+`,"lease_id":"issue-9850"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Chdir(wt)
	t.Setenv("DISPATCH_LANE", "issue-9850")
	t.Setenv("DISPATCH_ISSUE", "9850")
	t.Setenv("FLEET_WORKER_WORKTREE_DIR", wt)
	t.Setenv("FAK_REPO_ROOT", filepath.Join(root, "legacy-wrong-root"))
	oldWorkspace := guardDevWorkspaceForWorktree
	guardDevWorkspaceForWorktree = func(string) string { return root }
	t.Cleanup(func() { guardDevWorkspaceForWorktree = oldWorkspace })
	live := true
	oldLive := guardDevLeaseLive
	guardDevLeaseLive = func(context.Context, string) ([]byte, error) {
		if !live {
			return []byte(`[]`), nil
		}
		return []byte(`[{"lane":"issue-9850","holder":"worker-9850","pid":123,"mode":"exclusive","tree":["internal/adjudicator/dev_attestation.go"]}]`), nil
	}
	t.Cleanup(func() { guardDevLeaseLive = oldLive })
	if err := installGuardDevAttestation("trace-9850", ""); err != nil {
		t.Fatal(err)
	}
	call := guardToolCall(t, "write_file", map[string]any{"path": "internal/adjudicator/dev_attestation.go"})
	call.TraceID = "trace-9850"
	if v := adjudicator.Default.Adjudicate(context.Background(), call); v.Kind != abi.VerdictAllow {
		t.Fatalf("live matching lease: got %v/%s", v.Kind, abi.ReasonName(v.Reason))
	}
	live = false
	if v := adjudicator.Default.Adjudicate(context.Background(), call); v.Reason != abi.ReasonSelfModify {
		t.Fatalf("released lease: got %v/%s, want SELF_MODIFY", v.Kind, abi.ReasonName(v.Reason))
	}
}

func TestInstallGuardDevAttestationRejectsMismatchedWorktreeAndOwner(t *testing.T) {
	oldDefault := adjudicator.Default
	adjudicator.Default = adjudicator.New(adjudicator.DevAgentPolicy())
	t.Cleanup(func() { adjudicator.Default = oldDefault })
	root := t.TempDir()
	wt := filepath.Join(root, "fak-worker-wt-issue-9850-abc")
	if err := os.MkdirAll(wt, 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("DISPATCH_LANE", "issue-9850")
	t.Setenv("DISPATCH_ISSUE", "9850")
	t.Setenv("FLEET_WORKER_WORKTREE_DIR", wt)
	t.Setenv("FAK_REPO_ROOT", filepath.Join(root, "legacy-wrong-root"))
	oldWorkspace := guardDevWorkspaceForWorktree
	guardDevWorkspaceForWorktree = func(string) string { return root }
	t.Cleanup(func() { guardDevWorkspaceForWorktree = oldWorkspace })
	// CWD mismatch is rejected before an attacker-controlled environment can reach DOS.
	if err := installGuardDevAttestation("trace-9850", ""); err == nil {
		t.Fatal("expected worktree mismatch refusal")
	}
	t.Chdir(wt)
	ownerDir := filepath.Join(root, ".fak-worker-owners")
	if err := os.MkdirAll(ownerDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(ownerDir, filepath.Base(wt)+".json"), []byte(`{"schema":"fak-worker-worktree-owner/1","pid":`+strconv.Itoa(os.Getppid())+`,"lease_id":"different"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := installGuardDevAttestation("trace-9850", ""); err == nil {
		t.Fatal("expected owner/lane mismatch refusal")
	}
}

func TestInstallGuardDevAttestationBindsExactLeaseUnderConcurrentPeers(t *testing.T) {
	setup := func(t *testing.T, leaseID string, ownerPID int) string {
		t.Helper()
		oldDefault := adjudicator.Default
		adjudicator.Default = adjudicator.New(adjudicator.DevAgentPolicy())
		t.Cleanup(func() { adjudicator.Default = oldDefault })
		root := t.TempDir()
		wt := filepath.Join(root, "fak-worker-wt-codex-9851")
		if err := os.MkdirAll(wt, 0o755); err != nil {
			t.Fatal(err)
		}
		ownerDir := filepath.Join(root, ".fak-worker-owners")
		if err := os.MkdirAll(ownerDir, 0o755); err != nil {
			t.Fatal(err)
		}
		stamp := `{"schema":"fak-worker-worktree-owner/1","pid":` + strconv.Itoa(ownerPID) + `,"lease_id":"` + leaseID + `"}`
		if err := os.WriteFile(filepath.Join(ownerDir, filepath.Base(wt)+".json"), []byte(stamp), 0o600); err != nil {
			t.Fatal(err)
		}
		t.Chdir(wt)
		t.Setenv("DISPATCH_LANE", "codex")
		t.Setenv("DISPATCH_ISSUE", "9851")
		t.Setenv("FLEET_WORKER_WORKTREE_DIR", wt)
		oldWorkspace := guardDevWorkspaceForWorktree
		guardDevWorkspaceForWorktree = func(string) string { return root }
		t.Cleanup(func() { guardDevWorkspaceForWorktree = oldWorkspace })
		return root
	}

	t.Run("disambiguates concurrent leases by holder", func(t *testing.T) {
		setup(t, "resolve-codex-9851", 4001)
		t.Setenv("FAK_LEASE_OWNER", "worker-codex-9851")
		oldLive := guardDevLeaseLive
		guardDevLeaseLive = func(context.Context, string) ([]byte, error) {
			return []byte(`[
				{"lane":"codex","holder":"peer-other","pid":3001,"mode":"exclusive","tree":["other/**"]},
				{"lane":"codex","holder":"worker-codex-9851","pid":4001,"mode":"exclusive","tree":["cmd/fak/guard_dev_attestation.go"]}
			]`), nil
		}
		t.Cleanup(func() { guardDevLeaseLive = oldLive })
		if err := installGuardDevAttestation("trace-11398-holder", ""); err != nil {
			t.Fatalf("installGuardDevAttestation: %v", err)
		}
		call := guardToolCall(t, "write_file", map[string]any{"path": "cmd/fak/guard_dev_attestation.go"})
		call.TraceID = "trace-11398-holder"
		if v := adjudicator.Default.Adjudicate(context.Background(), call); v.Kind != abi.VerdictAllow {
			t.Fatalf("got %v/%s, want ALLOW", v.Kind, abi.ReasonName(v.Reason))
		}
	})

	t.Run("disambiguates concurrent leases by lease id", func(t *testing.T) {
		setup(t, "resolve-codex-9851", 4002)
		t.Setenv("FAK_LEASE_ID", "resolve-codex-9851")
		oldLive := guardDevLeaseLive
		guardDevLeaseLive = func(context.Context, string) ([]byte, error) {
			return []byte(`[
				{"id":"resolve-codex-9000","lane":"codex","holder":"same-host","pid":4002,"mode":"exclusive","tree":["other/**"]},
				{"id":"resolve-codex-9851","lane":"codex","holder":"same-host","pid":4002,"mode":"exclusive","tree":["cmd/fak/dispatch_tick.go"]}
			]`), nil
		}
		t.Cleanup(func() { guardDevLeaseLive = oldLive })
		if err := installGuardDevAttestation("trace-11398-id", ""); err != nil {
			t.Fatalf("installGuardDevAttestation: %v", err)
		}
		call := guardToolCall(t, "write_file", map[string]any{"path": "cmd/fak/dispatch_tick.go"})
		call.TraceID = "trace-11398-id"
		if v := adjudicator.Default.Adjudicate(context.Background(), call); v.Kind != abi.VerdictAllow {
			t.Fatalf("got %v/%s, want ALLOW", v.Kind, abi.ReasonName(v.Reason))
		}
	})

	t.Run("truly ambiguous concurrent leases fail closed", func(t *testing.T) {
		setup(t, "resolve-codex", 4003)
		t.Setenv("FAK_LEASE_OWNER", "same-host")
		oldLive := guardDevLeaseLive
		guardDevLeaseLive = func(context.Context, string) ([]byte, error) {
			return []byte(`[
				{"lane":"codex","holder":"same-host","pid":4003,"mode":"exclusive","tree":["a/**"]},
				{"lane":"codex","holder":"same-host","pid":4003,"mode":"exclusive","tree":["b/**"]}
			]`), nil
		}
		t.Cleanup(func() { guardDevLeaseLive = oldLive })
		err := installGuardDevAttestation("trace-11398-ambig", "")
		if err == nil || !strings.Contains(err.Error(), "ambiguous live lane") {
			t.Fatalf("err = %v, want ambiguous live lane", err)
		}
	})
}
