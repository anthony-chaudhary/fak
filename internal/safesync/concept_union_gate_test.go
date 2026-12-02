package safesync

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// Regression (#14090 slice 9): the concept path runs the executor's shared integrity,
// disposition and writer-lease gates before it writes anything. A concept packet is
// accepted only at semantic-conflict-review, and the planner's clean verdict is the write
// gate. Any other disposition refuses with the packet path's reason.
func TestConceptUnionGateRefusesWhenWriterLeaseHeld(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	held, err := AcquireWriterLease(fx.dir, "peer-writer", time.Now, DefaultWriterLeaseTTL)
	if err != nil {
		t.Fatalf("hold writer lease: %v", err)
	}
	defer func() { _ = held.Release() }()

	receipt, err := applyExecutor(fx.dir, t.TempDir(), &fx.in, nil).Execute(context.Background(), fx.packet(t))
	if err == nil {
		t.Fatal("concept apply must refuse while another writer holds the lease")
	}
	if receipt == nil || receipt.Status != ExecuteStatusRefused || receipt.Reason != ReasonLeaseOwnerUnavailable {
		t.Fatalf("want REFUSED LEASE_OWNER_UNAVAILABLE, got %+v", receipt)
	}
	if got := fx.headSHA(t); got != fx.head {
		t.Fatalf("HEAD moved under lease contention: %s want %s", got, fx.head)
	}
	if got := fx.remoteHead(t); got != fx.head {
		t.Fatalf("remote moved under lease contention: %s want %s", got, fx.head)
	}
}

func TestConceptUnionGateRefusesNonConceptPacket(t *testing.T) {
	cases := []struct {
		name        string
		disposition Disposition
		reason      string
	}{
		{"wait-for-owner", DispositionWaitForOwner, ReasonLeaseOwnerUnavailable},
		{"owner-handoff-required", DispositionOwnerHandoffRequired, ReasonDivergedOverlap},
		{"safe-disjoint", DispositionSafeDisjoint, ReasonDivergedOverlap},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
			packet := fx.packet(t)
			packet.Disposition = tc.disposition
			packet.Dispatchable = false
			receipt, err := applyExecutor(fx.dir, t.TempDir(), &fx.in, nil).Execute(context.Background(), packet)
			if err == nil {
				t.Fatalf("%s packet must refuse on the concept path", tc.disposition)
			}
			if receipt == nil || receipt.Status != ExecuteStatusRefused || receipt.Reason != tc.reason {
				t.Fatalf("want REFUSED %s, got %+v", tc.reason, receipt)
			}
			if got := fx.headSHA(t); got != fx.head {
				t.Fatalf("HEAD moved on a refused packet: %s want %s", got, fx.head)
			}
		})
	}
}

// Regression (#14090 slice 9): a failing pre-commit hook refuses the concept merge before
// the commit object and the ref update. HEAD and the remote stay on the base, and nothing
// is pushed. A passing hook still publishes through SafePush with remote readback.
func TestConceptUnionGateRunsCommitHooks(t *testing.T) {
	t.Run("failing pre-commit refuses before ref update and push", func(t *testing.T) {
		fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
		writeHook(t, fx.dir, "pre-commit", "#!/bin/sh\necho blocked by pre-commit fixture >&2\nexit 1\n")

		receipt, err := applyExecutor(fx.dir, t.TempDir(), &fx.in, nil).Execute(context.Background(), fx.packet(t))
		if err == nil {
			t.Fatal("failing pre-commit hook must refuse the concept merge")
		}
		if receipt == nil || receipt.Status != ExecuteStatusRefused || receipt.Reason != string(RefuseCommitHook) {
			t.Fatalf("want REFUSED %s, got %+v", RefuseCommitHook, receipt)
		}
		if receipt.Pushed {
			t.Fatal("refused hook must not push")
		}
		if got := fx.headSHA(t); got != fx.head {
			t.Fatalf("HEAD moved despite refused hook: %s want %s", got, fx.head)
		}
		if got := fx.remoteHead(t); got != fx.head {
			t.Fatalf("remote moved despite refused hook: %s want %s", got, fx.head)
		}
	})

	t.Run("passing pre-commit and commit-msg still publish with readback", func(t *testing.T) {
		fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
		writeHook(t, fx.dir, "pre-commit", "#!/bin/sh\nexit 0\n")
		writeHook(t, fx.dir, "commit-msg", "#!/bin/sh\nexit 0\n")

		receipt, err := applyExecutor(fx.dir, t.TempDir(), &fx.in, nil).Execute(context.Background(), fx.packet(t))
		if err != nil {
			t.Fatalf("apply with passing hooks: %v", err)
		}
		if receipt == nil || receipt.Status != ExecuteStatusExecuted || !receipt.Pushed {
			t.Fatalf("want EXECUTED and pushed, got %+v", receipt)
		}
		if got := fx.remoteHead(t); got != receipt.NewHEAD {
			t.Fatalf("remote head %s want merge %s", got, receipt.NewHEAD)
		}
	})
}

func writeHook(t *testing.T, repo, name, body string) {
	t.Helper()
	dir := filepath.Join(repo, ".git", "hooks")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
}
