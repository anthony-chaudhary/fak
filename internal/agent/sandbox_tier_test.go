package agent

import (
	"context"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/sandbox"
)

func TestResolveSandboxTierOff(t *testing.T) {
	t.Setenv("FAK_SANDBOX_TIER", "off")
	tier, enabled, err := resolveSandboxTier()
	if err != nil {
		t.Fatalf("resolveSandboxTier(off) err = %v", err)
	}
	if enabled || tier != "" {
		t.Fatalf("resolveSandboxTier(off) = (%q, %v), want (\"\", false)", tier, enabled)
	}

	SetActiveSandbox(nil)
	_, err = handleSandboxExec(context.Background(), map[string]any{"command": "echo"})
	if !sandbox.IsSandboxError(err, sandbox.ErrSandboxUnavailable) {
		t.Fatalf("handleSandboxExec(off) err = %v, want SANDBOX_UNAVAILABLE", err)
	}
}

func TestResolveSandboxTierFailClosedUnknown(t *testing.T) {
	t.Setenv("FAK_SANDBOX_TIER", "nonexistent-tier")
	_, _, err := resolveSandboxTier()
	if !sandbox.IsSandboxError(err, sandbox.ErrSandboxUnavailable) {
		t.Fatalf("resolveSandboxTier(nonexistent-tier) err = %v, want SANDBOX_UNAVAILABLE", err)
	}

	SetActiveSandbox(nil)
	_, err = handleSandboxExec(context.Background(), map[string]any{"command": "echo"})
	if !sandbox.IsSandboxError(err, sandbox.ErrSandboxUnavailable) {
		t.Fatalf("handleSandboxExec(nonexistent-tier) err = %v, want SANDBOX_UNAVAILABLE", err)
	}
}

func TestResolveSandboxTierExplicitUnavailable(t *testing.T) {
	if p, ok := sandbox.GetProvider("runsc"); ok && p.Available() {
		t.Skip("runsc is available on this host")
	}
	t.Setenv("FAK_SANDBOX_TIER", "runsc")
	_, _, err := resolveSandboxTier()
	if !sandbox.IsSandboxError(err, sandbox.ErrSandboxUnavailable) {
		t.Fatalf("resolveSandboxTier(runsc) err = %v, want SANDBOX_UNAVAILABLE", err)
	}
}
