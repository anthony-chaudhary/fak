package kvmmu

import (
	"errors"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// fak-test:runtime fast est=1ms
func TestContextHostTierLedgerE2E(t *testing.T) {
	t.Parallel()

	ctx := NewBackend(nil)
	ledger := NewPhysicalPoolLedger(PoolCapacity{
		DeviceBytes: 1000,
		HostBytes:   2000,
	})
	ctx.setTierLedger(ledger)
	if ctx.tierLedger() != ledger {
		t.Fatalf("tierLedger() = %p, want %p", ctx.tierLedger(), ledger)
	}

	// Admit a mixed device + host plan that fits within both ceilings.
	fitPlan := compute.MemoryPlan{
		{Class: compute.MemoryWeights, Bytes: 600, Scope: compute.MemoryScopeDevice},
		{Class: compute.MemoryOffload, Bytes: 1500, Scope: compute.MemoryScopeHost},
	}
	if err := ctx.admitTierPlan(fitPlan); err != nil {
		t.Fatalf("admitTierPlan(fit) = %v, want nil", err)
	}

	// Charge both device and pinned-host tiers through the Context caller seam.
	if err := ctx.chargeTier("weights-shard", RowDevice, 600); err != nil {
		t.Fatalf("chargeTier(device) = %v", err)
	}
	if err := ctx.chargeTier("engram-host-table", RowHost, 1500); err != nil {
		t.Fatalf("chargeTier(host) = %v", err)
	}
	if got := ledger.TotalCharged(); got != 2100 {
		t.Fatalf("TotalCharged() = %d, want 2100", got)
	}
	if got := ledger.RowFree(RowHost); got != 500 {
		t.Fatalf("RowFree(RowHost) = %d, want 500", got)
	}

	// A host-tier overrun must refuse with typed *compute.FitError (FitTooBig, MemoryScopeHost).
	overHost := compute.MemoryPlan{
		{Class: compute.MemoryOffload, Bytes: 501, Scope: compute.MemoryScopeHost},
	}
	err := ctx.admitTierPlan(overHost)
	var fitErr *compute.FitError
	if !errors.As(err, &fitErr) {
		t.Fatalf("admitTierPlan(overHost) = %v, want *compute.FitError", err)
	}
	if fitErr.Verdict != compute.FitTooBig || fitErr.Scope != compute.MemoryScopeHost {
		t.Fatalf("FitError = {Verdict:%v Scope:%v}, want {FitTooBig MemoryScopeHost}", fitErr.Verdict, fitErr.Scope)
	}

	// Releasing the host shard frees its capacity so the plan now admits.
	freed, ok := ctx.releaseTier("engram-host-table")
	if !ok || freed != 1500 {
		t.Fatalf("releaseTier(engram-host-table) = (%d, %v), want (1500, true)", freed, ok)
	}
	if err := ctx.admitTierPlan(overHost); err != nil {
		t.Fatalf("admitTierPlan(overHost after release) = %v, want nil", err)
	}
}
