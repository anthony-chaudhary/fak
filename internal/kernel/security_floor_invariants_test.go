package kernel

import (
	"context"
	"sync/atomic"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

type toggleAdj struct {
	deny atomic.Bool
	r    abi.ReasonCode
}

func (a *toggleAdj) Adjudicate(_ context.Context, _ *abi.ToolCall) abi.Verdict {
	if a.deny.Load() {
		return abi.Verdict{Kind: abi.VerdictDeny, Reason: a.r, By: "toggleAdj"}
	}
	return abi.Verdict{Kind: abi.VerdictAllow, By: "toggleAdj"}
}

func (a *toggleAdj) Caps() []abi.Capability { return nil }

func TestSecurityFloorInvariants(t *testing.T) {
	setup()
	ctx := context.Background()

	// Register global vDSO FastPath
	abi.RegisterFastPath(1, fakeFP{hit: true})
	eng := &countEngine{}
	abi.RegisterEngine("e", eng)

	t.Run("AdjudicationDominatesGlobalFastPathInSubmit", func(t *testing.T) {
		// 1. Explicit Deny in Adjudicator blocks kernel.Submit despite global vDSO fastpath
		kDeny := New("e", WithAdjudicators([]abi.Adjudicator{
			fakeAdj{abi.Verdict{Kind: abi.VerdictDeny, Reason: abi.ReasonPolicyBlock, By: "policy"}},
		}))

		c := call("read_x", "{}")
		h, v := kDeny.Submit(ctx, c)
		if v.Kind != abi.VerdictDeny || v.Reason != abi.ReasonPolicyBlock {
			t.Fatalf("Submit on kDeny must be Deny/POLICY_BLOCK, got %+v", v)
		}
		if kDeny.Counters().VDSOHits != 0 {
			t.Fatalf("kDeny VDSOHits = %d, want 0", kDeny.Counters().VDSOHits)
		}
		if kDeny.Counters().Denies != 1 {
			t.Fatalf("kDeny Denies = %d, want 1", kDeny.Counters().Denies)
		}
		// Confirm handle test reports ready and Reap reports error
		res, err := kDeny.Reap(ctx, h)
		if err != nil {
			t.Fatalf("Reap error: %v", err)
		}
		if res.Status != abi.StatusError {
			t.Fatalf("Reap status: got %v, want StatusError", res.Status)
		}

		// 2. Per-kernel WithAdjudicators isolation: kAllow in the same process hits vDSO
		kAllow := New("e", WithAdjudicators([]abi.Adjudicator{
			fakeAdj{abi.Verdict{Kind: abi.VerdictAllow, By: "policy"}},
		}))

		hAllow, vAllow := kAllow.Submit(ctx, c)
		if vAllow.Kind != abi.VerdictAllow || vAllow.By != "vdso" {
			t.Fatalf("Submit on kAllow must be Allow/vdso, got %+v", vAllow)
		}
		if kAllow.Counters().VDSOHits != 1 {
			t.Fatalf("kAllow VDSOHits = %d, want 1", kAllow.Counters().VDSOHits)
		}
		resAllow, err := kAllow.Reap(ctx, hAllow)
		if err != nil {
			t.Fatalf("Reap allow error: %v", err)
		}
		if resAllow.Status != abi.StatusOK || resAllow.Meta["served_by"] != "fp" {
			t.Fatalf("Reap allow result: %+v", resAllow)
		}

		// 3. Live tightening (SetPolicy / dynamic toggle) immediately dominates vDSO
		dynAdj := &toggleAdj{r: abi.ReasonPolicyBlock}
		kDyn := New("e", WithAdjudicators([]abi.Adjudicator{dynAdj}))

		// Initially allowing: hits vDSO
		h1, v1 := kDyn.Submit(ctx, c)
		if v1.Kind != abi.VerdictAllow || v1.By != "vdso" {
			t.Fatalf("Initial kDyn Submit: got %+v, want Allow/vdso", v1)
		}
		if kDyn.Counters().VDSOHits != 1 {
			t.Fatalf("kDyn VDSOHits = %d, want 1", kDyn.Counters().VDSOHits)
		}
		if _, err := kDyn.Reap(ctx, h1); err != nil {
			t.Fatalf("Reap initial error: %v", err)
		}

		// Tighten policy to deny: MUST immediately dominate vDSO
		dynAdj.deny.Store(true)
		h2, v2 := kDyn.Submit(ctx, c)
		if v2.Kind != abi.VerdictDeny || v2.Reason != abi.ReasonPolicyBlock {
			t.Fatalf("Tightened kDyn Submit: got %+v, want Deny/POLICY_BLOCK", v2)
		}
		if kDyn.Counters().VDSOHits != 1 {
			t.Fatalf("Tightened kDyn must not increment VDSOHits: %d", kDyn.Counters().VDSOHits)
		}
		if kDyn.Counters().Denies != 1 {
			t.Fatalf("Tightened kDyn Denies = %d, want 1", kDyn.Counters().Denies)
		}
		res2, err := kDyn.Reap(ctx, h2)
		if err != nil {
			t.Fatalf("Reap tightened error: %v", err)
		}
		if res2.Status != abi.StatusError {
			t.Fatalf("Reap tightened status: got %v, want StatusError", res2.Status)
		}
	})
}
