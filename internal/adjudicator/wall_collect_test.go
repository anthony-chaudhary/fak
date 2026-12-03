package adjudicator

import (
	"context"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

func TestEvaluateAllWallsCollectsMultipleClosedWalls(t *testing.T) {
	adj := New(Policy{
		Posture:         PostureFailClosed,
		Allow:           map[string]bool{"read_file": true},
		Deny:            map[string]abi.ReasonCode{"write_secret": abi.ReasonPolicyBlock},
		SelfModifyGlobs: []string{"AGENTS.md"},
	})

	call := inlineCall("write_secret", `{"path":"AGENTS.md"}`)
	eval := adj.EvaluateAllWalls(context.Background(), call)
	if eval.Allowed {
		t.Fatal("expected Allowed=false when multiple walls close")
	}
	if len(eval.Walls) < 3 {
		t.Fatalf("expected collect-all to report >=3 closed walls (name_deny, self_modify_path, default_deny), got %d: %+v", len(eval.Walls), eval.Walls)
	}
	if eval.ClosedSetKey == "" {
		t.Fatal("expected non-empty ClosedSetKey")
	}

	seen := map[string]bool{}
	for _, w := range eval.Walls {
		seen[w.Wall] = true
	}
	for _, want := range []string{"name_deny", "self_modify_path", "default_deny"} {
		if !seen[want] {
			t.Errorf("missing expected closed wall %q in %+v", want, eval.Walls)
		}
	}

	for _, h := range eval.Hints {
		if strings.Contains(strings.ToLower(h.Summary), "read_file") {
			t.Errorf("repair hint leaked policy grant 'read_file': %+v", h)
		}
	}
}

func TestComputeClosedSetKeyOrderIndependent(t *testing.T) {
	w1 := ClosedWall{Wall: "name_deny", Domain: WallDomainCapability, Reason: abi.ReasonPolicyBlock}
	w2 := ClosedWall{Wall: "self_modify_path", Domain: WallDomainSecurity, Reason: abi.ReasonSelfModify}

	k1 := ComputeClosedSetKey([]ClosedWall{w1, w2})
	k2 := ComputeClosedSetKey([]ClosedWall{w2, w1})
	k3 := ComputeClosedSetKey([]ClosedWall{w2, w1, w2})

	if k1 == "" || k1 != k2 || k1 != k3 {
		t.Fatalf("expected order-independent/deduped ClosedSetKey, got k1=%q k2=%q k3=%q", k1, k2, k3)
	}
}
