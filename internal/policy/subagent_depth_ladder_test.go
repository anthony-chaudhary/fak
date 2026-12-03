package policy

import (
	"errors"
	"strings"
	"testing"
)

func TestPerDepthLadderDefaultAndInspect(t *testing.T) {
	var r *SubagentDepthRule
	l, err := r.LadderLevel(1)
	if err != nil || l != DefaultDepthLadder[0] {
		t.Fatalf("depth1 = %+v, %v", l, err)
	}
	l, _ = r.LadderLevel(DefaultMaxSubagentDepth)
	if l != DefaultDepthLadder[2] {
		t.Fatalf("deep level should extend last rung, got %+v", l)
	}
	if _, err := r.LadderLevel(DefaultMaxSubagentDepth + 1); !errors.Is(err, ErrSubagentDepthExceeded) {
		t.Fatalf("ladder must not admit a depth the cap forbids: %v", err)
	}
	if s := r.DescribeLadder(2); !strings.Contains(s, "tier=medium") {
		t.Fatalf("describe: %s", s)
	}
}

func TestPerDepthLadderManifestCompile(t *testing.T) {
	rt, err := ParseRuntime([]byte(`{"subagent_depth":{"max_depth":3,"ladder":[
	 {"tier":"frontier","max_turns":10,"context_share_pct":50,"parallelism":2},
	 {"tier":"small","max_turns":5,"context_share_pct":20,"parallelism":1}]}}`))
	if err != nil {
		t.Fatal(err)
	}
	if l, _ := rt.SubagentDepth.LadderLevel(3); l.MaxTurns != 5 {
		t.Fatalf("level 3 should extend last rung: %+v", l)
	}
	for name, js := range map[string]string{
		"widening":   `{"subagent_depth":{"max_depth":3,"ladder":[{"tier":"small","max_turns":5,"context_share_pct":20,"parallelism":1},{"tier":"small","max_turns":9,"context_share_pct":20,"parallelism":1}]}}`,
		"bad tier":   `{"subagent_depth":{"max_depth":3,"ladder":[{"tier":"huge","max_turns":5,"context_share_pct":20,"parallelism":1}]}}`,
		"no witness": `{"subagent_depth":{"max_depth":3,"ladder":[{"tier":"small","max_turns":5,"context_share_pct":20,"parallelism":1},{"tier":"small","max_turns":9,"context_share_pct":20,"parallelism":1}],"escalations":[{"depth":2}]}}`,
	} {
		if _, err := ParseRuntime([]byte(js)); err == nil {
			t.Errorf("%s: want compile error", name)
		}
	}
	ok := `{"subagent_depth":{"max_depth":3,"ladder":[{"tier":"small","max_turns":5,"context_share_pct":20,"parallelism":1},{"tier":"small","max_turns":9,"context_share_pct":20,"parallelism":1}],"escalations":[{"depth":2,"reason":"reviewer needs room"}]}}`
	if _, err := ParseRuntime([]byte(ok)); err != nil {
		t.Fatalf("witnessed escalation should compile: %v", err)
	}
}

func TestDepthWideningRefused(t *testing.T) {
	r := &SubagentDepthRule{MaxDepth: 4}
	own := DefaultDepthLadder[1] // depth 2
	for axis, mut := range map[string]func(*DepthLevel){
		AxisTurns:       func(l *DepthLevel) { l.MaxTurns++ },
		AxisContext:     func(l *DepthLevel) { l.ContextSharePct++ },
		AxisTier:        func(l *DepthLevel) { l.Tier = TierFrontier },
		AxisParallelism: func(l *DepthLevel) { l.Parallelism++ },
	} {
		d := own
		mut(&d)
		err := r.AdmitChildBudget(2, d)
		var we *DepthWideningError
		if !errors.Is(err, ErrDepthWidening) || !errors.As(err, &we) || we.Axis != axis {
			t.Errorf("axis %s: got %v", axis, err)
		}
	}
	if err := r.AdmitChildBudget(2, own); err != nil {
		t.Errorf("exact level must be admitted: %v", err)
	}
	if err := r.AdmitChildBudget(5, own); !errors.Is(err, ErrSubagentDepthExceeded) {
		t.Errorf("cap must still hold: %v", err)
	}
}

func TestDepthWideningRefusedVsParent(t *testing.T) {
	r := &SubagentDepthRule{MaxDepth: 3,
		Ladder:      []DepthLevel{{TierSmall, 5, 20, 1}, {TierSmall, 9, 20, 1}},
		Escalations: []DepthEscalation{{Depth: 2, Reason: "witnessed"}}}
	if err := r.AdmitChildBudget(2, DepthLevel{TierSmall, 9, 20, 1}); err != nil {
		t.Fatalf("granted escalation should admit: %v", err)
	}
	// depth 3 extends depth-2 rung (9 turns) and has no escalation; a child at 3
	// declaring 9 does not widen its parent (9), but 10 exceeds the ladder.
	if err := r.AdmitChildBudget(3, DepthLevel{TierSmall, 10, 20, 1}); !errors.Is(err, ErrDepthWidening) {
		t.Fatalf("want widening, got %v", err)
	}
}
