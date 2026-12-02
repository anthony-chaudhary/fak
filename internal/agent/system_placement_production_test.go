package agent

import (
	"strings"
	"testing"
)

// fak-test:runtime fast est=10ms lane=default
// The Inkling 2 production constructors declare their placement (inkling2Placement), so the
// runner's placeSystemMessages fold is reachable from a real backend. The checkpoint renders
// a system message anywhere, so the declaration is SystemPlacementAny and nothing folds.
func TestSystemPlacementInkling2ConstructorsDeclareAny(t *testing.T) {
	run, ok := NewInkling2RunPlanner("inkling2", nil, nil, 0).(*inkling2RunPlanner)
	if !ok {
		t.Fatal("NewInkling2RunPlanner did not return *inkling2RunPlanner")
	}
	if run.placement != SystemPlacementAny {
		t.Fatalf("NewInkling2RunPlanner placement = %v, want any", run.placement)
	}
	dev, ok := NewInkling2DeviceRunPlanner("inkling2", nil, nil, nil, 0).(*inkling2RunPlanner)
	if !ok {
		t.Fatal("NewInkling2DeviceRunPlanner did not return *inkling2RunPlanner")
	}
	if dev.placement != SystemPlacementAny {
		t.Fatalf("NewInkling2DeviceRunPlanner placement = %v, want any", dev.placement)
	}
}

// fak-test:runtime fast est=10ms lane=default
// The goal continuation production constructor carries the declared placement through
// WithGoalPlacement: a leading-only backend folds the world-state message, and the default
// constructor (no option) leaves it as a system message.
func TestSystemPlacementGoalConstructorWitness(t *testing.T) {
	env := map[string]string{"branch": "main"}

	folded := NewGoalContinuationSession("g1", "ship", WithGoalPlacement(SystemPlacementLeadingOnly))
	_, msg := folded.FormatWorldState(env, true)
	if msg.Role != RoleUser || !strings.HasPrefix(msg.Content, "[system]\n<codex_internal_context") {
		t.Fatalf("constructor with leading-only placement did not fold: role=%q content=%q", msg.Role, msg.Content)
	}

	plain := NewGoalContinuationSession("g1", "ship")
	if plain.Placement != SystemPlacementAny {
		t.Fatalf("default constructor placement = %v, want any", plain.Placement)
	}
	_, plainMsg := plain.FormatWorldState(env, true)
	if plainMsg.Role != RoleSystem {
		t.Fatalf("default constructor folded the world-state message: role=%q", plainMsg.Role)
	}
}
