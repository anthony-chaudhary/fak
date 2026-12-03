package agentopt

import (
	"errors"
	"testing"
)

func TestPerDepthLadderGoalDAG(t *testing.T) {
	v := NewGoalHierarchyValidator()
	rule := func(d int) (int, error) {
		if d > 3 {
			return 0, errors.New("cap")
		}
		return 20, nil
	}
	ok := []GoalNode{{ID: "a", Description: "do x", MaxTurns: 20, TargetPaths: []string{"x/"}}}
	if rep := v.ValidateAtDepth(ok, 3, rule); !rep.Valid {
		t.Fatalf("within-ladder DAG refused: %v", rep.Violations)
	}
	wide := []GoalNode{{ID: "a", Description: "do x", MaxTurns: 21, TargetPaths: []string{"x/"}}}
	if rep := v.ValidateAtDepth(wide, 3, rule); rep.Valid || !rep.TurnBudgetExceeded {
		t.Fatalf("depth-3 21 turns must be refused: %+v", rep)
	}
	if rep := v.ValidateAtDepth(ok, 4, rule); rep.Valid {
		t.Fatal("depth above cap must be refused")
	}
}
