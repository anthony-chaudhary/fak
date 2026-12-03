package agentopt

import "fmt"

// DepthTurnLimit resolves the per-depth ladder turn limit, or an error when the
// hard depth cap forbids the depth.
type DepthTurnLimit func(depth int) (int, error)

// ValidateAtDepth validates a goal DAG that would run as subagents at depth
// (issue #13513): the usual ValidateGoalDAG findings plus a refusal for any
// subtask whose turn budget exceeds the resolved per-depth ladder level, or
// whose depth the hard cap forbids. turnLimit resolves the per-depth ladder (callers adapt policy.SubagentDepthRule.LadderLevel; agentopt cannot import policy: tier DAG).
func (v *GoalHierarchyValidator) ValidateAtDepth(nodes []GoalNode, depth int, turnLimit DepthTurnLimit) ValidationReport {
	rep := v.ValidateGoalDAG(nodes)
	limit, err := turnLimit(depth)
	if err != nil {
		rep.Valid = false
		rep.Violations = append(rep.Violations, fmt.Sprintf("depth ladder violation: %v", err))
		return rep
	}
	for _, n := range nodes {
		if n.MaxTurns > limit {
			msg := fmt.Sprintf("depth ladder violation: subtask %q turns (%d) exceed depth-%d ladder limit (%d)", n.ID, n.MaxTurns, depth, limit)
			rep.TurnBudgetViolations = append(rep.TurnBudgetViolations, TurnViolation{TaskID: n.ID, MaxTurns: n.MaxTurns, Reason: msg})
			rep.TurnBudgetExceeded = true
			rep.Violations = append(rep.Violations, msg)
			rep.Valid = false
		}
	}
	return rep
}
