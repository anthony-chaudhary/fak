package rsiloop

// PortfolioCandidate represents a legal candidate action with its role.
type PortfolioCandidate struct {
	TargetID string
	ParentID string
	Role     string // "exploit", "explore", or "recovery"
	Priority float64
}

// ComposePortfolioBatch selects up to width candidates for one round:
// - at most one "recovery" candidate (never displacing exploit/explore)
// - never schedules both a parent and its child in the same batch
// - fills remaining slots so workers do not idle while legal candidates exist.
func ComposePortfolioBatch(candidates []PortfolioCandidate, width int) []string {
	if width <= 0 || len(candidates) == 0 {
		return nil
	}

	selected := make([]string, 0, width)
	selectedSet := make(map[string]bool, width)
	recoveryUsed := false

	canAdd := func(c PortfolioCandidate) bool {
		if selectedSet[c.TargetID] {
			return false
		}
		if c.ParentID != "" && selectedSet[c.ParentID] {
			return false
		}
		for _, sid := range selected {
			if sid == c.ParentID {
				return false
			}
		}
		return true
	}

	// Pass 1: pick exploit and explore first, plus at most one recovery.
	for _, role := range []string{"exploit", "explore", "recovery"} {
		for _, c := range candidates {
			if len(selected) >= width {
				return selected
			}
			if c.Role != role || !canAdd(c) {
				continue
			}
			if role == "recovery" {
				if recoveryUsed {
					continue
				}
				recoveryUsed = true
			}
			selected = append(selected, c.TargetID)
			selectedSet[c.TargetID] = true
		}
	}

	// Pass 2: backfill any remaining idle slots with non-recovery legal candidates.
	for _, c := range candidates {
		if len(selected) >= width {
			break
		}
		if c.Role == "recovery" || !canAdd(c) {
			continue
		}
		selected = append(selected, c.TargetID)
		selectedSet[c.TargetID] = true
	}
	return selected
}
