package rsiloop

// SupportAudit summarizes prefix-only compliance and out-of-support actions.
type SupportAudit struct {
	TotalActions        int
	OutOfSupportActions int
	OutOfSupportFrac    float64
	PrefixViolations    int
}

// AuditSupport checks a proposed batch against the currently revealed prefix of tree,
// counting out-of-support targets and prefix-visibility violations.
func AuditSupport(tree *AttemptTree, revealed map[string]bool, batch []string) SupportAudit {
	var audit SupportAudit
	if tree == nil || len(batch) == 0 {
		return audit
	}
	legal := make(map[string]bool)
	for _, id := range tree.LegalActions(revealed) {
		legal[id] = true
	}
	for _, target := range batch {
		audit.TotalActions++
		if !revealed[target] {
			audit.PrefixViolations++
			audit.OutOfSupportActions++
			continue
		}
		if !legal[target] {
			audit.OutOfSupportActions++
		}
	}
	if audit.TotalActions > 0 {
		audit.OutOfSupportFrac = float64(audit.OutOfSupportActions) / float64(audit.TotalActions)
	}
	return audit
}
