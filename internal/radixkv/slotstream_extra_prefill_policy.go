package radixkv

const (
	DefaultPrefillPassTokens      = 256
	DefaultPrefillReadScopeTokens = 8192
	FusedAttnReadScopeTokens      = 16384
)

// PrefillReadGroup represents a group of compute passes sharing one expert read.
type PrefillReadGroup struct {
	StartToken int
	EndToken   int
	PassCount  int
}

// PlanPrefillReadGroups partitions totalTokens into read scopes of up to
// 8192 tokens (or 16384 on fused-attention profiles) over 256-row compute passes,
// so multiple passes share one expert read.
func PlanPrefillReadGroups(totalTokens, passTokens int, fusedAttention bool) []PrefillReadGroup {
	if totalTokens <= 0 {
		return nil
	}
	if passTokens <= 0 {
		passTokens = DefaultPrefillPassTokens
	}
	scopeLimit := DefaultPrefillReadScopeTokens
	if fusedAttention {
		scopeLimit = FusedAttnReadScopeTokens
	}
	if scopeLimit < passTokens {
		scopeLimit = passTokens
	}

	var groups []PrefillReadGroup
	for start := 0; start < totalTokens; {
		end := min(start+scopeLimit, totalTokens)
		span := end - start
		passes := (span + passTokens - 1) / passTokens
		groups = append(groups, PrefillReadGroup{
			StartToken: start,
			EndToken:   end,
			PassCount:  passes,
		})
		start = end
	}
	return groups
}
