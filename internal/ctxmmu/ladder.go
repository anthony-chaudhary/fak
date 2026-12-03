package ctxmmu

import (
	"errors"
	"sort"
)

// ErrShortPromptRejected is returned by PutWithID when the short-prompt
// admission guard refuses a prompt that would evict much longer resident anchors.
var ErrShortPromptRejected = errors.New("ctxmmu: short prompt rejected by admission guard")

const shortPromptLongRatio = 4

func isTokenPrefix(prefix, full []int) bool {
	if len(prefix) > len(full) {
		return false
	}
	for i, t := range prefix {
		if full[i] != t {
			return false
		}
	}
	return true
}

// ladderAnchorsLocked returns the lengths of resident entries that are strict
// prefixes of tokens, ascending. Caller holds c.mu.
func (c *TieredPromptCache) ladderAnchorsLocked(tokens []int) []int {
	return c.ladderAnchorsForTenantLocked("", tokens)
}

func (c *TieredPromptCache) ladderAnchorsForTenantLocked(tenantRef string, tokens []int) []int {
	var out []int
	for _, e := range c.entries {
		if e.TenantRef == tenantRef && len(e.Tokens) < len(tokens) && isTokenPrefix(e.Tokens, tokens) {
			out = append(out, len(e.Tokens))
		}
	}
	sort.Ints(out)
	return out
}

// Ladder returns the entry's reusable-depth ladder: every already-evaluated
// shorter anchor at or below restoreLen, plus the entry's own length when it
// is at or below restoreLen, ascending. Use restoreLen = matched length from a
// partial hit. The ladder survives trims (rungs above the new length drop).
func (c *TieredPromptCache) Ladder(entry *PromptEntry, restoreLen int) []int {
	if entry == nil {
		return nil
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	var out []int
	for _, a := range entry.anchors {
		if a <= restoreLen && a <= len(entry.Tokens) {
			out = append(out, a)
		}
	}
	if n := len(entry.Tokens); n <= restoreLen {
		out = append(out, n)
	}
	return out
}

// extensionsAtLeastLocked reports whether at least n other resident entries
// extend entry's tokens (i.e. entry is an interior rung beneath n deeper ones).
func (c *TieredPromptCache) extensionsAtLeastLocked(entry *PromptEntry, n int) bool {
	count := 0
	for _, e := range c.entries {
		if e != entry && e.TenantRef == entry.TenantRef && len(e.Tokens) > len(entry.Tokens) && isTokenPrefix(entry.Tokens, e.Tokens) {
			if count++; count >= n {
				return true
			}
		}
	}
	return false
}

// ladderVictimLocked picks the first entry in role-then-LRU order that is an
// interior rung (not among its lineage's deepest LadderRetainDepth). It returns
// "" when the ladder is disabled or every entry is protected, so the caller
// falls back to flat eviction and forced shedding still reaches its target.
func (c *TieredPromptCache) ladderVictimLocked() string {
	n := c.config.LadderRetainDepth
	if n <= 0 {
		return ""
	}
	for _, list := range [][]string{c.assistantLRU, c.userLRU, c.systemLRU} {
		for _, id := range list {
			if e, ok := c.entries[id]; ok && c.extensionsAtLeastLocked(e, n) {
				return id
			}
		}
	}
	return ""
}

// shortPromptRejectedLocked implements the admission guard: refuse a prompt
// shorter than MinSlotTokens when the cache is full and every resident entry is
// at least 4x longer than it.
func (c *TieredPromptCache) shortPromptRejectedLocked(tokenCount int, byteSize int64) bool {
	floor := c.config.MinSlotTokens
	if floor <= 0 || tokenCount >= floor || len(c.entries) == 0 || !c.shouldEvict(tokenCount, byteSize) {
		return false
	}
	for _, e := range c.entries {
		if len(e.Tokens) < shortPromptLongRatio*tokenCount {
			return false
		}
	}
	return true
}
