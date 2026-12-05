package ctxmmu

import (
	"errors"
	"sort"
)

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
