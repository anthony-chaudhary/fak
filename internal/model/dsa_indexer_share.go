package model

import (
	"strconv"
	"sync"
)

type dsaIndexerGroupCache struct {
	mu       sync.Mutex
	groups   map[string]dsaIndexerGroupEntry
	computes int
}

// dsaIndexerGroupEntry is one group's cached selection for one decode step.
type dsaIndexerGroupEntry struct {
	step      int
	selection [][]int
	digest    string
}

// newDSAIndexerGroupCache returns an empty group-scoped selection cache.
func newDSAIndexerGroupCache() *dsaIndexerGroupCache {
	return &dsaIndexerGroupCache{groups: make(map[string]dsaIndexerGroupEntry)}
}

func (c *dsaIndexerGroupCache) Select(group string, step int, scores [][]float64, queryPositions, keyPositions []int, topK int) ([][]int, bool) {
	if c == nil || group == "" {
		return nil, false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if e, ok := c.groups[group]; ok && e.step == step {
		return cloneIndexDecision(e.selection), true
	}
	selection, ok := dsaTopKIndices(scores, queryPositions, keyPositions, topK)
	if !ok {
		return nil, false
	}
	c.groups[group] = dsaIndexerGroupEntry{
		step:      step,
		selection: cloneIndexDecision(selection),
		digest:    dsaIndexDigest(selection),
	}
	c.computes++
	return cloneIndexDecision(selection), true
}

func (c *dsaIndexerGroupCache) Computes() int {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.computes
}

func (c *dsaIndexerGroupCache) Digest(group string, step int) string {
	if c == nil {
		return ""
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if e, ok := c.groups[group]; ok && e.step == step {
		return e.digest
	}
	return ""
}

func (c *dsaIndexerGroupCache) Invalidate(group string) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	delete(c.groups, group)
}

func dsaIndexerGroupForLayer(cfg Config, layer int) (string, bool) {
	if layer < 0 || layer >= cfg.NumLayers {
		return "", false
	}
	source, group := -1, -1
	for l := 0; l < cfg.NumLayers; l++ {
		switch glmDsaIndexerKind(cfg, l) {
		case "full":
			source = l
		case "dense":
			source = -1
		case "shared":
			if source < 0 {
				return "", false
			}
		default:
			return "", false
		}
		if l == layer {
			group = source
		}
	}
	if group < 0 {
		return "", false
	}
	return "indexer-layer-" + strconv.Itoa(group), true
}

func (c *dsaIndexerGroupCache) SelectForLayer(cfg Config, layer, step int, scores [][]float64, queryPositions, keyPositions []int, topK int) ([][]int, bool) {
	group, ok := dsaIndexerGroupForLayer(cfg, layer)
	if !ok {
		return nil, false
	}
	return c.Select(group, step, scores, queryPositions, keyPositions, topK)
}
