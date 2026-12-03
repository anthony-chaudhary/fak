package ggufload

import (
	"math"
	"sync"
	"time"
)

// inkling2StepCosts tracks measured per-width verify latency, draft overhead,
// and token acceptance rate to select the throughput-optimal speculative depth.
// Choosing depth 0 selects a 1-row plain decode step (automatic draft-off).
type inkling2StepCosts struct {
	mu           sync.Mutex
	maxDepth     int
	alphaEMA     float64
	hasAlpha     bool
	draftNs      float64
	hasDraft     bool
	widthNs      []float64
	hasWidth     []bool
	emaSmoothing float64
}

// newInkling2StepCosts creates a step-cost chooser bounded by maxDepth.
func newInkling2StepCosts(maxDepth int) *inkling2StepCosts {
	if maxDepth < 1 {
		maxDepth = 1
	}
	return &inkling2StepCosts{
		maxDepth:     maxDepth,
		alphaEMA:     0.65,
		emaSmoothing: 0.25,
		widthNs:      make([]float64, maxDepth+2),
		hasWidth:     make([]bool, maxDepth+2),
	}
}

// ObserveCost records the wall-clock duration of a width-row step (width=1 is
// plain decode or 1-row verify; width=depth+1 is speculative verify).
func (c *inkling2StepCosts) ObserveCost(width int, took time.Duration) {
	if c == nil || width < 1 || took <= 0 {
		return
	}
	ns := float64(took.Nanoseconds())
	c.mu.Lock()
	defer c.mu.Unlock()
	if width >= len(c.widthNs) {
		return
	}
	if !c.hasWidth[width] {
		c.widthNs[width] = ns
		c.hasWidth[width] = true
		return
	}
	c.widthNs[width] = (1-c.emaSmoothing)*c.widthNs[width] + c.emaSmoothing*ns
}

// ObserveDraftCost records the wall-clock duration of proposing a draft block.
func (c *inkling2StepCosts) ObserveDraftCost(took time.Duration) {
	if c == nil || took <= 0 {
		return
	}
	ns := float64(took.Nanoseconds())
	c.mu.Lock()
	defer c.mu.Unlock()
	if !c.hasDraft {
		c.draftNs = ns
		c.hasDraft = true
		return
	}
	c.draftNs = (1-c.emaSmoothing)*c.draftNs + c.emaSmoothing*ns
}

// ObserveAcceptance updates the EMA token acceptance rate from one verify round.
func (c *inkling2StepCosts) ObserveAcceptance(drafted, accepted int) {
	if c == nil || drafted <= 0 {
		return
	}
	if accepted < 0 {
		accepted = 0
	}
	if accepted > drafted {
		accepted = drafted
	}
	// Estimate per-step geometric acceptance p from mean accepted length E[A]
	// bounded by drafted: for small drafted, accepted/drafted is a clean proxy
	// clamped to [0, 1].
	obs := float64(accepted) / float64(drafted)
	c.mu.Lock()
	defer c.mu.Unlock()
	if !c.hasAlpha {
		c.alphaEMA = obs
		c.hasAlpha = true
		return
	}
	c.alphaEMA = (1-c.emaSmoothing)*c.alphaEMA + c.emaSmoothing*obs
}

func (c *inkling2StepCosts) estimateWidthNsLocked(width int) float64 {
	if width < 1 {
		width = 1
	}
	if width < len(c.widthNs) && c.hasWidth[width] {
		return c.widthNs[width]
	}
	// Interpolate/extrapolate from nearest measured widths.
	lowW, highW := -1, -1
	for w := width - 1; w >= 1; w-- {
		if w < len(c.widthNs) && c.hasWidth[w] {
			lowW = w
			break
		}
	}
	for w := width + 1; w < len(c.widthNs); w++ {
		if c.hasWidth[w] {
			highW = w
			break
		}
	}
	if lowW > 0 && highW > 0 {
		t := float64(width-lowW) / float64(highW-lowW)
		return c.widthNs[lowW] + t*(c.widthNs[highW]-c.widthNs[lowW])
	}
	if lowW > 0 {
		// Default marginal per-row verify cost ~15% of width-1 cost when unmeasured.
		base := c.widthNs[lowW]
		return base * (1.0 + 0.15*float64(width-lowW))
	}
	if highW > 0 {
		return c.widthNs[highW]
	}
	return float64(width) * 1e6
}

func (c *inkling2StepCosts) expectedTokensLocked(depth int) float64 {
	if depth <= 0 {
		return 1.0
	}
	a := c.alphaEMA
	if a <= 0 {
		return 1.0
	}
	if a >= 1.0 {
		return float64(depth + 1)
	}
	return (1.0 - math.Pow(a, float64(depth+1))) / (1.0 - a)
}

// SelectDepth returns the draft depth in [0, min(maxDepth, c.maxDepth)] that
// maximizes expected accepted tokens per nanosecond. Returning 0 selects 1-row
// plain decode (automatic draft-off).
func (c *inkling2StepCosts) SelectDepth(maxDepth int) int {
	if c == nil || maxDepth <= 0 {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	limit := min(maxDepth, c.maxDepth)
	bestDepth := 0
	bestRate := 0.0
	for k := 0; k <= limit; k++ {
		costNs := c.estimateWidthNsLocked(k + 1)
		if k > 0 && c.hasDraft {
			costNs += c.draftNs
		}
		if costNs <= 0 {
			continue
		}
		rate := c.expectedTokensLocked(k) / costNs
		if k == 0 || rate > bestRate {
			bestRate = rate
			bestDepth = k
		}
	}
	return bestDepth
}

// AcceptanceRate returns the current EMA acceptance rate.
func (c *inkling2StepCosts) AcceptanceRate() float64 {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.alphaEMA
}
