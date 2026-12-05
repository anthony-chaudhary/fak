package model

import "os"

type KVLayerGroup uint8

const (
	KVGroupFull KVLayerGroup = iota
	KVGroupSlidingWindow
	KVGroupRecurrent
)

// String renders the group for witnesses and operator readouts.
func (g KVLayerGroup) String() string {
	switch g {
	case KVGroupFull:
		return "full-attention"
	case KVGroupSlidingWindow:
		return "sliding-window"
	case KVGroupRecurrent:
		return "recurrent-state"
	default:
		return "unknown"
	}
}

const kvGroupPlanes = 3

func (c Config) KVLayerGroupOf(l int) KVLayerGroup {
	if c.isLinearAttnLayer(l) {
		return KVGroupRecurrent
	}
	if c.hasKVCompressionSchedule() {
		return KVGroupFull
	}
	if c.windowForLayer(l) > 0 {
		return KVGroupSlidingWindow
	}
	return KVGroupFull
}

func (c Config) recurrentStateFloats() int {
	_, nV, kHd, vHd, _, _, convDim := c.linearAttnDims()
	recurrent := nV * kHd * vHd
	conv := 0
	if c.LinearConvKernelDim > 1 {
		conv = (c.LinearConvKernelDim - 1) * convDim
	}
	total := recurrent + conv
	if total < 0 {
		return 0
	}
	return total
}

func (c Config) KVLayerResidentPositions(l, ctx int) int {
	if ctx < 0 {
		ctx = 0
	}
	switch c.KVLayerGroupOf(l) {
	case KVGroupRecurrent:
		return 0
	case KVGroupSlidingWindow:
		if w := c.windowForLayer(l); w > 0 && ctx > w {
			return w
		}
		return ctx
	default:
		return ctx
	}
}

func (c Config) KVLayerResidentFloats(l, ctx int) int {
	if c.KVLayerGroupOf(l) == KVGroupRecurrent {
		return c.recurrentStateFloats()
	}
	stride := c.NumKVHeads * c.HeadDim
	if stride < 0 {
		stride = 0
	}
	return c.KVLayerResidentPositions(l, ctx) * stride * kvGroupPlanes
}

type KVGroupBudget struct {
	Ctx             int // context length this budget was computed at
	FullLayers      int // number of full-attention layers
	WindowLayers    int // number of sliding-window layers
	RecurrentLayers int // number of recurrent state-space layers
	FullFloats      int // resident float32 across all full-attention layers (grows with Ctx)
	WindowFloats    int // resident float32 across all sliding-window layers (caps at window)
	RecurrentFloats int // resident float32 across all recurrent layers (O(1) in Ctx)
}

// TotalFloats is the resident float32 across every group.
func (b KVGroupBudget) TotalFloats() int {
	return b.FullFloats + b.WindowFloats + b.RecurrentFloats
}

func (c Config) KVGroupBudgetAt(ctx int) KVGroupBudget {
	b := KVGroupBudget{Ctx: ctx}
	for l := 0; l < c.NumLayers; l++ {
		switch c.KVLayerGroupOf(l) {
		case KVGroupRecurrent:
			b.RecurrentLayers++
			b.RecurrentFloats += c.KVLayerResidentFloats(l, ctx)
		case KVGroupSlidingWindow:
			b.WindowLayers++
			b.WindowFloats += c.KVLayerResidentFloats(l, ctx)
		default:
			b.FullLayers++
			b.FullFloats += c.KVLayerResidentFloats(l, ctx)
		}
	}
	return b
}

func (c Config) UniformKVFloats(ctx int) int {
	if ctx < 0 {
		ctx = 0
	}
	stride := c.NumKVHeads * c.HeadDim
	if stride < 0 {
		stride = 0
	}
	nLayers := c.NumLayers
	if nLayers < 0 {
		nLayers = 0
	}
	return nLayers * ctx * stride * kvGroupPlanes
}

func HybridKVGroupsEnabled() bool {
	return os.Getenv("FAK_HYBRID_KV") == "1"
}

func (c Config) ResidentKVFloats(ctx int) int {
	if HybridKVGroupsEnabled() {
		return c.KVGroupBudgetAt(ctx).TotalFloats()
	}
	return c.UniformKVFloats(ctx)
}

func (c *KVCache) GroupBudget(ctx int) KVGroupBudget {
	return c.cfg.KVGroupBudgetAt(ctx)
}

func (p *PagedKVPool) GroupBudgetBlocks(cfg Config, ctx int) (full, window, recurrent int) {
	bt := p.blockTokens
	if bt <= 0 {
		bt = 16
	}
	for l := 0; l < cfg.NumLayers; l++ {
		switch cfg.KVLayerGroupOf(l) {
		case KVGroupRecurrent:
			// O(1) recurrent state: not paged into the token-block pool.
		case KVGroupSlidingWindow:
			window += ceilDivPositions(cfg.KVLayerResidentPositions(l, ctx), bt)
		default:
			full += ceilDivPositions(cfg.KVLayerResidentPositions(l, ctx), bt)
		}
	}
	return full, window, recurrent
}

func ceilDivPositions(pos, blockTokens int) int {
	if pos <= 0 {
		return 0
	}
	return (pos + blockTokens - 1) / blockTokens
}
