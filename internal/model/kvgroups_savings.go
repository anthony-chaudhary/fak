package model

import "fmt"

type KVGroupSavings struct {
	Ctx           int           // context length the readout was computed at
	Budget        KVGroupBudget // the per-group split behind the totals
	GroupedFloats int           // resident float32 under grouped allocation (Budget.TotalFloats)
	UniformFloats int           // resident float32 under the pre-grouping uniform allocation
	SavedFloats   int           // UniformFloats - GroupedFloats; SIGNED (negative below break-even)
	SavedFraction float64       // SavedFloats / UniformFloats; 0 when UniformFloats == 0
}

func (c Config) KVGroupSavingsAt(ctx int) KVGroupSavings {
	b := c.KVGroupBudgetAt(ctx)
	grouped := b.TotalFloats()
	uniform := c.UniformKVFloats(ctx)
	saved := uniform - grouped
	frac := 0.0
	if uniform > 0 {
		frac = float64(saved) / float64(uniform)
	}
	return KVGroupSavings{
		Ctx:           ctx,
		Budget:        b,
		GroupedFloats: grouped,
		UniformFloats: uniform,
		SavedFloats:   saved,
		SavedFraction: frac,
	}
}

func (s KVGroupSavings) SavedBytes() int { return s.SavedFloats * 4 }

func (s KVGroupSavings) Readout() string {
	return fmt.Sprintf(
		"hybrid-KV ctx=%d: grouped %d vs uniform %d float32 (saved %.1f%%; layers %d full / %d window / %d recurrent)",
		s.Ctx, s.GroupedFloats, s.UniformFloats, s.SavedFraction*100,
		s.Budget.FullLayers, s.Budget.WindowLayers, s.Budget.RecurrentLayers,
	)
}
