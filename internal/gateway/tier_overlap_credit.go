package gateway

import "math"

type OverlapTier int

const (
	TierDevice OverlapTier = iota
	TierHost
	TierShared
	TierDisk
)

type TierWeights struct {
	Device float64
	Host   float64
	Shared float64
	Disk   float64
}

func DefaultTierWeights() TierWeights {
	return TierWeights{Device: 1.0, Host: 0.75, Shared: 0.5, Disk: 0.25}
}

func (w TierWeights) valid() bool {
	for _, v := range []float64{w.Device, w.Host, w.Shared, w.Disk} {
		if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
			return false
		}
	}
	return true
}

func (w TierWeights) weightFor(t OverlapTier) (float64, bool) {
	switch t {
	case TierDevice:
		return w.Device, true
	case TierHost:
		return w.Host, true
	case TierShared:
		return w.Shared, true
	case TierDisk:
		return w.Disk, true
	default:
		return 0, false
	}
}

type TierHeldOverlap struct {
	Tier   OverlapTier
	Blocks int
}

func TierWeightedOverlapCredit(w TierWeights, held []TierHeldOverlap) float64 {
	if !w.valid() {
		return 0
	}
	total := 0.0
	for _, h := range held {
		if h.Blocks <= 0 {
			continue
		}
		wt, ok := w.weightFor(h.Tier)
		if !ok {
			continue
		}
		total += float64(h.Blocks) * wt
	}
	return total
}

func ScoreWithTierWeightedOverlap(credit float64, load int) float64 {
	if credit <= 0 || math.IsNaN(credit) || math.IsInf(credit, 0) {
		return 0
	}
	if load < 0 {
		load = 0
	}
	return credit / float64(1+load)
}

type BlockTiers []OverlapTier

func MixedTierChainCredit(w TierWeights, chain []BlockTiers) float64 {
	if !w.valid() {
		return 0
	}
	total := 0.0
	for _, tiers := range chain {
		best := 0.0
		held := false
		for _, t := range tiers {
			wt, ok := w.weightFor(t)
			if !ok {
				continue
			}
			if !held || wt > best {
				best, held = wt, true
			}
		}
		if !held {
			break // first break: nothing known holds this block; stop crediting
		}
		total += best
	}
	return total
}
