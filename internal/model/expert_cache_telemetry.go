package model

import "github.com/anthony-chaudhary/fak/pkg/moecache"

func (rep MoEResidencyReport) Telemetry() moecache.ExpertCacheTelemetry {
	tel := moecache.New()
	tel.Shape = moecache.ModelShape{
		Experts:           rep.Shape.Experts,
		TopK:              rep.Shape.ExpertsPerToken,
		Layers:            rep.Shape.Layers,
		ActivatedFraction: rep.Shape.ActivatedFraction,
	}
	tel.Coverage = moecache.Coverage{
		ActivatedExperts: ringMetric(rep, func(s ExpertRingStats) int { return s.ActivatedExperts }),
		ActivatedCovered: ringMetric(rep, func(s ExpertRingStats) int { return s.ActivatedCovered }),
		Refusals:         ringMetric(rep, func(s ExpertRingStats) int { return s.Refusals }),
		Lookups:          ringMetric(rep, func(s ExpertRingStats) int { return s.Lookups }),
		AsyncOverlap:     ringAsyncOverlap(rep),
	}

	if rep.Ring.Enabled {
		dram := tel.Tier(moecache.TierDRAM)
		*dram = ringTierTelemetry(rep)
	}

	if rep.Checkpoint.Enabled {
		ck := tel.Tier(moecache.TierCheckpoint)
		*ck = checkpointTierTelemetry(rep)
	}

	return tel
}

func ringMetric[T int | int64 | float64](rep MoEResidencyReport, read func(ExpertRingStats) T) moecache.Metric[T] {
	if !rep.Ring.Enabled {
		return moecache.Unknown[T](moecache.ReasonNoRing)
	}
	return moecache.Known(read(rep.Ring))
}

// ringTierTelemetry fills the DRAM tier's #1305 axes from the ring's own ledger.
func ringTierTelemetry(rep MoEResidencyReport) moecache.TierTelemetry {
	ring := rep.Ring
	tt := moecache.TierTelemetry{
		Tier:                moecache.TierDRAM,
		CapacityBytes:       moecache.Known(ring.BudgetBytes),
		ResidentBytes:       moecache.Known(ring.ResidentBytes),
		ResidentCount:       moecache.Known(ring.ResidentCount),
		EvictionCount:       moecache.Known(int64(ring.Evictions)),
		MissBytes:           moecache.Known(ring.PageInBytes),
		NVMeBytes:           moecache.Unknown[int64](moecache.ReasonNotDerivable),
		HitBytes:            moecache.Unknown[int64](moecache.ReasonNotDerivable),
		ByteWeightedHitRate: moecache.Unknown[float64](moecache.ReasonNotDerivable),
		PrefetchPrecision:   moecache.Unknown[float64](moecache.ReasonNotDerivable),
	}

	if served := ring.Hits + ring.PageIns; served > 0 {
		tt.HitRate = moecache.Known(float64(ring.Hits) / float64(served))
	} else {
		tt.HitRate = moecache.Unknown[float64](moecache.ReasonNoMeasuredAccess)
	}

	if rep.Regret != nil {
		tt.BeladyRegret = moecache.Known(1 - rep.Regret.LRUGoodDecisionRatio)
	} else {
		tt.BeladyRegret = moecache.Unknown[float64](moecache.ReasonNoReplayTrace)
	}
	return tt
}

func checkpointTierTelemetry(rep MoEResidencyReport) moecache.TierTelemetry {
	ck := rep.Checkpoint
	tt := moecache.TierTelemetry{
		Tier:          moecache.TierCheckpoint,
		CapacityBytes: moecache.Known(ck.BudgetBytes),
		ResidentBytes: moecache.Known(ck.ResidentBytes),
		ResidentCount: moecache.Known(ck.ResidentCount),
		EvictionCount: moecache.Known(int64(ck.Evictions)),
		MissBytes:     moecache.Known(ck.BytesRead),
		NVMeBytes:     moecache.Known(ck.BytesRead),
		// HitBytes and the byte-weighted rate are not derivable from the host-cache counters.
		HitBytes:            moecache.Unknown[int64](moecache.ReasonNotDerivable),
		ByteWeightedHitRate: moecache.Unknown[float64](moecache.ReasonNotDerivable),
		PrefetchPrecision:   moecache.Unknown[float64](moecache.ReasonNotDerivable),
		// Eviction regret is a ring-policy gauge; the checkpoint tier has no replay.
		BeladyRegret: moecache.Unknown[float64](moecache.ReasonNotDerivable),
	}
	if ck.Reads > 0 {
		tt.HitRate = moecache.Known(float64(ck.Hits) / float64(ck.Reads))
	} else {
		tt.HitRate = moecache.Unknown[float64](moecache.ReasonNoMeasuredAccess)
	}
	return tt
}

func ringAsyncOverlap(rep MoEResidencyReport) moecache.Metric[float64] {
	if !rep.Ring.Enabled {
		return moecache.Unknown[float64](moecache.ReasonNoRing)
	}
	if rep.Ring.AsyncOverlapped+rep.Ring.AsyncWaited <= 0 {
		return moecache.Unknown[float64](moecache.ReasonBackendNotAsync)
	}
	return moecache.Known(rep.Ring.AsyncOverlapFraction())
}
