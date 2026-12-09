package computetune

import (
	"math"
	"time"
)

// Refusal reasons returned by Verdict. A non-empty Reason means the candidate
// must not be promoted.
const (
	RefusalWithinNoise   = "within_noise"
	RefusalBelowMinGain  = "below_min_gain"
	RefusalImplausible   = "implausible"
	RefusalABBARoundLost = "abba_round_lost"
)

// Schedules select how a challenger is timed against the fallback.
const (
	ScheduleSequential = "sequential"
	ScheduleABBA       = "abba"
)

// VerdictResult is the acceptance receipt for one challenger against the fallback.
type VerdictResult struct {
	Accepted bool   `json:"accepted"`
	Reason   string `json:"reason,omitempty"`
}

// Verdict is the pure acceptance gate for a challenger. baseMed and candMed are
// the median durations of the fallback and the candidate; noisePct is the pooled
// spread of both sample sets in percent; minGain is the minimum relative gain
// (fraction) required; rounds and wins are the ABBA rounds and the rounds the
// candidate beat the fallback; gamma is the ABBA geomean reduction (fraction);
// observedRate and peakRate are FLOPs/sec; maxRatio is the largest plausible
// observed/peak ratio.
func Verdict(baseMed, candMed, noisePct, minGain float64, rounds, wins int, gamma, observedRate, peakRate, maxRatio float64) VerdictResult {
	if baseMed <= 0 || candMed <= 0 {
		return VerdictResult{Accepted: false, Reason: RefusalImplausible}
	}
	if peakRate > 0 && maxRatio > 0 && observedRate > peakRate*maxRatio {
		return VerdictResult{Accepted: false, Reason: RefusalImplausible}
	}
	improvement := (baseMed - candMed) / baseMed
	if improvement <= noisePct/100 {
		return VerdictResult{Accepted: false, Reason: RefusalWithinNoise}
	}
	if improvement < minGain {
		return VerdictResult{Accepted: false, Reason: RefusalBelowMinGain}
	}
	if gamma > 0 && gamma <= minGain {
		return VerdictResult{Accepted: false, Reason: RefusalBelowMinGain}
	}
	if rounds > 0 && wins < rounds {
		return VerdictResult{Accepted: false, Reason: RefusalABBARoundLost}
	}
	return VerdictResult{Accepted: true}
}

// PooledNoisePct returns the larger of the two sample sets' spread, as a
// percentage of the set's median: (max-min)/median*100. Sets with fewer than
// two samples or a non-positive median contribute zero.
func PooledNoisePct(baseSamples, candSamples []time.Duration) float64 {
	return math.Max(spreadPct(baseSamples), spreadPct(candSamples))
}

func spreadPct(samples []time.Duration) float64 {
	if len(samples) < 2 {
		return 0
	}
	lo, hi := samples[0], samples[0]
	for _, s := range samples[1:] {
		if s < lo {
			lo = s
		}
		if s > hi {
			hi = s
		}
	}
	med := median(samples)
	if med <= 0 {
		return 0
	}
	return float64(hi-lo) / float64(med) * 100
}

// ObservedFLOPsPerSec returns 2*M*N*K/seconds for one profile run.
func ObservedFLOPsPerSec(p Profile, d time.Duration) float64 {
	if d <= 0 {
		return 0
	}
	return 2 * float64(p.M) * float64(p.N) * float64(p.K) / d.Seconds()
}
