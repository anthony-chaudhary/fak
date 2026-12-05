package perfledger

// PhaseSignalCoverage summarizes how far a latency signal's timestamps extend
// into a benchmark profile phase.
type PhaseSignalCoverage struct {
	SignalName            string  `json:"signal_name"`
	PhaseStartNS          int64   `json:"phase_start_ns"`
	PhaseEndNS            int64   `json:"phase_end_ns"`
	FirstSignalNS         int64   `json:"first_signal_ns"`
	LastSignalNS          int64   `json:"last_signal_ns"`
	SampleCount           int     `json:"sample_count"`
	DurationCoverageRatio float64 `json:"duration_coverage_ratio"`
	SpanCoverageRatio     float64 `json:"span_coverage_ratio"`
}

// TTFTITLPhaseCoverage pairs TTFT and ITL phase-duration coverage metrics.
type TTFTITLPhaseCoverage struct {
	TTFT PhaseSignalCoverage `json:"ttft"`
	ITL  PhaseSignalCoverage `json:"itl"`
}

func clampCoverageRatio(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

// ComputePhaseSignalCoverage computes how far signalTimestampsNS extend into
// [phaseStartNS, phaseEndNS]. Signals outside the phase window are ignored.
func ComputePhaseSignalCoverage(signalName string, phaseStartNS, phaseEndNS int64, signalTimestampsNS []int64) PhaseSignalCoverage {
	out := PhaseSignalCoverage{
		SignalName:   signalName,
		PhaseStartNS: phaseStartNS,
		PhaseEndNS:   phaseEndNS,
	}
	phaseDur := phaseEndNS - phaseStartNS
	if phaseDur <= 0 || len(signalTimestampsNS) == 0 {
		return out
	}

	var first, last int64
	count := 0
	for _, ts := range signalTimestampsNS {
		if ts < phaseStartNS || ts > phaseEndNS {
			continue
		}
		if count == 0 {
			first = ts
			last = ts
		} else {
			if ts < first {
				first = ts
			}
			if ts > last {
				last = ts
			}
		}
		count++
	}
	if count == 0 {
		return out
	}

	out.FirstSignalNS = first
	out.LastSignalNS = last
	out.SampleCount = count
	out.DurationCoverageRatio = clampCoverageRatio(float64(last-phaseStartNS) / float64(phaseDur))
	out.SpanCoverageRatio = clampCoverageRatio(float64(last-first) / float64(phaseDur))
	return out
}

// ComputeTTFTITLPhaseCoverage computes phase-duration coverage ratios for both
// TTFT and ITL signal streams within [phaseStartNS, phaseEndNS].
func ComputeTTFTITLPhaseCoverage(phaseStartNS, phaseEndNS int64, ttftTimestampsNS, itlTimestampsNS []int64) TTFTITLPhaseCoverage {
	return TTFTITLPhaseCoverage{
		TTFT: ComputePhaseSignalCoverage("ttft", phaseStartNS, phaseEndNS, ttftTimestampsNS),
		ITL:  ComputePhaseSignalCoverage("itl", phaseStartNS, phaseEndNS, itlTimestampsNS),
	}
}
