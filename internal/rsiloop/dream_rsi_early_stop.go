package rsiloop

// ConfigLatencySample is one recorded (config -> measured latency) sweep point.
type ConfigLatencySample struct {
	ConfigID  string
	LatencyMS float64
}

// EarlyStopValidation reports whether an early-stop budget preserves the true winner.
type EarlyStopValidation struct {
	TotalShapes  int
	WinnerLosses int
	Safe         bool
}

// ValidateEarlyStopOnSweeps replays recorded context-independent sweeps with a
// stopAfter cap and checks that the true minimum-latency winner is never lost.
func ValidateEarlyStopOnSweeps(sweeps [][]ConfigLatencySample, stopAfter int) EarlyStopValidation {
	res := EarlyStopValidation{TotalShapes: len(sweeps)}
	if len(sweeps) == 0 || stopAfter <= 0 {
		return res
	}
	for _, sweep := range sweeps {
		if len(sweep) == 0 {
			continue
		}
		trueBest := sweep[0]
		for _, s := range sweep[1:] {
			if s.LatencyMS < trueBest.LatencyMS {
				trueBest = s
			}
		}
		limit := stopAfter
		if limit > len(sweep) {
			limit = len(sweep)
		}
		earlyBest := sweep[0]
		for _, s := range sweep[1:limit] {
			if s.LatencyMS < earlyBest.LatencyMS {
				earlyBest = s
			}
		}
		if earlyBest.ConfigID != trueBest.ConfigID && earlyBest.LatencyMS > trueBest.LatencyMS {
			res.WinnerLosses++
		}
	}
	res.Safe = res.WinnerLosses == 0
	return res
}
