package gateway

import "math"

type DrainLoad struct {
	InFlight   float64
	Throughput float64
}

func ExpectedDrainTime(in DrainLoad) float64 {
	// Idle: nothing in flight drains in zero time, whatever the rate.
	if in.InFlight <= 0 {
		return 0
	}
	if math.IsNaN(in.InFlight) || math.IsInf(in.InFlight, 0) {
		return math.Inf(1)
	}
	// A dead or unknown rate fails closed to infinitely slow.
	if in.Throughput <= 0 || math.IsNaN(in.Throughput) || math.IsInf(in.Throughput, 0) {
		return math.Inf(1)
	}
	d := in.InFlight / in.Throughput
	if math.IsNaN(d) || math.IsInf(d, 0) {
		return math.Inf(1)
	}
	return d
}

func PreferByExpectedDrain(a, b DrainLoad) bool {
	return ExpectedDrainTime(a) < ExpectedDrainTime(b)
}

func DrainPreferenceScore(in DrainLoad) float64 {
	d := ExpectedDrainTime(in)
	if math.IsInf(d, 1) {
		return 0
	}
	return 1 / (1 + d)
}
