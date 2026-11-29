package rsiloop

import "testing"

func TestDreamRSIEarlyStopSweeps(t *testing.T) {
	sweeps := [][]ConfigLatencySample{
		{{ConfigID: "c1", LatencyMS: 12}, {ConfigID: "c2", LatencyMS: 9}, {ConfigID: "c3", LatencyMS: 5}},
	}
	unsafe := ValidateEarlyStopOnSweeps(sweeps, 2)
	if unsafe.Safe || unsafe.WinnerLosses != 1 {
		t.Fatalf("expected unsafe early stop with 1 winner loss, got %+v", unsafe)
	}
	safe := ValidateEarlyStopOnSweeps(sweeps, 3)
	if !safe.Safe || safe.WinnerLosses != 0 {
		t.Fatalf("expected safe full sweep, got %+v", safe)
	}
}
