package harnessbench

import (
	"testing"
	"time"
)

// spawningRegressionCycles is the minimum cycle count that still covers the
// warmup, early epoch, and late epoch windows.
const spawningRegressionCycles = 2000

func TestSpawningInvariantIDsAreFixedWidthAndUnique(t *testing.T) {
	var ids []string
	seams := spawningWitnessSeams{observeID: func(_ int, id string) {
		ids = append(ids, id)
	}}
	if _, err := runSpawningInvariantWitness(spawningRegressionCycles, t.TempDir(), seams); err != nil {
		t.Fatalf("runSpawningInvariantWitness: %v", err)
	}
	if len(ids) != spawningRegressionCycles {
		t.Fatalf("observed %d IDs, want %d", len(ids), spawningRegressionCycles)
	}
	width := len(ids[0])
	seen := make(map[string]bool, len(ids))
	for i, id := range ids {
		if len(id) != width {
			t.Fatalf("cycle %d ID %q has width %d, want %d", i, id, len(id), width)
		}
		if seen[id] {
			t.Fatalf("cycle %d ID %q duplicates an earlier cycle", i, id)
		}
		seen[id] = true
	}
}

func TestSpawningInvariantRejectsInjectedLateAcquireWork(t *testing.T) {
	seams := spawningWitnessSeams{beforeAcquire: func(cycle int) {
		if cycle >= spawningRegressionCycles-100 {
			spinUntilElapsed(200 * time.Microsecond)
		}
	}}
	receipt, err := runSpawningInvariantWitness(spawningRegressionCycles, t.TempDir(), seams)
	if err != nil {
		t.Fatalf("runSpawningInvariantWitness: %v", err)
	}
	if receipt.LatencyRatio <= 1.05 {
		t.Fatalf("injected late work not visible: ratio %.3f", receipt.LatencyRatio)
	}
	if receipt.Pass {
		t.Fatalf("injected late Acquire work passed the witness: %+v", receipt)
	}
}

func TestSpawningInvariantRetainsEveryRawSample(t *testing.T) {
	receipt, err := RunSpawningInvariantWitness(spawningRegressionCycles, t.TempDir())
	if err != nil {
		t.Fatalf("RunSpawningInvariantWitness: %v", err)
	}
	if receipt.Schema != SpawningInvariantSchema {
		t.Fatalf("schema %q, want %q", receipt.Schema, SpawningInvariantSchema)
	}
	if receipt.MeasuredOperation != SpawningMeasuredOperation {
		t.Fatalf("measured operation %q, want %q", receipt.MeasuredOperation, SpawningMeasuredOperation)
	}
	if len(receipt.EarlySamplesNS) != 100 || len(receipt.LateSamplesNS) != 100 {
		t.Fatalf("raw samples early=%d late=%d, want 100 each", len(receipt.EarlySamplesNS), len(receipt.LateSamplesNS))
	}
	var earlyTotal, lateTotal int64
	for _, ns := range receipt.EarlySamplesNS {
		earlyTotal += ns
	}
	for _, ns := range receipt.LateSamplesNS {
		lateTotal += ns
	}
	if earlyTotal/100 != receipt.Epoch1LatencyNS || lateTotal/100 != receipt.EpochNLatencyNS {
		t.Fatalf("raw sample means disagree with receipt means")
	}
}

// TestSpawningInvariantArithmeticMeanKeepsSingleTailSpike guards against median
// substitution: one late 5ms Acquire spike must move the arithmetic late mean
// past the 1.05 ratio and fail the witness, while remaining visible in the raw
// late samples. A median gate would hide this single outlier. The spike is large
// enough to dominate scheduler noise in the early epoch on a loaded host.
func TestSpawningInvariantArithmeticMeanKeepsSingleTailSpike(t *testing.T) {
	const spikeCycle = spawningRegressionCycles - 50
	seams := spawningWitnessSeams{beforeAcquire: func(cycle int) {
		if cycle == spikeCycle {
			spinUntilElapsed(5 * time.Millisecond)
		}
	}}
	receipt, err := runSpawningInvariantWitness(spawningRegressionCycles, t.TempDir(), seams)
	if err != nil {
		t.Fatalf("runSpawningInvariantWitness: %v", err)
	}
	var maxLate int64
	for _, ns := range receipt.LateSamplesNS {
		if ns > maxLate {
			maxLate = ns
		}
	}
	if maxLate < 100_000 {
		t.Fatalf("single late spike not retained in raw samples: max late %d ns", maxLate)
	}
	if receipt.LatencyRatio <= 1.05 {
		t.Fatalf("arithmetic mean hid single tail spike: ratio %.3f", receipt.LatencyRatio)
	}
	if receipt.Pass {
		t.Fatalf("single tail spike passed the arithmetic-mean witness: %+v", receipt)
	}
}

func spinUntilElapsed(d time.Duration) {
	start := time.Now()
	for time.Since(start) < d {
	}
}
