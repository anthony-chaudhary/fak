package quantmatrix

import (
	"math"
	"testing"
)

func TestModelOptimizer4AWQClipBlockSearch(t *testing.T) {
	// 2 rows, 4 cols, groupSize 4. Column 3 has an outlier weight (8.0) with tiny activation.
	weights := []float64{
		0.8, -0.7, 0.5, 8.0,
		-0.6, 0.9, -0.4, -7.5,
	}
	acts := []float64{
		2.0, -1.5, 1.0, 0.01,
		-1.8, 2.2, -0.8, -0.01,
		1.2, 0.9, -1.4, 0.02,
	}

	res, err := AWQClipBlockSearch(weights, acts, 2, 4, 4, 3, true)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(res.ClipRatios) != 2 {
		t.Fatalf("expected 2 block ratios, got %d", len(res.ClipRatios))
	}
	for i, ratio := range res.ClipRatios {
		if ratio >= 1.0 {
			t.Fatalf("expected clipped ratio < 1.0 for row %d with outlier, got %v", i, ratio)
		}
		if ratio < 0.5-1e-9 || ratio > 1.0+1e-9 {
			t.Fatalf("ratio %v out of [0.5, 1.0]", ratio)
		}
	}

	// Compute unclipped (ratio=1.0) output loss for comparison.
	var unclippedLoss float64
	qmax := float64((1 << 2) - 1) // 3-bit signed -> 3
	for r := 0; r < 2; r++ {
		wRow := weights[r*4 : (r+1)*4]
		maxAbs := 0.0
		for _, w := range wRow {
			if a := math.Abs(w); a > maxAbs {
				maxAbs = a
			}
		}
		scale := maxAbs / qmax
		for tok := 0; tok < 3; tok++ {
			xRow := acts[tok*4 : (tok+1)*4]
			var ref, qOut float64
			for c := 0; c < 4; c++ {
				ref += wRow[c] * xRow[c]
				q := math.Round(wRow[c] / scale)
				qOut += q * scale * xRow[c]
			}
			d := ref - qOut
			unclippedLoss += d * d
		}
	}
	if res.OutputLoss >= unclippedLoss {
		t.Fatalf("expected clipped output loss (%v) < unclipped loss (%v)", res.OutputLoss, unclippedLoss)
	}

	// Asymmetric multi-block smoke test.
	resAsym, err := AWQClipBlockSearch(weights, acts, 2, 4, 2, 4, false)
	if err != nil {
		t.Fatalf("asymmetric error: %v", err)
	}
	if len(resAsym.ClipRatios) != 4 {
		t.Fatalf("expected 4 block ratios, got %d", len(resAsym.ClipRatios))
	}
}

func TestModelOptimizer4Validation(t *testing.T) {
	if _, err := AWQClipBlockSearch([]float64{1, 2}, []float64{1, 2}, 0, 2, 2, 4, true); err == nil {
		t.Fatal("expected error for rows=0")
	}
	if _, err := AWQClipBlockSearch([]float64{1, 2, 3, 4}, []float64{1, 2, 3}, 1, 4, 2, 4, true); err == nil {
		t.Fatal("expected error for misaligned acts")
	}
	if _, err := AWQClipBlockSearch([]float64{1, 2, 3, 4}, []float64{1, 2, 3, 4}, 1, 4, 3, 4, true); err == nil {
		t.Fatal("expected error for non-divisible groupSize")
	}
}
