package quantmatrix

import (
	"math"
	"testing"
)

func TestModelOptimizer3SecondMomentEncode(t *testing.T) {
	enc, err := NewSecondMomentEncoder(4)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	// Column 0 has huge activation variance, columns 1..3 are small.
	if err := enc.AccumulateBatch([]float64{
		10, 0.1, 0.1, 0.1,
		-10, 0.1, -0.1, 0.1,
	}); err != nil {
		t.Fatalf("accumulate error: %v", err)
	}
	imp := enc.Importance()
	if math.Abs(imp[0]-100.0) > 1e-9 {
		t.Fatalf("expected imp[0]=100, got %v", imp[0])
	}

	// Weight block has an outlier in column 3 (low importance) while col 0 is 0.42.
	weights := []float64{
		0.42, 0.1, -0.1, 4.0,
		-0.42, 0.2, 0.1, -4.0,
	}
	resSym, err := enc.EncodeMatrix(weights, 2, 4, 4, 2, true)
	if err != nil {
		t.Fatalf("encode symmetric error: %v", err)
	}
	resAsym, err := enc.EncodeMatrix(weights, 2, 4, 4, 2, false)
	if err != nil {
		t.Fatalf("encode asymmetric error: %v", err)
	}

	// Compare against unweighted uniform max-abs quantization error on col 0.
	naiveScale := 4.0 / 1.0 // 2-bit signed qmax=1
	naiveErr0 := math.Abs(weights[0] - math.Round(weights[0]/naiveScale)*naiveScale)
	imErr0 := math.Abs(weights[0] - resSym.Dequantized[0])
	if imErr0 >= naiveErr0 {
		t.Fatalf("expected imatrix encode to reduce error on high-importance col 0: im=%v naive=%v", imErr0, naiveErr0)
	}
	if len(resAsym.Scales) != 2 || len(resAsym.Zeros) != 2 {
		t.Fatalf("expected 2 block scales/zeros, got %d/%d", len(resAsym.Scales), len(resAsym.Zeros))
	}
}

func TestModelOptimizer3Validation(t *testing.T) {
	if _, err := NewSecondMomentEncoder(0); err == nil {
		t.Fatal("expected error for numCols=0")
	}
	enc, _ := NewSecondMomentEncoder(4)
	if err := enc.AccumulateBatch([]float64{1, 2, 3}); err == nil {
		t.Fatal("expected error for misaligned batch")
	}
	if _, err := enc.EncodeMatrix([]float64{1, 2, 3, 4}, 1, 4, 3, 4, true); err == nil {
		t.Fatal("expected error for non-divisible blockSize")
	}
}
