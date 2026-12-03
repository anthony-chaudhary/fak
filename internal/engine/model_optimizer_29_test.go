package engine

import (
	"math"
	"testing"
)

func TestBatchInvariantMatmul_BitExactAcrossBatchSizes(t *testing.T) {
	const k = 53 // non-multiple of TileK=16 to test partial tail tiles
	const n = 11
	cfg := DefaultReductionOrderConfig()

	aRow := make([]float32, k)
	for i := 0; i < k; i++ {
		// Mix signs and magnitudes to exercise float32 non-associativity.
		aRow[i] = float32(math.Sin(float64(i)*1.37)) * float32(1+i%7)
	}
	b := make([]float32, k*n)
	for i := 0; i < k*n; i++ {
		b[i] = float32(math.Cos(float64(i)*0.73)) * 0.5
	}

	if err := VerifyBatchInvariance(aRow, b, k, n, []int{1, 2, 3, 7, 16, 33}, cfg); err != nil {
		t.Fatalf("VerifyBatchInvariance failed: %v", err)
	}
}

func TestBatchInvariantMatmul_AccuracyVsFloat64(t *testing.T) {
	const m = 4
	const k = 37
	const n = 5
	a := make([]float32, m*k)
	b := make([]float32, k*n)
	for i := range a {
		a[i] = float32(i%9-4) * 0.25
	}
	for i := range b {
		b[i] = float32(i%7-3) * 0.5
	}

	got, err := BatchInvariantMatmul(a, m, k, b, n, ReductionOrderConfig{TileK: 8})
	if err != nil {
		t.Fatalf("BatchInvariantMatmul: %v", err)
	}
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var want float64
			for kk := 0; kk < k; kk++ {
				want += float64(a[i*k+kk]) * float64(b[kk*n+j])
			}
			if math.Abs(float64(got[i*n+j])-want) > 1e-4 {
				t.Fatalf("(%d,%d): got %g, want %g", i, j, got[i*n+j], want)
			}
		}
	}
}

func TestBatchInvariantMatmul_MeanAndLogSoftmaxInvariance(t *testing.T) {
	const d = 41
	cfg := ReductionOrderConfig{TileK: 16}
	row := make([]float32, d)
	for i := 0; i < d; i++ {
		row[i] = float32(math.Sin(float64(i)*0.91)) * 3.0
	}

	refMean, err := BatchInvariantMean(row, 1, d, cfg)
	if err != nil {
		t.Fatalf("BatchInvariantMean(m=1): %v", err)
	}
	refLSM, err := BatchInvariantLogSoftmax(row, 1, d, cfg)
	if err != nil {
		t.Fatalf("BatchInvariantLogSoftmax(m=1): %v", err)
	}

	for _, m := range []int{2, 5, 19} {
		batch := make([]float32, m*d)
		for i := 0; i < m; i++ {
			copy(batch[i*d:(i+1)*d], row)
		}
		gotMean, err := BatchInvariantMean(batch, m, d, cfg)
		if err != nil {
			t.Fatalf("BatchInvariantMean(m=%d): %v", m, err)
		}
		gotLSM, err := BatchInvariantLogSoftmax(batch, m, d, cfg)
		if err != nil {
			t.Fatalf("BatchInvariantLogSoftmax(m=%d): %v", m, err)
		}
		for i := 0; i < m; i++ {
			if math.Float32bits(gotMean[i]) != math.Float32bits(refMean[0]) {
				t.Fatalf("mean mismatch at m=%d row=%d", m, i)
			}
			for j := 0; j < d; j++ {
				if math.Float32bits(gotLSM[i*d+j]) != math.Float32bits(refLSM[j]) {
					t.Fatalf("log_softmax mismatch at m=%d row=%d col=%d", m, i, j)
				}
			}
		}
	}
}

func TestBatchInvariantMatmul_InvalidInputs(t *testing.T) {
	if _, err := BatchInvariantMatmul([]float32{1, 2}, 1, 2, []float32{1, 2}, 1, ReductionOrderConfig{TileK: 0}); err == nil {
		t.Fatal("expected error for TileK=0")
	}
	if _, err := BatchInvariantMatmul([]float32{1}, 1, 2, []float32{1, 2}, 1, DefaultReductionOrderConfig()); err == nil {
		t.Fatal("expected error for mismatched left matrix length")
	}
	if _, err := BatchInvariantMean([]float32{1, 2}, 2, 2, DefaultReductionOrderConfig()); err == nil {
		t.Fatal("expected error for mismatched mean input length")
	}
}
