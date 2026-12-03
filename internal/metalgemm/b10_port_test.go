package metalgemm

import (
	"math"
	"testing"
)

func TestB10FusedBoundary5x1024Parity(t *testing.T) {
	const (
		rows      = 2
		blockSize = 1024
		numBlocks = 5
		width     = numBlocks * blockSize // 5x1024 = 5120
		eps       = float32(1e-6)
	)

	total := rows * width
	x := make([]float32, total)
	resIn := make([]float32, total)
	weight := make([]float32, width)
	signs := make([]float32, width)

	for i := range x {
		x[i] = float32((i%17)-8) * 0.05
		resIn[i] = float32((i%13)-6) * 0.03
	}
	for i := range weight {
		weight[i] = 0.8 + float32(i%5)*0.1
		if i%3 == 0 {
			signs[i] = -1
		} else {
			signs[i] = 1
		}
	}

	// Unfused reference pipeline.
	refRes := make([]float32, total)
	refOut := make([]float32, total)
	for r := 0; r < rows; r++ {
		base := r * width
		var sumSq float64
		for i := 0; i < width; i++ {
			v := x[base+i] + resIn[base+i]
			refRes[base+i] = v
			sumSq += float64(v) * float64(v)
		}
		inv := float32(1.0 / math.Sqrt(sumSq/float64(width)+float64(eps)))
		for i := 0; i < width; i++ {
			refOut[base+i] = refRes[base+i] * inv * weight[i] * signs[i]
		}
		scale := float32(1.0 / math.Sqrt(float64(blockSize)))
		for b := 0; b < numBlocks; b++ {
			chunk := refOut[base+b*blockSize : base+(b+1)*blockSize]
			for span := 1; span < blockSize; span *= 2 {
				for pos := 0; pos < blockSize; pos += span * 2 {
					for j := pos; j < pos+span; j++ {
						u, v := chunk[j], chunk[j+span]
						chunk[j] = u + v
						chunk[j+span] = u - v
					}
				}
			}
			for j := range chunk {
				chunk[j] *= scale
			}
		}
	}

	// Test F32 store parity.
	resOut := make([]float32, total)
	cfgF32 := FusedBoundaryConfig{
		Rows:       rows,
		Width:      width,
		BlockSize:  blockSize,
		Eps:        eps,
		StoreDtype: BoundaryStoreF32,
	}
	outF32, receipt, err := FusedBoundaryRMSNormFWHT(cfgF32, x, resIn, weight, signs, resOut)
	if err != nil {
		t.Fatalf("FusedBoundaryRMSNormFWHT F32 failed: %v", err)
	}
	if receipt.NumBlocks != numBlocks || receipt.SavedLaunches != 3 {
		t.Fatalf("unexpected receipt: %+v", receipt)
	}
	for i := range refOut {
		if diff := math.Abs(float64(outF32.F32[i] - refOut[i])); diff > 1e-6 {
			t.Fatalf("F32 mismatch at %d: got=%v want=%v", i, outF32.F32[i], refOut[i])
		}
		if diff := math.Abs(float64(resOut[i] - refRes[i])); diff > 1e-6 {
			t.Fatalf("residualOut mismatch at %d: got=%v want=%v", i, resOut[i], refRes[i])
		}
	}

	// Test F16 and BF16 store parity.
	cfgF16 := cfgF32
	cfgF16.StoreDtype = BoundaryStoreF16
	outF16, _, err := FusedBoundaryRMSNormFWHT(cfgF16, x, resIn, weight, signs, nil)
	if err != nil {
		t.Fatalf("FusedBoundaryRMSNormFWHT F16 failed: %v", err)
	}
	for i := range refOut {
		got := f16BitsToFloat32(outF16.F16[i])
		if diff := math.Abs(float64(got - refOut[i])); diff > 2e-3 {
			t.Fatalf("F16 mismatch at %d: got=%v want=%v", i, got, refOut[i])
		}
	}

	cfgBF16 := cfgF32
	cfgBF16.StoreDtype = BoundaryStoreBF16
	outBF16, _, err := FusedBoundaryRMSNormFWHT(cfgBF16, x, resIn, weight, signs, nil)
	if err != nil {
		t.Fatalf("FusedBoundaryRMSNormFWHT BF16 failed: %v", err)
	}
	for i := range refOut {
		got := bf16BitsToFloat32(outBF16.BF16[i])
		if diff := math.Abs(float64(got - refOut[i])); diff > 2e-2 {
			t.Fatalf("BF16 mismatch at %d: got=%v want=%v", i, got, refOut[i])
		}
	}
}
