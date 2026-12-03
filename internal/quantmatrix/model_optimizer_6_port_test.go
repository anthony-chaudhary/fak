package quantmatrix

import (
	"math"
	"testing"
)

func TestModelOptimizer6GPTQBlockwiseUpdate(t *testing.T) {
	// Correlated calibration activations X [4, 4] -> H = 2 * X^T * X.
	acts := []float64{
		1.0, 0.9, 0.2, -0.1,
		-1.2, -1.0, -0.3, 0.2,
		0.8, 0.85, 0.1, 0.0,
		1.5, 1.4, 0.4, -0.2,
	}
	inCh := 4
	outCh := 2
	hessian := make([]float64, inCh*inCh)
	for tok := 0; tok < 4; tok++ {
		for i := 0; i < inCh; i++ {
			for j := 0; j < inCh; j++ {
				hessian[i*inCh+j] += 2.0 * acts[tok*inCh+i] * acts[tok*inCh+j]
			}
		}
	}

	weights := []float64{
		0.73, -0.51, 0.29, -0.14,
		-0.62, 0.84, -0.33, 0.19,
	}

	res, err := GPTQBlockwiseUpdate(weights, hessian, outCh, inCh, 2, 3, 0.01, true)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Compare against RTN (round-to-nearest) Hessian loss.
	var rtnLoss float64
	for r := 0; r < outCh; r++ {
		scale, zero := rowQuantParams(weights[r*inCh:(r+1)*inCh], 3, true)
		errVec := make([]float64, inCh)
		for i := 0; i < inCh; i++ {
			q := quantizeScalar(weights[r*inCh+i], scale, zero, 3, true)
			errVec[i] = weights[r*inCh+i] - q
		}
		for i := 0; i < inCh; i++ {
			for j := 0; j < inCh; j++ {
				rtnLoss += errVec[i] * hessian[i*inCh+j] * errVec[j]
			}
		}
	}

	if res.HessianLoss >= rtnLoss {
		t.Fatalf("expected GPTQ HessianLoss (%v) < RTN loss (%v)", res.HessianLoss, rtnLoss)
	}
	if math.IsNaN(res.HessianLoss) {
		t.Fatal("HessianLoss is NaN")
	}

	// Verify asymmetric mode and blockSize == 1 consistency.
	resAsym, err := GPTQBlockwiseUpdate(weights, hessian, outCh, inCh, 1, 4, 0.01, false)
	if err != nil {
		t.Fatalf("asymmetric error: %v", err)
	}
	if len(resAsym.Dequantized) != len(weights) {
		t.Fatalf("unexpected dequantized length %d", len(resAsym.Dequantized))
	}
}

func TestModelOptimizer6DeadColumnAndValidation(t *testing.T) {
	// Column 1 is dead (zero diagonal in H).
	hessian := []float64{
		2, 0,
		0, 0,
	}
	res, err := GPTQBlockwiseUpdate([]float64{1.0, 5.0}, hessian, 1, 2, 2, 4, 0.01, true)
	if err != nil {
		t.Fatalf("dead column should be handled, got error: %v", err)
	}
	if res.Dequantized[1] != 0 {
		t.Fatalf("expected dead column quantized weight to be 0, got %v", res.Dequantized[1])
	}

	if _, err := GPTQBlockwiseUpdate(nil, hessian, 0, 2, 2, 4, 0.01, true); err == nil {
		t.Fatal("expected error for outCh=0")
	}
	if _, err := GPTQBlockwiseUpdate([]float64{1, 2}, []float64{1}, 1, 2, 2, 4, 0.01, true); err == nil {
		t.Fatal("expected error for bad hessian length")
	}
}
