package quantmatrix

import (
	"fmt"
	"math"
)

// GPTQResult holds the quantized/dequantized weights and diagnostics from GPTQ blockwise update.
type GPTQResult struct {
	OutChannels int
	InChannels  int
	BlockSize   int
	Dequantized []float64
	Scales      []float64
	Zeros       []float64
	HessianLoss float64
}

// GPTQBlockwiseUpdate quantizes a row-major [outCh, inCh] weight matrix using GPTQ:
// computes damped H^-1 via Cholesky, quantizes columns in blocks of blockSize,
// and folds quantization error into remaining columns via Hinv.
//
// hessian is a symmetric positive semi-definite [inCh, inCh] matrix (e.g. 2*X^T*X).
func GPTQBlockwiseUpdate(
	weights []float64,
	hessian []float64,
	outCh, inCh, blockSize, numBits int,
	dampPercent float64,
	symmetric bool,
) (*GPTQResult, error) {
	if outCh < 1 || inCh < 1 || len(weights) != outCh*inCh {
		return nil, fmt.Errorf("quantmatrix: invalid weights shape outCh=%d inCh=%d len=%d", outCh, inCh, len(weights))
	}
	if len(hessian) != inCh*inCh {
		return nil, fmt.Errorf("quantmatrix: hessian length %d != %d*%d", len(hessian), inCh, inCh)
	}
	if blockSize < 1 {
		blockSize = inCh
	}
	if blockSize > inCh {
		blockSize = inCh
	}
	if numBits < 2 || numBits > 8 {
		return nil, fmt.Errorf("quantmatrix: numBits must be in [2,8], got %d", numBits)
	}
	if dampPercent < 0 {
		dampPercent = 0.01
	}

	// Copy W and H so inputs are never mutated.
	wWork := make([]float64, len(weights))
	copy(wWork, weights)

	hWork := make([]float64, len(hessian))
	copy(hWork, hessian)

	// Zero dead columns where H[j, j] == 0 and set diagonal to 1.
	for j := 0; j < inCh; j++ {
		if hWork[j*inCh+j] <= 0 {
			hWork[j*inCh+j] = 1.0
			for r := 0; r < outCh; r++ {
				wWork[r*inCh+j] = 0
			}
		}
	}

	// Compute upper-triangular Cholesky factor U of damped H^-1 (U^T * U = H^-1).
	hInvU, err := dampedCholeskyInvUpper(hWork, inCh, dampPercent)
	if err != nil {
		return nil, err
	}

	// Precompute per-row quantization parameters from initial wWork.
	scales := make([]float64, outCh)
	zeros := make([]float64, outCh)
	for r := 0; r < outCh; r++ {
		scales[r], zeros[r] = rowQuantParams(wWork[r*inCh:(r+1)*inCh], numBits, symmetric)
	}

	qOut := make([]float64, len(weights))
	losses := make([]float64, len(weights))

	for b1 := 0; b1 < inCh; b1 += blockSize {
		b2 := b1 + blockSize
		if b2 > inCh {
			b2 = inCh
		}
		bLen := b2 - b1
		errBlock := make([]float64, outCh*bLen)

		for j := b1; j < b2; j++ {
			diag := hInvU[j*inCh+j]
			for r := 0; r < outCh; r++ {
				wVal := wWork[r*inCh+j]
				qVal := quantizeScalar(wVal, scales[r], zeros[r], numBits, symmetric)
				qOut[r*inCh+j] = qVal

				diff := wVal - qVal
				losses[r*inCh+j] = (diff * diff) / (diag * diag)
				errCol := diff / diag
				errBlock[r*bLen+(j-b1)] = errCol

				// Update remaining columns inside this block.
				for k := j + 1; k < b2; k++ {
					wWork[r*inCh+k] -= errCol * hInvU[j*inCh+k]
				}
			}
		}

		// Fold block error into all columns after b2.
		if b2 < inCh {
			for r := 0; r < outCh; r++ {
				for k := b2; k < inCh; k++ {
					var delta float64
					for jj := 0; jj < bLen; jj++ {
						delta += errBlock[r*bLen+jj] * hInvU[(b1+jj)*inCh+k]
					}
					wWork[r*inCh+k] -= delta
				}
			}
		}
	}

	// Compute exact Hessian reconstruction loss trace((W_orig - Q) H (W_orig - Q)^T).
	var hLoss float64
	for r := 0; r < outCh; r++ {
		for i := 0; i < inCh; i++ {
			ei := weights[r*inCh+i] - qOut[r*inCh+i]
			var rowDot float64
			for j := 0; j < inCh; j++ {
				ej := weights[r*inCh+j] - qOut[r*inCh+j]
				rowDot += hessian[i*inCh+j] * ej
			}
			hLoss += ei * rowDot
		}
	}

	return &GPTQResult{
		OutChannels: outCh,
		InChannels:  inCh,
		BlockSize:   blockSize,
		Dequantized: qOut,
		Scales:      scales,
		Zeros:       zeros,
		HessianLoss: hLoss,
	}, nil
}

func dampedCholeskyInvUpper(hBase []float64, n int, dampPercent float64) ([]float64, error) {
	var diagSum float64
	for i := 0; i < n; i++ {
		diagSum += hBase[i*n+i]
	}
	meanDiag := diagSum / float64(n)
	if meanDiag <= 0 {
		meanDiag = 1.0
	}

	damp := dampPercent * meanDiag
	if damp == 0 {
		damp = 1e-6 * meanDiag
	}

	hDamped := make([]float64, n*n)
	for attempt := 0; attempt < 10; attempt++ {
		copy(hDamped, hBase)
		for i := 0; i < n; i++ {
			hDamped[i*n+i] += damp
		}
		lMat, ok := choleskyLower(hDamped, n)
		if ok {
			lInv := invertLowerTriangular(lMat, n)
			// H^-1 = L^-T * L^-1
			hInv := make([]float64, n*n)
			for i := 0; i < n; i++ {
				for j := i; j < n; j++ {
					var sum float64
					for k := j; k < n; k++ {
						sum += lInv[k*n+i] * lInv[k*n+j]
					}
					hInv[i*n+j] = sum
					hInv[j*n+i] = sum
				}
			}
			uMat, okU := choleskyUpper(hInv, n)
			if okU {
				return uMat, nil
			}
		}
		damp *= 2.0
	}
	return nil, fmt.Errorf("quantmatrix: Cholesky factorization failed after damping retries")
}

func choleskyLower(a []float64, n int) ([]float64, bool) {
	l := make([]float64, n*n)
	for i := 0; i < n; i++ {
		for j := 0; j <= i; j++ {
			sum := a[i*n+j]
			for k := 0; k < j; k++ {
				sum -= l[i*n+k] * l[j*n+k]
			}
			if i == j {
				if sum <= 1e-14 {
					return nil, false
				}
				l[i*n+j] = math.Sqrt(sum)
			} else {
				l[i*n+j] = sum / l[j*n+j]
			}
		}
	}
	return l, true
}

func choleskyUpper(a []float64, n int) ([]float64, bool) {
	u := make([]float64, n*n)
	for i := 0; i < n; i++ {
		for j := i; j < n; j++ {
			sum := a[i*n+j]
			for k := 0; k < i; k++ {
				sum -= u[k*n+i] * u[k*n+j]
			}
			if i == j {
				if sum <= 1e-14 {
					return nil, false
				}
				u[i*n+i] = math.Sqrt(sum)
			} else {
				u[i*n+j] = sum / u[i*n+i]
			}
		}
	}
	return u, true
}

func invertLowerTriangular(l []float64, n int) []float64 {
	inv := make([]float64, n*n)
	for i := 0; i < n; i++ {
		inv[i*n+i] = 1.0 / l[i*n+i]
		for j := i + 1; j < n; j++ {
			var sum float64
			for k := i; k < j; k++ {
				sum -= l[j*n+k] * inv[k*n+i]
			}
			inv[j*n+i] = sum / l[j*n+j]
		}
	}
	return inv
}

func rowQuantParams(row []float64, numBits int, symmetric bool) (scale, zero float64) {
	if symmetric {
		maxAbs := 0.0
		for _, v := range row {
			if a := math.Abs(v); a > maxAbs {
				maxAbs = a
			}
		}
		if maxAbs == 0 {
			return 0, 0
		}
		qmax := float64((int(1) << (numBits - 1)) - 1)
		return maxAbs / qmax, 0
	}
	minV, maxV := row[0], row[0]
	for _, v := range row[1:] {
		if v < minV {
			minV = v
		}
		if v > maxV {
			maxV = v
		}
	}
	if maxV == minV {
		return 0, minV
	}
	qmax := float64((int(1) << numBits) - 1)
	return (maxV - minV) / qmax, minV
}

func quantizeScalar(v, scale, zero float64, numBits int, symmetric bool) float64 {
	if scale == 0 {
		return zero
	}
	if symmetric {
		qmax := float64((int(1) << (numBits - 1)) - 1)
		q := math.Max(-qmax, math.Min(qmax, math.Round(v/scale)))
		return q * scale
	}
	qmax := float64((int(1) << numBits) - 1)
	q := math.Max(0, math.Min(qmax, math.Round((v-zero)/scale)))
	return zero + q*scale
}
