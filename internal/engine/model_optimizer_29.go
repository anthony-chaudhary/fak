package engine

import (
	"errors"
	"fmt"
	"math"
)

// ReductionOrderConfig fixes the K-tile reduction geometry so floating-point
// accumulation order is independent of batch size M.
type ReductionOrderConfig struct {
	TileK int
}

// DefaultReductionOrderConfig returns a deterministic 16-element K-tile config.
func DefaultReductionOrderConfig() ReductionOrderConfig {
	return ReductionOrderConfig{TileK: 16}
}

// Validate checks that TileK is strictly positive.
func (c ReductionOrderConfig) Validate() error {
	if c.TileK <= 0 {
		return fmt.Errorf("tileK must be positive: %d", c.TileK)
	}
	return nil
}

// BatchInvariantMatmul computes C = A * B where A is [m, k] and B is [k, n] in
// row-major layout. Reduction along K is partitioned into fixed TileK chunks and
// accumulated in a deterministic order independent of batch size m, guaranteeing
// bit-identical output rows across arbitrary batch sizes.
func BatchInvariantMatmul(a []float32, m, k int, b []float32, n int, cfg ReductionOrderConfig) ([]float32, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if m <= 0 || k <= 0 || n <= 0 {
		return nil, fmt.Errorf("matrix dimensions must be positive: m=%d k=%d n=%d", m, k, n)
	}
	if len(a) != m*k {
		return nil, fmt.Errorf("left matrix length %d != m*k (%d)", len(a), m*k)
	}
	if len(b) != k*n {
		return nil, fmt.Errorf("right matrix length %d != k*n (%d)", len(b), k*n)
	}

	c := make([]float32, m*n)
	tileK := cfg.TileK

	for i := 0; i < m; i++ {
		aRow := a[i*k : (i+1)*k]
		cRow := c[i*n : (i+1)*n]
		for j := 0; j < n; j++ {
			var total float32
			for t0 := 0; t0 < k; t0 += tileK {
				t1 := t0 + tileK
				if t1 > k {
					t1 = k
				}
				var tileAcc float32
				for kk := t0; kk < t1; kk++ {
					tileAcc += aRow[kk] * b[kk*n+j]
				}
				total += tileAcc
			}
			cRow[j] = total
		}
	}
	return c, nil
}

// BatchInvariantMean computes the per-row arithmetic mean over [m, d] using
// fixed TileK reduction chunks independent of batch size m.
func BatchInvariantMean(x []float32, m, d int, cfg ReductionOrderConfig) ([]float32, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if m <= 0 || d <= 0 {
		return nil, fmt.Errorf("dimensions must be positive: m=%d d=%d", m, d)
	}
	if len(x) != m*d {
		return nil, fmt.Errorf("input length %d != m*d (%d)", len(x), m*d)
	}
	out := make([]float32, m)
	tileK := cfg.TileK
	invD := float32(1.0 / float64(d))
	for i := 0; i < m; i++ {
		row := x[i*d : (i+1)*d]
		var total float32
		for t0 := 0; t0 < d; t0 += tileK {
			t1 := t0 + tileK
			if t1 > d {
				t1 = d
			}
			var tileAcc float32
			for kk := t0; kk < t1; kk++ {
				tileAcc += row[kk]
			}
			total += tileAcc
		}
		out[i] = total * invD
	}
	return out, nil
}

// BatchInvariantLogSoftmax computes per-row log-softmax over [m, d] using
// fixed TileK reduction chunks for both max-finding and exp-sum, independent of m.
func BatchInvariantLogSoftmax(x []float32, m, d int, cfg ReductionOrderConfig) ([]float32, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if m <= 0 || d <= 0 {
		return nil, fmt.Errorf("dimensions must be positive: m=%d d=%d", m, d)
	}
	if len(x) != m*d {
		return nil, fmt.Errorf("input length %d != m*d (%d)", len(x), m*d)
	}
	out := make([]float32, m*d)
	tileK := cfg.TileK
	for i := 0; i < m; i++ {
		row := x[i*d : (i+1)*d]
		outRow := out[i*d : (i+1)*d]

		rowMax := float32(math.Inf(-1))
		for t0 := 0; t0 < d; t0 += tileK {
			t1 := t0 + tileK
			if t1 > d {
				t1 = d
			}
			tileMax := row[t0]
			for kk := t0 + 1; kk < t1; kk++ {
				if row[kk] > tileMax {
					tileMax = row[kk]
				}
			}
			if tileMax > rowMax {
				rowMax = tileMax
			}
		}

		var expSum float32
		for t0 := 0; t0 < d; t0 += tileK {
			t1 := t0 + tileK
			if t1 > d {
				t1 = d
			}
			var tileSum float32
			for kk := t0; kk < t1; kk++ {
				tileSum += float32(math.Exp(float64(row[kk] - rowMax)))
			}
			expSum += tileSum
		}
		logZ := float32(math.Log(float64(expSum)))
		for kk := 0; kk < d; kk++ {
			outRow[kk] = (row[kk] - rowMax) - logZ
		}
	}
	return out, nil
}

// VerifyBatchInvariance checks that every batch size in batchSizes yields
// bit-identical output for aRow compared against M=1.
func VerifyBatchInvariance(aRow, b []float32, k, n int, batchSizes []int, cfg ReductionOrderConfig) error {
	if len(aRow) != k {
		return fmt.Errorf("aRow length %d != k (%d)", len(aRow), k)
	}
	if len(batchSizes) == 0 {
		return errors.New("batchSizes must not be empty")
	}
	ref, err := BatchInvariantMatmul(aRow, 1, k, b, n, cfg)
	if err != nil {
		return err
	}
	for _, m := range batchSizes {
		if m <= 0 {
			return fmt.Errorf("batch size must be positive: %d", m)
		}
		batchA := make([]float32, m*k)
		for i := 0; i < m; i++ {
			copy(batchA[i*k:(i+1)*k], aRow)
		}
		got, err := BatchInvariantMatmul(batchA, m, k, b, n, cfg)
		if err != nil {
			return err
		}
		for i := 0; i < m; i++ {
			for j := 0; j < n; j++ {
				if math.Float32bits(got[i*n+j]) != math.Float32bits(ref[j]) {
					return fmt.Errorf("batch invariance violated at m=%d row=%d col=%d: ref=0x%08x got=0x%08x",
						m, i, j, math.Float32bits(ref[j]), math.Float32bits(got[i*n+j]))
				}
			}
		}
	}
	return nil
}
