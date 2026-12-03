package agent

import "fmt"

// A6ExecMode identifies the decode matmul/GEMV specialization selected for a shape.
type A6ExecMode string

const (
	// A6ModeGEMV1D is the M=1 register-accumulated 1D GEMV path with no shared-memory staging.
	A6ModeGEMV1D A6ExecMode = "gemv_1d_register"
	// A6ModeTiledGEMM is the M>1 tiled GEMM path using shared-memory staging.
	A6ModeTiledGEMM A6ExecMode = "tiled_gemm_smem"
)

// A6ShapeDispatch captures the kernel specialization decision for an (M, N, K) decode shape.
type A6ShapeDispatch struct {
	Mode                 A6ExecMode
	UseSharedMemory      bool
	M                    int
	N                    int
	K                    int
	RegisterAccumulators int
}

// SelectA6DecodeKernel specializes M=1 decode as register-accumulated 1D GEMV
// without shared-memory staging, and routes M>1 to tiled GEMM.
func SelectA6DecodeKernel(m, n, k int) (A6ShapeDispatch, error) {
	if m <= 0 || n <= 0 || k <= 0 {
		return A6ShapeDispatch{}, fmt.Errorf("a6 decode: dims (m=%d, n=%d, k=%d) must be > 0", m, n, k)
	}
	if m == 1 {
		return A6ShapeDispatch{
			Mode:                 A6ModeGEMV1D,
			UseSharedMemory:      false,
			M:                    m,
			N:                    n,
			K:                    k,
			RegisterAccumulators: n,
		}, nil
	}
	return A6ShapeDispatch{
		Mode:            A6ModeTiledGEMM,
		UseSharedMemory: true,
		M:               m,
		N:               n,
		K:               k,
	}, nil
}

// RunA6DecodeGEMV1D computes dst[r] = dot(weight[r*k:(r+1)*k], x) using
// scalar register accumulation without shared-memory staging.
func RunA6DecodeGEMV1D(dst, x, weight []float32, n, k int) error {
	if n < 0 || k < 0 {
		return fmt.Errorf("a6 gemv1d: negative dims (n=%d, k=%d)", n, k)
	}
	if len(dst) != n {
		return fmt.Errorf("a6 gemv1d: dst len %d != n %d", len(dst), n)
	}
	if len(x) != k {
		return fmt.Errorf("a6 gemv1d: x len %d != k %d", len(x), k)
	}
	if len(weight) != n*k {
		return fmt.Errorf("a6 gemv1d: weight len %d != n*k %d", len(weight), n*k)
	}
	for r := 0; r < n; r++ {
		wRow := weight[r*k : (r+1)*k]
		var acc float64
		for c := 0; c < k; c++ {
			acc += float64(wRow[c]) * float64(x[c])
		}
		dst[r] = float32(acc)
	}
	return nil
}

// RunA6DecodeDispatch selects the decode kernel for (m, n, k) and computes
// dst[m, n] = a[m, k] * b[n, k]^T.
func RunA6DecodeDispatch(dst, a, b []float32, m, n, k int) (A6ShapeDispatch, error) {
	plan, err := SelectA6DecodeKernel(m, n, k)
	if err != nil {
		return A6ShapeDispatch{}, err
	}
	if len(dst) != m*n {
		return A6ShapeDispatch{}, fmt.Errorf("a6 dispatch: dst len %d != m*n %d", len(dst), m*n)
	}
	if len(a) != m*k {
		return A6ShapeDispatch{}, fmt.Errorf("a6 dispatch: a len %d != m*k %d", len(a), m*k)
	}
	if len(b) != n*k {
		return A6ShapeDispatch{}, fmt.Errorf("a6 dispatch: b len %d != n*k %d", len(b), n*k)
	}
	if plan.Mode == A6ModeGEMV1D {
		if err := RunA6DecodeGEMV1D(dst, a, b, n, k); err != nil {
			return A6ShapeDispatch{}, err
		}
		return plan, nil
	}
	for row := 0; row < m; row++ {
		aRow := a[row*k : (row+1)*k]
		for col := 0; col < n; col++ {
			bRow := b[col*k : (col+1)*k]
			var acc float64
			for c := 0; c < k; c++ {
				acc += float64(aRow[c]) * float64(bRow[c])
			}
			dst[row*n+col] = float32(acc)
		}
	}
	return plan, nil
}
