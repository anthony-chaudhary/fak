//go:build cuda && cgo

package compute

import "testing"

// G4 witness (not run on the workstation): P beyond one 8-row launch. The multi-row entry splits
// P into 8-row chunks, and every chunk must keep each row bit-identical to the rows=1 MatMul,
// for all three admitted dtypes. P=9 and P=16 cover a partial and a full second chunk.
//
// Run on the G4 host (sm_120): go test -tags "cuda cgo" -run 'MultiRow' ./internal/compute/
// fak-test:runtime slow est=60s lane=gpu
func TestCUDAIQMultiRowChunkedBitIdentity(t *testing.T) {
	for _, dt := range []Dtype{IQ2_XXS, IQ2_XS, IQ1_M} {
		checkGroupedProjectionBitIdentity(t, dt, []int{9, 16})
	}
}
