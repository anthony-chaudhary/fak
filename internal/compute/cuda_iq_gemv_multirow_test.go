//go:build cuda && cgo

package compute

import (
	"math"
	"testing"
)

// G4 witnesses (not run on the workstation): the grouped projection must equal the rows=1 MatMul
// bit for bit, row by row, for every P in {1,2,4,8}. The rows=1 MatMul is cudaIQGEMV(P=1), the
// legacy kernel, so P=1 also pins each new multi-row instantiation against its baseline.
//
// Run on the G4 host (sm_120): go test -tags "cuda cgo" -run 'MultiRow|IQ1M|IQ2XS' ./internal/compute/

// checkGroupedProjectionBitIdentity runs the grouped projection for dt at every P in ps and
// compares each row's float bits against the legacy rows=1 MatMul of that row.
func checkGroupedProjectionBitIdentity(t *testing.T, dt Dtype, ps []int) {
	t.Helper()
	t.Setenv("FAK_CUDA_V41_GROUPED_UNION", "on")
	cb := cudaOrSkip(t)
	const out, in = 512, 1024
	raw := iqGEMVTestRawFor(dt, out, in, 0x2024113001)
	devW := cb.Upload(NewRawIQ(cb, dt, []int{out, in}, raw), dt)
	t.Cleanup(func() { cb.Free(devW) })
	if !cb.V41RoutedExpertGroupAvailable(dt, 8) {
		t.Fatalf("%s grouped projection must be admitted under FAK_CUDA_V41_GROUPED_UNION=on", dt.String())
	}
	for _, P := range ps {
		x := make([]float32, 0, P*in)
		for tok := 0; tok < P; tok++ {
			x = append(x, iqGEMVTestX(in, tok)...)
		}
		devX := cb.Upload(NewF32(cb, []int{P, in}, x), F32)
		grouped, err := cb.V41RoutedExpertGroupProject(devW, devX, P)
		if err != nil {
			t.Fatalf("%s P=%d grouped projection: %v", dt.String(), P, err)
		}
		got := cb.Read(grouped)
		for tok := 0; tok < P; tok++ {
			rowX := cb.Upload(NewF32(cb, []int{in}, iqGEMVTestX(in, tok)), F32)
			legacy := cb.MatMul(devW, rowX)
			want := cb.Read(legacy)
			cb.Free(legacy)
			cb.Free(rowX)
			for o := 0; o < out; o++ {
				if math.Float32bits(got[tok*out+o]) != math.Float32bits(want[o]) {
					t.Fatalf("%s P=%d row %d out %d: grouped %v != rows=1 %v", dt.String(), P, tok, o, got[tok*out+o], want[o])
				}
			}
		}
		cb.Free(grouped)
		cb.Free(devX)
	}
}

// fak-test:runtime slow est=20s lane=gpu
func TestCUDAIQ2XXSGroupedProjectionBitIdentity(t *testing.T) {
	checkGroupedProjectionBitIdentity(t, IQ2_XXS, []int{1, 2, 4, 8})
}

// fak-test:runtime slow est=20s lane=gpu
func TestCUDAIQ2XSGroupedProjectionBitIdentity(t *testing.T) {
	checkGroupedProjectionBitIdentity(t, IQ2_XS, []int{1, 2, 4, 8})
}

// fak-test:runtime slow est=20s lane=gpu
func TestCUDAIQ1MGroupedProjectionBitIdentity(t *testing.T) {
	checkGroupedProjectionBitIdentity(t, IQ1_M, []int{1, 2, 4, 8})
}
