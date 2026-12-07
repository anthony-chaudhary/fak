package ggufload

import (
	"math"
	"slices"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

type hotPath51PackedMock struct {
	compute.Backend
	calls int
}

func (m *hotPath51PackedMock) MatVecPacked(ws []compute.Tensor, x []float32, xOff, yOff []int, yLen int) ([]float32, error) {
	m.calls++
	if err := compute.CheckPackedMatVec(ws, x, xOff, yOff, yLen); err != nil {
		return nil, err
	}
	out := make([]float32, yLen)
	for i, w := range ws {
		in := w.Shape[1]
		xv := compute.NewF32(m.Backend, []int{in}, x[xOff[i]:xOff[i]+in])
		y := m.Backend.MatMul(w, xv)
		copy(out[yOff[i]:yOff[i]+w.Shape[0]], m.Backend.Read(y))
		m.Backend.Free(y)
	}
	return out, nil
}

func TestHotPathNext100Bug51_MatVecBatchEmptyX(t *testing.T) {
	base := compute.Default()
	packed := &hotPath51PackedMock{Backend: base}

	dstPacked := []float32{9, 9}
	(&inkling2DeviceBatcher{be: packed}).MatVecBatch([]model.Inkling2LoopMatVecJob{
		{Matrix: &inkling2DeviceMatrix{cols: 0}, Dst: dstPacked, X: nil},
	})
	if !slices.Equal(dstPacked, []float32{0, 0}) {
		t.Fatalf("packed zero-width dst = %v, want [0 0]", dstPacked)
	}
	if packed.calls != 0 {
		t.Fatalf("packed calls = %d, want 0", packed.calls)
	}

	dstMatMul := []float32{7, 7}
	(&inkling2DeviceBatcher{be: base}).MatVecBatch([]model.Inkling2LoopMatVecJob{
		{Matrix: &inkling2DeviceMatrix{cols: 0}, Dst: dstMatMul, X: nil},
	})
	if !slices.Equal(dstMatMul, []float32{0, 0}) {
		t.Fatalf("matmul zero-width dst = %v, want [0 0]", dstMatMul)
	}

	dstExperts := []float32{5, 5}
	(&inkling2DeviceBatcher{be: packed}).MatVecBatch([]model.Inkling2LoopMatVecJob{
		{Experts: &inkling2DeviceExperts{cols: 0}, Dst: dstExperts, X: nil},
	})
	if !slices.Equal(dstExperts, []float32{0, 0}) {
		t.Fatalf("expert zero-width dst = %v, want [0 0]", dstExperts)
	}

	w := compute.NewF32(base, []int{2, 4}, []float32{1, 2, 3, 4, 2, 0, -1, 1})
	x := []float32{1, 1, 1, 1}
	dstMixedZero := []float32{3}
	dstMixedReal := make([]float32, 2)
	(&inkling2DeviceBatcher{be: packed}).MatVecBatch([]model.Inkling2LoopMatVecJob{
		{Matrix: &inkling2DeviceMatrix{cols: 4, padK: 4}, Dst: dstMixedZero, X: nil},
		{Matrix: &inkling2DeviceMatrix{be: base, w: w, rows: 2, cols: 4, padK: 4}, Dst: dstMixedReal, X: x},
	})
	if !slices.Equal(dstMixedZero, []float32{0}) {
		t.Fatalf("mixed empty-x dst = %v, want [0]", dstMixedZero)
	}
	if !slices.Equal(dstMixedReal, []float32{10, 2}) {
		t.Fatalf("mixed real dst = %v, want [10 2]", dstMixedReal)
	}
}

func TestHotPathNext100Bug52_DeviceBytesZeroAndOverflow(t *testing.T) {
	if got := inkling2DeviceBytes(TensorIQ4_NL, 0, 4, 0); got != 0 {
		t.Fatalf("IQ4_NL cols=0 = %d, want 0", got)
	}
	if got := inkling2DeviceBytes(TensorIQ4_NL, 1024, 0, 32); got != 0 {
		t.Fatalf("IQ4_NL rows=0 = %d, want 0", got)
	}
	if got := inkling2DeviceBytes(TensorIQ4_NL, 1024, 4, -8); got != 0 {
		t.Fatalf("IQ4_NL cols<0 = %d, want 0", got)
	}
	if got := inkling2DeviceBytes(TensorF32, 0, 0, 4); got != 0 {
		t.Fatalf("F32 rows=0 = %d, want 0", got)
	}
	if got := inkling2DeviceBytes(TensorF32, 0, -2, 4); got != 0 {
		t.Fatalf("F32 rows<0 = %d, want 0", got)
	}
	if got := inkling2DeviceBytes(TensorQ8_0, 0, 4, 0); got != 0 {
		t.Fatalf("Q8_0 cols=0 = %d, want 0", got)
	}
	if got := inkling2DeviceBytes(TensorNVFP4, 128, 0, 128); got != 0 {
		t.Fatalf("NVFP4 rows=0 = %d, want 0", got)
	}
	if got := inkling2DeviceBytes(TensorF32, 0, math.MaxInt, 2); got != math.MaxInt64 {
		t.Fatalf("F32 overflow = %d, want %d", got, int64(math.MaxInt64))
	}
	if got := inkling2DeviceBytes(TensorF32, 0, math.MaxInt32, math.MaxInt32); got != math.MaxInt64 {
		t.Fatalf("F32 4*n overflow = %d, want %d", got, int64(math.MaxInt64))
	}
	if got := inkling2DeviceBytes(TensorQ8_0, 0, math.MaxInt, 2); got != math.MaxInt64 {
		t.Fatalf("Q8_0 overflow = %d, want %d", got, int64(math.MaxInt64))
	}
	if got := inkling2DeviceBytes(TensorIQ4_NL, 1024, 4, math.MaxInt); got < 0 {
		t.Fatalf("IQ4_NL max cols negative = %d", got)
	}
	if got := inkling2DeviceBytes(TensorF32, 0, 4, 8); got != 128 {
		t.Fatalf("F32 [4,8] = %d, want 128", got)
	}
	if got := inkling2DeviceBytes(TensorQ8_0, 4*34, 4, 32); got != 144 {
		t.Fatalf("Q8_0 [4,32] = %d, want 144", got)
	}
}

func TestHotPathNext100Bug53_MappedRegionsOutOfBoundsOffset(t *testing.T) {
	data := make([]byte, 128)
	regions := inkling2MappedRegions(
		[]inkling2MappedShard{{data: data}},
		&File{
			TensorDataOffset: 64,
			Tensors: []TensorInfo{
				{Name: "token_embd.weight", FileOffset: 256},
			},
		},
	)
	if len(regions) != 1 || len(regions[0]) != 64 || &regions[0][0] != &data[64] { //boundarylint:ignore CHANGE_DETECTOR_TEST fixture region is split at the fixed 64-byte offset the test asserts
		t.Fatalf("got %d regions, want single [64:128] region", len(regions))
	}

	regions2 := inkling2MappedRegions(
		[]inkling2MappedShard{{data: data}},
		&File{
			TensorDataOffset: 64,
			Tensors: []TensorInfo{
				{Name: "token_embd.weight", FileOffset: 64},
				{Name: "output.weight", FileOffset: 256},
			},
		},
	)
	if len(regions2) != 0 {
		t.Fatalf("got %d regions, want 0", len(regions2))
	}

	regions3 := inkling2MappedRegions(
		[]inkling2MappedShard{{data: data}},
		&File{
			TensorDataOffset: 256,
			Tensors: []TensorInfo{
				{Name: "token_embd.weight", FileOffset: 300},
			},
		},
	)
	if len(regions3) != 0 {
		t.Fatalf("got %d regions, want 0", len(regions3))
	}
}
