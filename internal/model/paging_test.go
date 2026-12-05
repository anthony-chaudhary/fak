package model

import (
	"math/rand"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func pagingRandVec(rng *rand.Rand, n int) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = rng.Float32()*2 - 1
	}
	return v
}

func TestPagedKernelMatMulBitEqualResident(t *testing.T) {
	be := compute.Default()
	const out, in = 8, 16
	rng := rand.New(rand.NewSource(7))
	w := pagingRandVec(rng, out*in)
	x := pagingRandVec(rng, in)
	xt := be.Upload(compute.NewF32(be, []int{in}, x), compute.F32)

	wRes := be.Upload(compute.NewF32(be, []int{out, in}, w), compute.F32)
	yRes := be.Read(be.MatMul(wRes, xt))

	pk := newPagedKernel(be)
	yPaged := pk.matMul([]int{out, in}, w, xt)
	if len(yPaged) != len(yRes) {
		t.Fatalf("paged len %d, want %d", len(yPaged), len(yRes))
	}
	for i := range yRes {
		if yPaged[i] != yRes[i] {
			t.Fatalf("paged GEMM not bit-equal to resident at %d: %v != %v", i, yPaged[i], yRes[i])
		}
	}
	if pk.pageIn != 1 {
		t.Fatalf("pageIn = %d after one op, want 1", pk.pageIn)
	}

	yPaged2 := pk.matMul([]int{out, in}, w, xt)
	if pk.pageIn != 2 {
		t.Fatalf("pageIn = %d after two ops, want 2 (each use pages in afresh)", pk.pageIn)
	}
	for i := range yRes {
		if yPaged2[i] != yRes[i] {
			t.Fatalf("second paged GEMM not bit-equal to resident at %d", i)
		}
	}
}

func TestPagedKernelLeavesNoResidentFootprint(t *testing.T) {
	be := compute.Default()
	m := NewSynthetic(tpFwdBaseCfg())
	s := m.NewBackendSession(be)
	defer s.Close()

	const out, in = 8, 16
	rng := rand.New(rand.NewSource(11))
	w := pagingRandVec(rng, out*in)
	x := pagingRandVec(rng, in)
	xt := be.Upload(compute.NewF32(be, []int{in}, x), compute.F32)

	before := len(s.halW)
	pk := newPagedKernel(be)
	_ = pk.matMul([]int{out, in}, w, xt)
	if len(s.halW) != before {
		t.Fatalf("paged matMul changed halW (%d -> %d): a paged weight must leave no resident footprint", before, len(s.halW))
	}

	name := layerName(0, "self_attn.q_proj.weight")
	if !m.has(name) {
		t.Skipf("fixture has no %s", name)
	}
	_ = s.weightHAL(name)
	if len(s.halW) <= before {
		t.Fatalf("weightHAL did not populate halW (%d), expected a resident weight — the paging contrast is meaningless", len(s.halW))
	}
}

func TestPagedKernelPageInUsesOffloadClass(t *testing.T) {
	be := &uploadClassRecordingBackend{Backend: compute.Default()}
	pk := newPagedKernel(be)

	const out, in = 2, 3
	x := compute.NewF32(compute.Default(), []int{in}, []float32{1, 2, 3})
	_ = pk.matMul([]int{out, in}, []float32{1, 0, 0, 1, 1, -1}, x)

	if !recordedUploadClass(be, compute.MemoryOffload, "paged-weight") {
		t.Fatalf("paged weight upload classes/sites = %v/%v, want offload/paged-weight", be.classes, be.sites)
	}
}
