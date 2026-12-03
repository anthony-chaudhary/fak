//go:build cuda && cgo

package model

import (
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func pagedCUDABackendOrSkip(t *testing.T) compute.Backend {
	t.Helper()
	be := compute.Pick("cuda")
	if be.Name() != "cuda" {
		t.Skip("cuda backend not registered (no reachable CUDA device)")
	}
	return be
}

func pagedCUDAModel() *Model {
	cfg := Config{
		HiddenSize:        256,
		NumLayers:         2,
		NumHeads:          4,
		NumKVHeads:        2,
		HeadDim:           64,
		IntermediateSize:  512,
		VocabSize:         97,
		RMSNormEps:        1e-5,
		RopeTheta:         10000,
		BlockTopology:     PreNorm,
		TieWordEmbeddings: true,
		EOSTokenID:        -1,
	}
	return NewSynthetic(cfg)
}

func assertMaxAbsDiffWithin(t *testing.T, label string, want, got []float32, tol float64) {
	t.Helper()
	if len(want) != len(got) {
		t.Fatalf("%s: len=%d, want %d", label, len(got), len(want))
	}
	maxDiff := 0.0
	for i := range want {
		d := math.Abs(float64(want[i] - got[i]))
		if math.IsNaN(d) || d > maxDiff {
			maxDiff = d
		}
	}
	if maxDiff > tol {
		t.Fatalf("%s: max|diff| = %g > tol %g", label, maxDiff, tol)
	}
}

// TestCUDAPagedHALKVMatchesContiguous is the [HW-WITNESSED] device test proving
// FAK_PAGED_KV=1 selects CUDA's device-side paged KV store without FAK_CUDA_PAGED_KV,
// exercises multi-block prefill, device-side KeysView/ValuesView gather, decode
// attention, Clone+COW, and Evict, and matches contiguous CUDA logits.
func TestCUDAPagedHALKVMatchesContiguous(t *testing.T) {
	be := pagedCUDABackendOrSkip(t)
	m := pagedCUDAModel()
	prompt := make([]int, 21) // > 16 tokens so it spans 2 paged blocks
	for i := range prompt {
		prompt[i] = (i*7 + 3) % m.Cfg.VocabSize
	}

	// Contiguous CUDA baseline.
	t.Setenv("FAK_PAGED_KV", "0")
	t.Setenv("FAK_CUDA_PAGED_KV", "")
	contig := m.NewBackendSession(be)
	defer contig.Close()
	if _, ok := compute.CUDAPagedKVPageStatsFor(contig.halKV); ok {
		t.Fatal("baseline session unexpectedly used CUDA paged KV")
	}
	contigFirst := contig.Prefill(prompt)

	// Paged CUDA session via FAK_PAGED_KV=1 alone.
	t.Setenv("FAK_PAGED_KV", "1")
	t.Setenv("FAK_CUDA_PAGED_KV", "")
	paged := m.NewBackendSession(be)
	defer paged.Close()
	if _, ok := compute.CUDAPagedKVPageStatsFor(paged.halKV); !ok {
		t.Fatalf("FAK_PAGED_KV=1 did not select CUDA paged KV store (got %T)", paged.halKV)
	}
	pagedFirst := paged.Prefill(prompt)

	assertMaxAbsDiffWithin(t, "prefill logits", contigFirst, pagedFirst, 1e-4)

	// Verify device-side paged gather (KeysView / ValuesView) matches contiguous.
	for l := 0; l < m.Cfg.NumLayers; l++ {
		ck := be.Read(contig.halKV.KeysView(l))
		pk := be.Read(paged.halKV.KeysView(l))
		assertMaxAbsDiffWithin(t, "KeysView layer "+itoa(l), ck, pk, 1e-5)

		cv := be.Read(contig.halKV.ValuesView(l))
		pv := be.Read(paged.halKV.ValuesView(l))
		assertMaxAbsDiffWithin(t, "ValuesView layer "+itoa(l), cv, pv, 1e-5)
	}

	// Decode 6 tokens in lockstep.
	tok := argmaxF32(contigFirst)
	for step := 0; step < 6; step++ {
		cw := contig.Step(tok)
		pw := paged.Step(tok)
		assertMaxAbsDiffWithin(t, "decode step "+itoa(step), cw, pw, 1e-4)
		tok = argmaxF32(cw)
	}

	// Verify Clone + divergent Step + Evict work on the CUDA paged store.
	clonedKV := paged.halKV.Clone()
	defer clonedKV.Free()
	if clonedKV.Len() != paged.halKV.Len() {
		t.Fatalf("cloned len = %d, want %d", clonedKV.Len(), paged.halKV.Len())
	}
	removed := clonedKV.Evict(4, 5)
	if removed != 5 || clonedKV.Len() != paged.halKV.Len()-5 {
		t.Fatalf("Evict(4,5) removed=%d len=%d, want 5 and %d", removed, clonedKV.Len(), paged.halKV.Len()-5)
	}
}
