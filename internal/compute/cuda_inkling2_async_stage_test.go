//go:build cuda && cgo

package compute

import (
	"math"
	"testing"
)

func TestInkling2AsyncStageH2DAndEventHandoff(t *testing.T) {
	cb := cudaOrSkip(t)
	const n = 256
	xHost := make([]float32, n)
	wHost := make([]float32, n)
	for i := range xHost {
		xHost[i] = float32((i%19)-9) * 0.25
		wHost[i] = 1.0 + float32(i%5)*0.1
	}
	dst := cb.Upload(NewF32(Default(), []int{1, n}, make([]float32, n)), F32)
	wDev := cb.Upload(NewF32(Default(), []int{n}, wHost), F32)
	defer cb.Recycle()

	c0, h0 := Inkling2AsyncStageStats()
	if err := cb.Inkling2AsyncStageH2D(dst, xHost); err != nil {
		t.Fatalf("Inkling2AsyncStageH2D: %v", err)
	}
	out := cb.RMSNorm(dst, wDev, 1e-5)
	got := cb.Read(out)

	refIn := cb.Upload(NewF32(Default(), []int{1, n}, xHost), F32)
	refOut := cb.RMSNorm(refIn, wDev, 1e-5)
	want := cb.Read(refOut)

	c1, h1 := Inkling2AsyncStageStats()
	if c1 <= c0 || h1 <= h0 {
		t.Fatalf("expected async stage copy+handoff counters to increment: before=(%d,%d) after=(%d,%d)", c0, h0, c1, h1)
	}
	for i := range want {
		if d := math.Abs(float64(got[i] - want[i])); d > 1e-5 {
			t.Fatalf("async staged RMSNorm[%d] diff=%g > 1e-5", i, d)
		}
	}
}
