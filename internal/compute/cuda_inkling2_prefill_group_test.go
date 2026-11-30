//go:build cuda && cgo

package compute

import (
	"math"
	"math/rand"
	"testing"
)

// The tensor-core attend runs query-group sizes 3 (Inkling-2 Mini) and 6 (Inkling-2
// Small) on the fast path with fp32 and f16 caches, and refuses any other ratio on the
// f16 path. Output must be finite for every instantiated ratio.
// fak-test:runtime integration est=10s lane=optin
func TestCUDAInk2PAttendGroupRatios(t *testing.T) {
	cb := cudaNVFP4OrSkip(t)
	r := rand.New(rand.NewSource(47))
	const T, capKeys, kvHeads, headDim, relLen = 40, 64, 8, 128, 16
	alloc := func(n int) Tensor {
		tt, err := cb.Ink2Alloc(n)
		if err != nil {
			t.Fatal(err)
		}
		return tt
	}
	upload := func(v []float32) Tensor {
		tt := alloc(len(v))
		if err := cb.Ink2Write(Ink2At(tt, 0), v); err != nil {
			t.Fatal(err)
		}
		return tt
	}
	fill := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(r.NormFloat64())
		}
		return v
	}
	for _, heads := range []int{3 * kvHeads, 6 * kvHeads} {
		p := Ink2AttnParams{Heads: heads, KVHeads: kvHeads, HeadDim: headDim, RelLen: relLen, QKClip: 3, RelClip: 2,
			Eps: 1e-6, Alpha: 0.1, Floor: 64, Scale: float32(1 / math.Sqrt(headDim))}
		q := upload(fill(T * heads * headDim))
		rr := upload(fill(T * heads * relLen))
		sinks := upload(fill(T * heads))
		rel := upload(fill(T * heads * relLen))
		kc := upload(fill(capKeys * kvHeads * headDim))
		vc := upload(fill(capKeys * kvHeads * headDim))
		o := alloc(T * heads * headDim)
		if err := cb.Ink2PAttend(Ink2At(q, 0), Ink2At(rr, 0), Ink2At(sinks, 0), Ink2At(rel, 0), Ink2At(kc, 0), Ink2At(vc, 0),
			Ink2At(o, 0), p, capKeys, 0, capKeys, 0, T); err != nil {
			t.Fatalf("group %d: fp32 attend: %v", heads/kvHeads, err)
		}
		out, err := cb.Ink2Read(Ink2At(o, 0), T*heads*headDim)
		if err != nil {
			t.Fatal(err)
		}
		for i, x := range out {
			if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
				t.Fatalf("group %d: fp32 out[%d] = %v", heads/kvHeads, i, x)
			}
		}
		// f16 caches: zero bit patterns are 0.0, so the attend sees a finite cache
		kh := alloc((capKeys*kvHeads*headDim + 1) / 2)
		vh := alloc((capKeys*kvHeads*headDim + 1) / 2)
		zeros := make([]float32, (capKeys*kvHeads*headDim+1)/2)
		if err := cb.Ink2Write(Ink2At(kh, 0), zeros); err != nil {
			t.Fatal(err)
		}
		if err := cb.Ink2Write(Ink2At(vh, 0), zeros); err != nil {
			t.Fatal(err)
		}
		if err := cb.Ink2PAttendHalf(Ink2At(q, 0), Ink2At(rr, 0), Ink2At(sinks, 0), Ink2At(rel, 0), Ink2At(kh, 0), Ink2At(vh, 0),
			Ink2At(o, 0), p, capKeys, 0, capKeys, 0, T); err != nil {
			t.Fatalf("group %d: f16 attend: %v", heads/kvHeads, err)
		}
	}
	// a ratio outside the instantiated set has no tensor-core path
	bad := Ink2AttnParams{Heads: 4 * kvHeads, KVHeads: kvHeads, HeadDim: headDim, RelLen: relLen, QKClip: 3,
		RelClip: 2, Eps: 1e-6, Alpha: 0.1, Floor: 64, Scale: float32(1 / math.Sqrt(headDim))}
	tt := alloc(T * bad.Heads * headDim)
	if err := cb.Ink2PAttendHalf(Ink2At(tt, 0), Ink2At(tt, 0), Ink2At(tt, 0), Ink2At(tt, 0), Ink2At(tt, 0), Ink2At(tt, 0),
		Ink2At(tt, 0), bad, capKeys, 0, capKeys, 0, T); err == nil {
		t.Fatal("f16 attend accepted a query-group size of 4")
	}
}
