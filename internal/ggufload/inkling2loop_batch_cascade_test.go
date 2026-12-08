package ggufload

import (
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
)

func inkling2CascadeRefAttend(q, r, sinks, relBias, prefK, prefV, sufK, sufV []float32,
	heads, kvHeads, headDim, relLen, extent, prefLen, sufCap, pos int, scale float32) []float32 {
	out := make([]float32, heads*headDim)
	kvDim := kvHeads * headDim
	gqa := heads / kvHeads
	for h := 0; h < heads; h++ {
		kvh := h / gqa
		qh := q[h*headDim : (h+1)*headDim]
		rh := r[h*relLen : (h+1)*relLen]
		m := 0.0
		l := 1.0
		acc := make([]float64, headDim)
		step := func(kr, vr []float32, p int) {
			d := float32(0)
			for i := 0; i < headDim; i++ {
				d += qh[i] * kr[i]
			}
			dist := pos - p
			rd := float32(0)
			if dist >= 0 && dist < extent {
				rb := relBias[dist*relLen : (dist+1)*relLen]
				for i := 0; i < relLen; i++ {
					rd += rb[i] * rh[i]
				}
			}
			bias := -sinks[h]
			if dist < extent {
				bias += rd
			}
			s := float64(d*scale + bias)
			mn := math.Max(m, s)
			a := math.Exp(m - mn)
			b := math.Exp(s - mn)
			l = l*a + b
			m = mn
			for i := 0; i < headDim; i++ {
				acc[i] = acc[i]*a + b*float64(vr[i])
			}
		}
		for p := 0; p < prefLen && p <= pos; p++ {
			off := p*kvDim + kvh*headDim
			step(prefK[off:off+headDim], prefV[off:off+headDim], p)
		}
		for p := prefLen; p <= pos; p++ {
			slot := (p - prefLen) % sufCap
			off := slot*kvDim + kvh*headDim
			step(sufK[off:off+headDim], sufV[off:off+headDim], p)
		}
		for i := 0; i < headDim; i++ {
			out[h*headDim+i] = float32(acc[i] / l)
		}
	}
	return out
}

func inkling2SerialRefAttend(q, r, sinks, relBias, kc, vc []float32,
	heads, kvHeads, headDim, relLen, extent, pos int, scale float32) []float32 {
	out := make([]float32, heads*headDim)
	kvDim := kvHeads * headDim
	gqa := heads / kvHeads
	n := pos + 1
	scores := make([]float64, n)
	for h := 0; h < heads; h++ {
		kvh := h / gqa
		qh := q[h*headDim : (h+1)*headDim]
		rh := r[h*relLen : (h+1)*relLen]
		m := math.Inf(-1)
		for p := 0; p < n; p++ {
			off := p*kvDim + kvh*headDim
			kr := kc[off : off+headDim]
			d := float32(0)
			for i := 0; i < headDim; i++ {
				d += qh[i] * kr[i]
			}
			dist := pos - p
			rd := float32(0)
			if dist < extent {
				rb := relBias[dist*relLen : (dist+1)*relLen]
				for i := 0; i < relLen; i++ {
					rd += rb[i] * rh[i]
				}
			}
			bias := -sinks[h]
			if dist < extent {
				bias += rd
			}
			scores[p] = float64(d*scale + bias)
			m = math.Max(m, scores[p])
		}
		if m < 0 {
			m = 0
		}
		denom := math.Exp(-m)
		for p := 0; p < n; p++ {
			scores[p] = math.Exp(scores[p] - m)
			denom += scores[p]
		}
		for i := 0; i < headDim; i++ {
			acc := 0.0
			for p := 0; p < n; p++ {
				off := p*kvDim + kvh*headDim
				acc += (scores[p] / denom) * float64(vc[off+i])
			}
			out[h*headDim+i] = float32(acc)
		}
	}
	return out
}

// fak-test:runtime fast est=2ms
func TestInkling2SwarmCascadeParity(t *testing.T) {
	const (
		heads   = 6
		kvHeads = 2
		headDim = 32
		relLen  = 8
		extent  = 16
		prefLen = 24
		sufCap  = 16
		pos     = 31
	)
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	kvDim := kvHeads * headDim
	q := make([]float32, heads*headDim)
	r := make([]float32, heads*relLen)
	sinks := make([]float32, heads)
	relBias := make([]float32, extent*relLen)
	kc := make([]float32, (pos+1)*kvDim)
	vc := make([]float32, (pos+1)*kvDim)
	for i := range q {
		q[i] = float32((i%11)-5) * 0.1
	}
	for i := range r {
		r[i] = float32((i%7)-3) * 0.1
	}
	for i := range sinks {
		sinks[i] = float32(i)*0.2 - 0.5
	}
	for i := range relBias {
		relBias[i] = float32((i%13)-6) * 0.05
	}
	for i := range kc {
		kc[i] = float32((i%17)-8) * 0.07
		vc[i] = float32((i%19)-9) * 0.06
	}
	prefK := kc[:prefLen*kvDim]
	prefV := vc[:prefLen*kvDim]
	sufK := kc[prefLen*kvDim:]
	sufV := vc[prefLen*kvDim:]

	got := inkling2CascadeRefAttend(q, r, sinks, relBias, prefK, prefV, sufK, sufV,
		heads, kvHeads, headDim, relLen, extent, prefLen, sufCap, pos, scale)
	want := inkling2SerialRefAttend(q, r, sinks, relBias, kc, vc,
		heads, kvHeads, headDim, relLen, extent, pos, scale)
	maxDiff := 0.0
	for i := range got {
		d := math.Abs(float64(got[i] - want[i]))
		if d > maxDiff {
			maxDiff = d
		}
	}
	if maxDiff > 1e-5 {
		t.Fatalf("cascade vs serial maxDiff=%g > 1e-5", maxDiff)
	}
}

// fak-test:runtime fast est=2ms
func TestInkling2SwarmMemoryBudget(t *testing.T) {
	hp := model.Inkling2LoopHParams{
		Hidden: 2304, Layers: 24, Heads: 24, KVHeads: 8, HeadDim: 128,
		SlidingWindow: 1024, ConvKernel: 4, Passes: 3, CoreStart: 6, CoreEnd: 18,
		LocalLayer: []bool{
			true, true, true, true, true, false,
			true, true, true, true, true, false,
			true, true, true, true, true, false,
			true, true, true, true, true, false,
		},
	}
	slots := 48
	baseCaps := make([]int, slots)
	for s := 0; s < slots; s++ {
		if inkling2LocalRing(hp, s) {
			baseCaps[s] = hp.SlidingWindow
		} else {
			baseCaps[s] = 16384
		}
	}
	C := 128
	prefLen := 16000
	sufCap := 384
	caps := inkling2BatchCaps(hp, baseCaps, prefLen+sufCap, 128)
	baseBytes := inkling2BatchBytes(hp, caps, C, 1<<20, 1<<20, true)
	cascBytes := inkling2BatchBytesCascade(hp, caps, C, 1<<20, 1<<20, true, prefLen, sufCap)
	ratio := float64(baseBytes) / float64(cascBytes)
	if ratio < 3.0 {
		t.Fatalf("expected >=3x total memory reduction at C=%d P=%d, got %.2fx (base=%d casc=%d)", C, prefLen, ratio, baseBytes, cascBytes)
	}
	t.Logf("C=%d P=%d: base=%.1f MiB vs cascade=%.1f MiB (%.2fx reduction)",
		C, prefLen, float64(baseBytes)/(1<<20), float64(cascBytes)/(1<<20), ratio)
}
