package compute

import (
	"math"
	"testing"
)

func serialAttendRef(params CascadeAttentionParams, q, sinks, kc, vc []float32, pos int) []float32 {
	kd := params.effectiveKeyDim()
	vd := params.effectiveValueDim()
	gqa := params.Heads / params.KVHeads
	kStride := params.KVHeads * kd
	vStride := params.KVHeads * vd
	scale := params.Scale
	if scale == 0 {
		scale = float32(1.0 / math.Sqrt(float64(kd)))
	}
	first := 0
	if params.Window > 0 && pos+1 > params.Window {
		first = pos + 1 - params.Window
	}
	out := make([]float32, params.Heads*vd)
	n := pos - first + 1
	scores := make([]float64, n)
	for h := 0; h < params.Heads; h++ {
		kvh := h / gqa
		qh := q[h*kd : (h+1)*kd]
		m := math.Inf(-1)
		var sinkBias float32
		if params.HasSink {
			sinkBias = -sinks[h]
		}
		for idx := 0; idx < n; idx++ {
			p := first + idx
			kOff := p*kStride + kvh*kd
			dot := float32(0)
			for i := 0; i < kd; i++ {
				dot += qh[i] * kc[kOff+i]
			}
			scores[idx] = float64(dot*scale + sinkBias)
			m = math.Max(m, scores[idx])
		}
		denom := 0.0
		if params.HasSink {
			if m < 0 {
				m = 0
			}
			denom = math.Exp(-m)
		}
		for idx := 0; idx < n; idx++ {
			scores[idx] = math.Exp(scores[idx] - m)
			denom += scores[idx]
		}
		for i := 0; i < vd; i++ {
			acc := 0.0
			for idx := 0; idx < n; idx++ {
				p := first + idx
				vOff := p*vStride + kvh*vd
				acc += (scores[idx] / denom) * float64(vc[vOff+i])
			}
			out[h*vd+i] = float32(acc)
		}
	}
	return out
}

// fak-test:runtime fast est=2s
func TestCascadeAttentionParity(t *testing.T) {
	cases := []struct {
		name   string
		params CascadeAttentionParams
		pos    int
	}{
		{
			name: "StandardGQA",
			params: CascadeAttentionParams{
				Arch:    CascadeArchGQA,
				Heads:   8,
				KVHeads: 2,
				HeadDim: 64,
				PrefLen: 48,
				PrefCap: 64,
				SufCap:  32,
			},
			pos: 63,
		},
		{
			name: "StandardGQA_Windowed",
			params: CascadeAttentionParams{
				Arch:    CascadeArchGQA,
				Heads:   8,
				KVHeads: 2,
				HeadDim: 64,
				Window:  32,
				PrefLen: 48,
				PrefCap: 64,
				SufCap:  32,
			},
			pos: 63,
		},
		{
			name: "Qwen38_GQA_WithSink",
			params: CascadeAttentionParams{
				Arch:    CascadeArchQwen38,
				Heads:   16,
				KVHeads: 4,
				HeadDim: 128,
				PrefLen: 64,
				PrefCap: 64,
				SufCap:  32,
				HasSink: true,
			},
			pos: 80,
		},
		{
			name: "MLA_AbsorbedLatent",
			params: CascadeAttentionParams{
				Arch:     CascadeArchMLA,
				Heads:    8,
				KVHeads:  1,
				KeyDim:   96,
				ValueDim: 64,
				PrefLen:  48,
				PrefCap:  64,
				SufCap:   32,
			},
			pos: 63,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := tc.params
			kd := p.effectiveKeyDim()
			vd := p.effectiveValueDim()
			kStride := p.KVHeads * kd
			vStride := p.KVHeads * vd

			q := make([]float32, p.Heads*kd)
			sinks := make([]float32, p.Heads)
			kc := make([]float32, (tc.pos+1)*kStride)
			vc := make([]float32, (tc.pos+1)*vStride)
			for i := range q {
				q[i] = float32((i%11)-5) * 0.1
			}
			for i := range sinks {
				sinks[i] = float32(i)*0.15 - 0.4
			}
			for i := range kc {
				kc[i] = float32((i%17)-8) * 0.07
			}
			for i := range vc {
				vc[i] = float32((i%19)-9) * 0.06
			}

			prefK := kc[:p.PrefLen*kStride]
			prefV := vc[:p.PrefLen*vStride]
			sufK := make([]float32, p.SufCap*kStride)
			sufV := make([]float32, p.SufCap*vStride)
			for posIdx := p.PrefLen; posIdx <= tc.pos; posIdx++ {
				slot := (posIdx - p.PrefLen) % p.SufCap
				copy(sufK[slot*kStride:(slot+1)*kStride], kc[posIdx*kStride:(posIdx+1)*kStride])
				copy(sufV[slot*vStride:(slot+1)*vStride], vc[posIdx*vStride:(posIdx+1)*vStride])
			}

			got := make([]float32, p.Heads*vd)
			if err := CascadeAttendCPU(p, q, sinks, prefK, prefV, sufK, sufV, got, tc.pos); err != nil {
				t.Fatalf("CascadeAttendCPU: %v", err)
			}
			want := serialAttendRef(p, q, sinks, kc, vc, tc.pos)
			maxDiff := 0.0
			for i := range got {
				d := math.Abs(float64(got[i] - want[i]))
				if d > maxDiff {
					maxDiff = d
				}
			}
			if maxDiff > 1e-5 {
				t.Fatalf("%s maxDiff=%g > 1e-5", tc.name, maxDiff)
			}
		})
	}
}

// fak-test:runtime fast est=2s
func TestCascadeAttentionBatchAndPool(t *testing.T) {
	p := CascadeAttentionParams{
		Arch:    CascadeArchQwen38,
		Heads:   8,
		KVHeads: 2,
		HeadDim: 64,
		PrefLen: 32,
		PrefCap: 32,
		SufCap:  24,
	}
	pool, err := NewSharedPrefixPool(p.KVHeads, p.HeadDim, p.HeadDim, p.PrefLen, p.PrefCap, false)
	if err != nil {
		t.Fatalf("NewSharedPrefixPool: %v", err)
	}
	defer pool.Release()

	kStride := p.KVHeads * p.HeadDim
	prefK := make([]float32, p.PrefLen*kStride)
	prefV := make([]float32, p.PrefLen*kStride)
	for i := range prefK {
		prefK[i] = float32((i%13)-6) * 0.08
		prefV[i] = float32((i%15)-7) * 0.07
	}
	if err := pool.LoadPrefix(prefK, prefV); err != nil {
		t.Fatalf("LoadPrefix: %v", err)
	}

	positions := []int{20, 31, 32, 50}
	c := len(positions)
	q := make([]float32, c*p.Heads*p.HeadDim)
	sufK := make([]float32, c*p.SufCap*kStride)
	sufV := make([]float32, c*p.SufCap*kStride)
	out := make([]float32, c*p.Heads*p.HeadDim)

	for s, pos := range positions {
		qOff := s * p.Heads * p.HeadDim
		for i := 0; i < p.Heads*p.HeadDim; i++ {
			q[qOff+i] = float32(((s+i)%9)-4) * 0.12
		}
		skBase := s * p.SufCap * kStride
		for tok := p.PrefLen; tok <= pos; tok++ {
			slot := (tok - p.PrefLen) % p.SufCap
			for i := 0; i < kStride; i++ {
				sufK[skBase+slot*kStride+i] = float32(((tok+s+i)%11)-5) * 0.06
				sufV[skBase+slot*kStride+i] = float32(((tok+s+i)%7)-3) * 0.09
			}
		}
	}

	if err := CascadeAttendBatchCPU(p, pool, sufK, sufV, q, nil, out, positions); err != nil {
		t.Fatalf("CascadeAttendBatchCPU: %v", err)
	}

	for s, pos := range positions {
		totalToks := pos + 1
		if totalToks < p.PrefLen {
			totalToks = p.PrefLen
		}
		kc := make([]float32, totalToks*kStride)
		vc := make([]float32, totalToks*kStride)
		copy(kc, prefK)
		copy(vc, prefV)
		skBase := s * p.SufCap * kStride
		for tok := p.PrefLen; tok <= pos; tok++ {
			slot := (tok - p.PrefLen) % p.SufCap
			copy(kc[tok*kStride:(tok+1)*kStride], sufK[skBase+slot*kStride:skBase+(slot+1)*kStride])
			copy(vc[tok*kStride:(tok+1)*kStride], sufV[skBase+slot*kStride:skBase+(slot+1)*kStride])
		}
		qSlice := q[s*p.Heads*p.HeadDim : (s+1)*p.Heads*p.HeadDim]
		want := serialAttendRef(p, qSlice, nil, kc, vc, pos)
		got := out[s*p.Heads*p.HeadDim : (s+1)*p.Heads*p.HeadDim]
		maxDiff := 0.0
		for i := range got {
			d := math.Abs(float64(got[i] - want[i]))
			if d > maxDiff {
				maxDiff = d
			}
		}
		if maxDiff > 1e-5 {
			t.Fatalf("seq %d (pos=%d) maxDiff=%g > 1e-5", s, pos, maxDiff)
		}
	}
}
