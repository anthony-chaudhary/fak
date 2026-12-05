package model

import (
	"math"
	"testing"
)

type v41SRFixture struct {
	Ratio      int // compressor group width (2: one compression boundary)
	Width      int // compressor latent width (v41CompressorWidth == HeadDim)
	Hidden     int // model hidden width (the projection input width)
	Eps        float64
	NormWeight []float32 // length Width

	Inputs [][]float32

	WKV   []float32
	WGate []float32

	SrcQ       []float32
	SrcWeights []float32 // per-head reduction weight, length 1
	SrcTopK    int
	SrcOffset  int

	ReaderQ       []float32
	ReaderWeights []float32
	ReaderTopK    int
}

func v41SRFixtureValues() v41SRFixture {
	H := 64
	W := 32
	proj := func(seed int) []float32 {
		out := make([]float32, W*H)
		for r := 0; r < W; r++ {
			for c := 0; c < H; c++ {
				v := ((r+seed+1)*(c+2))%7 - 3
				out[r*H+c] = float32(v) / 8
			}
		}
		return out
	}
	mkInput := func(base float64) []float32 {
		in := make([]float32, H)
		for c := 0; c < H; c++ {
			in[c] = float32(math.Sin(base + float64(c)*0.17))
		}
		return in
	}
	return v41SRFixture{
		Ratio:      2,
		Width:      W,
		Hidden:     H,
		Eps:        1e-6,
		NormWeight: []float32{1.25, 0.75, 1.5, 1.1, 0.9, 1.35, 1.05, 0.8, 1.4, 0.95, 1.2, 1.15, 0.85, 1.3, 1.0, 1.25, 0.7, 1.45, 1.05, 0.9, 1.15, 1.3, 0.8, 1.2, 1.1, 1.35, 0.75, 1.25, 1.0, 1.4, 0.95, 1.05},
		Inputs: [][]float32{
			mkInput(0.1),
			mkInput(0.7),
			mkInput(1.3),
			mkInput(1.9),
		},
		WKV:           proj(0),
		WGate:         proj(1),
		SrcQ:          v41SRMakeVec(W, 0.31),
		SrcWeights:    []float32{1.3},
		SrcTopK:       2,
		SrcOffset:     0,
		ReaderQ:       v41SRMakeVec(W, 0.83),
		ReaderWeights: []float32{0.8},
		ReaderTopK:    2,
	}
}

func v41SRMakeVec(n int, phase float64) []float32 {
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		out[i] = float32(math.Cos(phase + float64(i)*0.23))
	}
	return out
}

func v41SRRefBF16(v float64) float64 {
	f := float32(v)
	bits := math.Float32bits(f)
	bits += 0x7fff + ((bits >> 16) & 1)
	return float64(math.Float32frombits(bits & 0xffff0000))
}

func v41SRRefProject(w, x []float32, out, in int, row int) []float64 {
	y := make([]float64, out)
	for o := 0; o < out; o++ {
		var acc float64
		for i := 0; i < in; i++ {
			acc += float64(w[o*in+i]) * float64(x[i])
		}
		y[o] = acc
	}
	return y
}

func v41SRRefPool(ratio, width int, kv, score [][]float64, normWeight []float32, eps float64) [][]float32 {
	var out [][]float32
	for start := 0; start+ratio <= len(kv); start += ratio {
		pooled := make([]float64, width)
		for dim := 0; dim < width; dim++ {
			maxScore := math.Inf(-1)
			for t := 0; t < ratio; t++ {
				if s := score[start+t][dim]; s > maxScore {
					maxScore = s
				}
			}
			weights := make([]float64, ratio)
			var denom float64
			for t := 0; t < ratio; t++ {
				weights[t] = math.Exp(score[start+t][dim] - maxScore)
				denom += weights[t]
			}
			var acc float64
			for t := 0; t < ratio; t++ {
				acc += kv[start+t][dim] * (weights[t] / denom)
			}
			pooled[dim] = acc
		}
		var meanSquare float64
		for dim := 0; dim < width; dim++ {
			pooled[dim] = v41SRRefBF16(pooled[dim])
			meanSquare += pooled[dim] * pooled[dim]
		}
		rstd := 1 / math.Sqrt(meanSquare/float64(width)+eps)
		row := make([]float32, width)
		for dim := 0; dim < width; dim++ {
			row[dim] = float32(v41SRRefBF16(pooled[dim] * rstd * float64(normWeight[dim])))
		}
		out = append(out, row)
	}
	return out
}

func v41SRRefScores(q, keys []float32, weights []float32, nHeads, headDim, compressLen int) []float64 {
	out := make([]float64, compressLen)
	for t := 0; t < compressLen; t++ {
		var acc float64
		for h := 0; h < nHeads; h++ {
			var dot float64
			for d := 0; d < headDim; d++ {
				dot += float64(q[h*headDim+d]) * float64(keys[t*headDim+d])
			}
			if dot < 0 {
				dot = 0
			}
			acc += dot * float64(weights[h])
		}
		out[t] = acc
	}
	return out
}

func v41SRRefSelectRows(scores []float64, compressLen, topK, offset int, mask []bool) []int32 {
	invisible := math.Inf(-1)
	type ranked struct {
		pos   int
		score float64
	}
	all := make([]ranked, len(scores))
	for t := range scores {
		s := scores[t]
		if t >= compressLen || (mask != nil && !mask[t]) {
			s = invisible
		}
		all[t] = ranked{pos: t, score: s}
	}
	for i := 1; i < len(all); i++ {
		for j := i; j > 0 && all[j].score > all[j-1].score; j-- {
			all[j], all[j-1] = all[j-1], all[j]
		}
	}
	keep := topK
	if keep > len(all) {
		keep = len(all)
	}
	if keep < 0 {
		keep = 0
	}
	chosen := all[:keep]
	for i := 1; i < len(chosen); i++ {
		for j := i; j > 0 && chosen[j].pos < chosen[j-1].pos; j-- {
			chosen[j], chosen[j-1] = chosen[j-1], chosen[j]
		}
	}
	out := make([]int32, len(chosen))
	for i, sel := range chosen {
		if sel.pos >= compressLen || sel.score == invisible {
			out[i] = -1
			continue
		}
		out[i] = int32(sel.pos + offset)
	}
	return out
}

func v41SRRefCompressedRows(f v41SRFixture, seq int) [][]float32 {
	var kv, score [][]float64
	for pos := 0; pos < seq; pos++ {
		kv = append(kv, v41SRRefProject(f.WKV, f.Inputs[pos], f.Width, f.Hidden, pos))
		score = append(score, v41SRRefProject(f.WGate, f.Inputs[pos], f.Width, f.Hidden, pos))
	}
	return v41SRRefPool(f.Ratio, f.Width, kv, score, f.NormWeight, f.Eps)
}

func v41SRFlattenRows(rows [][]float32) []float32 {
	var flat []float32
	for _, row := range rows {
		flat = append(flat, row...)
	}
	return flat
}

func v41SRCloseF32(a, b, tol float32) bool {
	d := a - b
	if d < 0 {
		d = -d
	}
	return d <= tol
}

func v41SRSameInt32(a, b []int32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func v41SRSameF32(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func v41SRMustParity(t *testing.T, label string, got, want []int32) {
	t.Helper()
	if !v41SRSameInt32(got, want) {
		t.Fatalf("%s: production rows %v, independent reference %v", label, got, want)
	}
}
