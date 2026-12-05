package model

import (
	"math"
	"math/rand"
	"testing"
)

const e4m3Max = 448.0

func encodeE4M3(x float32) byte {
	best := byte(0)
	bestErr := math.Inf(1)
	for c := 0; c < 256; c++ {
		b := byte(c)
		if b&0x7f == 0x7f {
			continue // 0x7f / 0xff are the sole NaN pattern in e4m3fn
		}
		v := float64(fp8E4M3ToF32(b))
		e := math.Abs(v - float64(x))
		if e < bestErr {
			bestErr = e
			best = b
		}
	}
	return best
}

func quantizeBlockScaleE4M3(O, I int, w []float32) ([]byte, []float32) {
	sO := (O + fp8BlockDim - 1) / fp8BlockDim
	sI := (I + fp8BlockDim - 1) / fp8BlockDim
	scaleInv := make([]float32, sO*sI)
	for bo := 0; bo < sO; bo++ {
		for bi := 0; bi < sI; bi++ {
			var amax float64
			for o := bo * fp8BlockDim; o < (bo+1)*fp8BlockDim && o < O; o++ {
				for i := bi * fp8BlockDim; i < (bi+1)*fp8BlockDim && i < I; i++ {
					if a := math.Abs(float64(w[o*I+i])); a > amax {
						amax = a
					}
				}
			}
			scaleInv[bo*sI+bi] = float32(amax / e4m3Max)
		}
	}
	out := make([]byte, O*I)
	for o := 0; o < O; o++ {
		for i := 0; i < I; i++ {
			s := scaleInv[(o/fp8BlockDim)*sI+i/fp8BlockDim]
			if s == 0 {
				out[o*I+i] = 0
				continue
			}
			out[o*I+i] = encodeE4M3(w[o*I+i] / s)
		}
	}
	return out, scaleInv
}

func gemvF32(O, I int, w, x []float32) []float32 {
	y := make([]float32, O)
	for o := 0; o < O; o++ {
		var acc float64
		for i := 0; i < I; i++ {
			acc += float64(w[o*I+i]) * float64(x[i])
		}
		y[o] = float32(acc)
	}
	return y
}

func TestFP8BlockScaleMoEDecodeParity(t *testing.T) {
	const O, I = 200, 300
	const experts = 2
	rng := rand.New(rand.NewSource(0x4209))

	x := make([]float32, I)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	gates := []float32{0.7, 0.3} // fixed top-2 router mix

	refMix := make([]float32, O)
	fp8Mix := make([]float32, O)
	for e := 0; e < experts; e++ {
		w := make([]float32, O*I)
		for i := range w {
			w[i] = float32(rng.NormFloat64())
		}
		yRef := gemvF32(O, I, w, x)
		qBytes, scaleInv := quantizeBlockScaleE4M3(O, I, w)
		wDeq, err := decodeFP8BlockScale("expert", O, I, qBytes, scaleInv)
		if err != nil {
			t.Fatalf("decodeFP8BlockScale expert %d: %v", e, err)
		}
		yFP8 := gemvF32(O, I, wDeq, x)
		for o := 0; o < O; o++ {
			refMix[o] += gates[e] * yRef[o]
			fp8Mix[o] += gates[e] * yFP8[o]
		}
	}

	var dot, nRef, nFP8, dNum, dDen float64
	for o := 0; o < O; o++ {
		r, f := float64(refMix[o]), float64(fp8Mix[o])
		dot += r * f
		nRef += r * r
		nFP8 += f * f
		d := r - f
		dNum += d * d
		dDen += r * r
	}
	cosine := dot / (math.Sqrt(nRef) * math.Sqrt(nFP8))
	relL2 := math.Sqrt(dNum / dDen)
	t.Logf("FP8 MoE decode parity: cosine=%.6f relL2=%.6f", cosine, relL2)

	const minCosine = 0.995
	const maxRelL2 = 0.08
	if cosine < minCosine {
		t.Errorf("cosine %.6f < %.3f — FP8 decode drifted from the f32 reference direction", cosine, minCosine)
	}
	if relL2 > maxRelL2 {
		t.Errorf("relL2 %.6f > %.3f — FP8 decode exceeded the documented FP8 tolerance band", relL2, maxRelL2)
	}
}
