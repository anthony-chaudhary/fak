package compute

import "math"

type lseStateBase2 struct {
	Out []float32
	LSE float32
}

func isEmptyLSEState(s lseStateBase2) bool {
	return s.LSE == float32(math.Inf(-1)) || len(s.Out) == 0
}

func mergeTwoLSEStatesBase2(a, b lseStateBase2) lseStateBase2 {
	aEmpty := isEmptyLSEState(a)
	bEmpty := isEmptyLSEState(b)
	if aEmpty && bEmpty {
		n := len(a.Out)
		if len(b.Out) > n {
			n = len(b.Out)
		}
		return lseStateBase2{Out: make([]float32, n), LSE: float32(math.Inf(-1))}
	}
	if aEmpty {
		return lseStateBase2{Out: append([]float32(nil), b.Out...), LSE: b.LSE}
	}
	if bEmpty {
		return lseStateBase2{Out: append([]float32(nil), a.Out...), LSE: a.LSE}
	}
	m := max(a.LSE, b.LSE)
	wa := float32(math.Exp2(float64(a.LSE - m)))
	wb := float32(math.Exp2(float64(b.LSE - m)))
	sum := wa + wb
	lse := m + float32(math.Log2(float64(sum)))
	out := make([]float32, len(a.Out))
	for i := range out {
		out[i] = (a.Out[i]*wa + b.Out[i]*wb) / sum
	}
	return lseStateBase2{Out: out, LSE: lse}
}

func mergeNWayLSEStatesBase2(states []lseStateBase2) lseStateBase2 {
	n := 0
	outLen := 0
	for _, s := range states {
		if len(s.Out) > outLen {
			outLen = len(s.Out)
		}
		if !isEmptyLSEState(s) {
			n++
		}
	}
	if n == 0 {
		return lseStateBase2{Out: make([]float32, outLen), LSE: float32(math.Inf(-1))}
	}
	if n == 1 {
		for _, s := range states {
			if !isEmptyLSEState(s) {
				return lseStateBase2{Out: append([]float32(nil), s.Out...), LSE: s.LSE}
			}
		}
	}
	m := float32(math.Inf(-1))
	for _, s := range states {
		if !isEmptyLSEState(s) && s.LSE > m {
			m = s.LSE
		}
	}
	sum := float32(0)
	for _, s := range states {
		if !isEmptyLSEState(s) {
			sum += float32(math.Exp2(float64(s.LSE - m)))
		}
	}
	lse := m + float32(math.Log2(float64(sum)))
	out := make([]float32, outLen)
	for _, s := range states {
		if isEmptyLSEState(s) {
			continue
		}
		w := float32(math.Exp2(float64(s.LSE - m)))
		for i := range out {
			if i < len(s.Out) {
				out[i] += s.Out[i] * w
			}
		}
	}
	for i := range out {
		out[i] /= sum
	}
	return lseStateBase2{Out: out, LSE: lse}
}

func cascadePartialBase2(qh, k, v []float32, len int, kvHeads, headDim int, scale2 float32, kvh int) (out []float32, lse float32) {
	out = make([]float32, headDim)
	m := float32(math.Inf(-1))
	l := float32(0)
	acc := make([]float32, headDim)
	for p := 0; p < len; p++ {
		kOff := p*kvHeads*headDim + kvh*headDim
		vOff := p*kvHeads*headDim + kvh*headDim
		dot := float32(0)
		for i := 0; i < headDim; i++ {
			dot += qh[i] * k[kOff+i]
		}
		s := dot * scale2
		mNew := max(m, s)
		a := float32(math.Exp2(float64(m - mNew)))
		b := float32(math.Exp2(float64(s - mNew)))
		l = l*a + b
		for i := range acc {
			acc[i] = acc[i]*a + b*v[vOff+i]
		}
		m = mNew
	}
	if l == 0 {
		return make([]float32, headDim), float32(math.Inf(-1))
	}
	for i := range acc {
		acc[i] /= l
	}
	return acc, m + float32(math.Log2(float64(l)))
}

func cascadeDecodeReference(q, prefK, prefV []float32, prefLen int, sufK, sufV [][]float32, sufLens []int, heads, kvHeads, headDim int, scale float32) (out []float32, lse []float32) {
	n := len(sufLens)
	gqa := heads / kvHeads
	scale2 := scale * float32(math.Log2E)
	out = make([]float32, n*heads*headDim)
	lse = make([]float32, n*heads)
	for lane := 0; lane < n; lane++ {
		laneQ := q[lane*heads*headDim : (lane+1)*heads*headDim]
		sufLen := sufLens[lane]
		for h := 0; h < heads; h++ {
			kvh := h / gqa
			qh := laneQ[h*headDim : (h+1)*headDim]
			prefOut, prefLSE := cascadePartialBase2(qh, prefK, prefV, prefLen, kvHeads, headDim, scale2, kvh)
			sufOut, sufLSE := cascadePartialBase2(qh, sufK[lane], sufV[lane], sufLen, kvHeads, headDim, scale2, kvh)
			merged := mergeTwoLSEStatesBase2(lseStateBase2{Out: prefOut, LSE: prefLSE}, lseStateBase2{Out: sufOut, LSE: sufLSE})
			copy(out[(lane*heads+h)*headDim:(lane*heads+h+1)*headDim], merged.Out)
			lse[lane*heads+h] = merged.LSE
		}
	}
	return out, lse
}

func monolithicDecodeAttentionReference(q, prefK, prefV []float32, prefLen int, sufK, sufV [][]float32, sufLens []int, heads, kvHeads, headDim int, scale float32) (out []float32, lse []float32) {
	n := len(sufLens)
	gqa := heads / kvHeads
	out = make([]float32, n*heads*headDim)
	lse = make([]float32, n*heads)
	for lane := 0; lane < n; lane++ {
		laneQ := q[lane*heads*headDim : (lane+1)*heads*headDim]
		sufLen := sufLens[lane]
		for h := 0; h < heads; h++ {
			kvh := h / gqa
			qh := laneQ[h*headDim : (h+1)*headDim]
			m := float32(math.Inf(-1))
			l := float32(0)
			acc := make([]float32, headDim)
			for p := 0; p < prefLen; p++ {
				kOff := p*kvHeads*headDim + kvh*headDim
				vOff := p*kvHeads*headDim + kvh*headDim
				dot := float32(0)
				for i := 0; i < headDim; i++ {
					dot += qh[i] * prefK[kOff+i]
				}
				s := dot * scale
				mNew := max(m, s)
				a := float32(math.Exp(float64(m - mNew)))
				b := float32(math.Exp(float64(s - mNew)))
				l = l*a + b
				for i := range acc {
					acc[i] = acc[i]*a + b*prefV[vOff+i]
				}
				m = mNew
			}
			for p := 0; p < sufLen; p++ {
				kOff := p*kvHeads*headDim + kvh*headDim
				vOff := p*kvHeads*headDim + kvh*headDim
				dot := float32(0)
				for i := 0; i < headDim; i++ {
					dot += qh[i] * sufK[lane][kOff+i]
				}
				s := dot * scale
				mNew := max(m, s)
				a := float32(math.Exp(float64(m - mNew)))
				b := float32(math.Exp(float64(s - mNew)))
				l = l*a + b
				for i := range acc {
					acc[i] = acc[i]*a + b*sufV[lane][vOff+i]
				}
				m = mNew
			}
			if l == 0 {
				lse[lane*heads+h] = float32(math.Inf(-1))
				continue
			}
			for i := range acc {
				acc[i] /= l
			}
			copy(out[(lane*heads+h)*headDim:(lane*heads+h+1)*headDim], acc)
			lse[lane*heads+h] = m + float32(math.Log(float64(l)))
		}
	}
	return out, lse
}
