package model

import "os"

func qwen35PrefillDecayRead(st, kn, kvmem []float32, g float32, kHd, vHd int) bool {
	if kHd <= 0 || vHd <= 0 || kHd > int(^uint(0)>>1)/vHd ||
		len(st) != kHd*vHd || len(kn) < kHd || len(kvmem) != vHd {
		return false
	}
	clear(kvmem)
	for i := 0; i < kHd; i++ {
		ki := kn[i]
		base := i * vHd
		for d := 0; d < vHd; d++ {
			scaled := float32(st[base+d] * g)
			st[base+d] = scaled
			kvmem[d] = gdnFMA32(scaled, ki, kvmem[d])
		}
	}
	return true
}

func qwen35PrefillVectorizedStep(st, qn, kn, vh, core, kvmem, delta []float32, bt, g float32, token, rowWidth, head int) bool {
	const dim = 128 // exact shape supported by HasVectorizedDeltaNetFor
	if len(st) != dim*dim || len(qn) != dim || len(kn) != dim || len(vh) != dim ||
		len(kvmem) != dim || len(delta) != dim || token < 0 || head < 0 || rowWidth < dim {
		return false
	}
	rowStart, rowOK := checkedMulInt(token, rowWidth)
	headStart, headOK := checkedMulInt(head, dim)
	if !rowOK || !headOK || headStart > rowWidth-dim || len(core) < dim ||
		headStart > len(core)-dim || rowStart > len(core)-dim-headStart {
		return false
	}
	if os.Getenv("FAK_VECTORIZED_DELTANET") != "1" || !HasVectorizedDeltaNetFor(dim, dim) {
		return false
	}
	start := rowStart + headStart
	VectorizedHeadStep(st, qn, kn, vh, bt, g, core[start:start+dim:start+dim], kvmem, delta)
	return true
}
