package model

import (
	"math"
	"math/rand"
	"strings"
	"testing"
)

// v41SparseSinkContractHeadRef is the pre-optimization head contraction kept
// verbatim as an oracle: per-element finite checks in stage 3, original
// float32 operation order, and no scratch tail.
func v41SparseSinkContractHeadRef(o, q, sink []float32, idx []int32, opt V41SparseAttentionSinkOptions, rows v41SparseSinkRows, b, m, h, validCount int, terms []float32) error {
	negInf := float32(math.Inf(-1))
	qBase := ((b*opt.M+m)*opt.Heads + h) * opt.HeadDim
	idxBase := (b*opt.M + m) * opt.TopK
	maxScore := negInf
	if sink != nil {
		maxScore = sink[h]
	}
	for i := 0; i < validCount; i++ {
		row := int(idx[idxBase+i])
		if row < 0 {
			continue
		}
		values := rows.row(b, row, opt.N, opt.HeadDim)
		var dot float32
		for d := 0; d < opt.HeadDim; d++ {
			dot += float32(q[qBase+d] * values[d])
		}
		dot *= opt.Softmax
		if !finite32(dot) {
			return sparseSinkNonFinite(v41SinkStageScore, b, m, h, row, -1, dot)
		}
		terms[i] = dot
		if dot > maxScore {
			maxScore = dot
		}
	}
	if maxScore == negInf {
		return nil
	}
	var sum float32
	if sink != nil {
		sum = exp32(sink[h] - maxScore)
	}
	for i := 0; i < validCount; i++ {
		row := int(idx[idxBase+i])
		if row < 0 {
			continue
		}
		term := exp32(terms[i] - maxScore)
		if !finite32(term) {
			return sparseSinkNonFinite(v41SinkStageSoftmax, b, m, h, row, -1, term)
		}
		terms[i] = term
		sum += term
	}
	if !finite32(sum) {
		return sparseSinkNonFinite(v41SinkStageSoftmax, b, m, h, -1, -1, sum)
	}
	if sum == 0 {
		return nil
	}
	oBase := qBase
	for i := 0; i < validCount; i++ {
		row := int(idx[idxBase+i])
		if row < 0 {
			continue
		}
		values := rows.row(b, row, opt.N, opt.HeadDim)
		weight := terms[i] / sum
		if !finite32(weight) {
			return sparseSinkNonFinite(v41SinkStageValue, b, m, h, row, -1, weight)
		}
		for d := 0; d < opt.HeadDim; d++ {
			o[oBase+d] += float32(weight * values[d])
			if !finite32(o[oBase+d]) {
				return sparseSinkNonFinite(v41SinkStageValue, b, m, h, row, d, o[oBase+d])
			}
		}
	}
	return nil
}

// TestV41SparseSinkContractHeadMatchesReference drives the optimized head and
// the verbatim reference over randomized geometry, index masks, sinks and
// magnitudes that reach stage-3 overflow, and requires identical error text
// (stage, row, d, value) and bit-identical output. Pre-filled output exercises
// the replay's restore of the saved pre-stage state.
func TestV41SparseSinkContractHeadMatchesReference(t *testing.T) {
	rng := rand.New(rand.NewSource(20261129))
	stage3Errors, otherErrors, successes := 0, 0, 0
	for iter := 0; iter < 20000; iter++ {
		headDim := 1 + rng.Intn(8)
		topK := 1 + rng.Intn(6)
		n := 1 + rng.Intn(5)
		heads := 1 + rng.Intn(3)
		h := rng.Intn(heads)
		opt := V41SparseAttentionSinkOptions{B: 1, M: 1, Heads: heads, HeadDim: headDim, TopK: topK, N: n, Softmax: 1}
		mode := rng.Intn(3)
		q := make([]float32, heads*headDim)
		kv := make([]float32, n*headDim)
		idx := make([]int32, topK)
		for i := range q {
			q[i] = float32(rng.NormFloat64())
		}
		for i := range kv {
			kv[i] = float32(rng.NormFloat64())
		}
		switch mode {
		case 1:
			// Huge same-signed values with near-zero scores: normalized weights
			// sum to about one, so the accumulation can round past MaxFloat32.
			for i := range q {
				q[i] *= 1e-30
			}
			for i := range kv {
				kv[i] = math.MaxFloat32 * float32(1-rng.Float64()*1e-7)
				if rng.Intn(4) == 0 {
					kv[i] = -kv[i]
				}
			}
		case 2:
			// Inject a non-finite key element; it surfaces in a score or a value.
			kv[rng.Intn(len(kv))] = float32([]float64{math.NaN(), math.Inf(1), math.Inf(-1)}[rng.Intn(3)])
		}
		for i := range idx {
			idx[i] = int32(rng.Intn(n+1) - 1)
		}
		validCount := topK
		if rng.Intn(2) == 0 {
			validCount = rng.Intn(topK + 1)
		}
		var sink []float32
		if rng.Intn(2) == 0 {
			sink = make([]float32, heads)
			for i := range sink {
				sink[i] = float32(rng.NormFloat64())
			}
		}
		prefill := make([]float32, heads*headDim)
		for i := range prefill {
			prefill[i] = float32(rng.NormFloat64()) * 0.5
		}
		rows := v41SparseSinkRows{flat: kv}

		oRef := append([]float32(nil), prefill...)
		oNew := append([]float32(nil), prefill...)
		errRef := v41SparseSinkContractHeadRef(oRef, q, sink, idx, opt, rows, 0, 0, h, validCount, make([]float32, topK))
		errNew := v41SparseSinkContractHead(oNew, q, sink, idx, opt, rows, 0, 0, h, validCount, make([]float32, topK+headDim))

		if (errRef == nil) != (errNew == nil) {
			t.Fatalf("iter %d mode %d: error presence differs: ref=%v new=%v", iter, mode, errRef, errNew)
		}
		if errRef != nil {
			if errRef.Error() != errNew.Error() {
				t.Fatalf("iter %d mode %d: error differs:\nref=%v\nnew=%v", iter, mode, errRef, errNew)
			}
			if strings.Contains(errRef.Error(), string(v41SinkStageValue)) {
				stage3Errors++
			} else {
				otherErrors++
			}
			continue
		}
		successes++
		for i := range oRef {
			if math.Float32bits(oRef[i]) != math.Float32bits(oNew[i]) {
				t.Fatalf("iter %d mode %d: output[%d] differs: ref=%v new=%v", iter, mode, i, oRef[i], oNew[i])
			}
		}
	}
	if stage3Errors == 0 {
		t.Fatalf("no stage-3 overflow cases were exercised (other errors %d, successes %d)", otherErrors, successes)
	}
	t.Logf("stage-3 errors matched: %d, other errors matched: %d, successes matched: %d", stage3Errors, otherErrors, successes)
}

// TestV41SparseSinkFiniteBitTest pins the bit-test finite32 against the
// reference float compare over every exponent and sign with representative
// mantissas, plus the boundary values.
func TestV41SparseSinkFiniteBitTest(t *testing.T) {
	ref := func(v float32) bool {
		return !(v != v) && !(v > math.MaxFloat32 || v < -math.MaxFloat32)
	}
	check := func(bits uint32) {
		v := math.Float32frombits(bits)
		if finite32(v) != ref(v) {
			t.Fatalf("finite32 bits %#08x: got %v want %v", bits, finite32(v), ref(v))
		}
	}
	for exp := uint32(0); exp < 256; exp++ {
		for _, mant := range []uint32{0, 1, 0x400000, 0x7fffff, 0x123456} {
			for _, sign := range []uint32{0, 1 << 31} {
				check(sign | exp<<23 | mant)
			}
		}
	}
	for _, bits := range []uint32{0, 0x80000000, 0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000, 0x00000001} {
		check(bits)
	}
}

// BenchmarkV41SparseSinkContractHead times one head's contraction over a
// decode-shaped sparse index list (HeadDim 512, TopK 128, N 256) on the serial
// path. The output head is cleared per iteration so accumulation stays finite.
func BenchmarkV41SparseSinkContractHead(b *testing.B) {
	const headDim, topK, n = 512, 128, 256
	opt := V41SparseAttentionSinkOptions{B: 1, M: 1, Heads: 1, HeadDim: headDim, TopK: topK, N: n, Softmax: 0.0442}
	q := make([]float32, headDim)
	kv := make([]float32, n*headDim)
	for i := range q {
		q[i] = float32(i%17-8) * 0.031
	}
	for i := range kv {
		kv[i] = float32(i%23-11) * 0.019
	}
	idx := make([]int32, topK)
	for i := range idx {
		idx[i] = int32((i * 7) % n)
	}
	terms := make([]float32, topK+headDim)
	o := make([]float32, headDim)
	rows := v41SparseSinkRows{flat: kv}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		clear(o)
		if err := v41SparseSinkContractHead(o, q, nil, idx, opt, rows, 0, 0, 0, topK, terms); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkV41SparseSinkContractHeadRef is the paired baseline for the same
// workload on the verbatim pre-optimization head.
func BenchmarkV41SparseSinkContractHeadRef(b *testing.B) {
	const headDim, topK, n = 512, 128, 256
	opt := V41SparseAttentionSinkOptions{B: 1, M: 1, Heads: 1, HeadDim: headDim, TopK: topK, N: n, Softmax: 0.0442}
	q := make([]float32, headDim)
	kv := make([]float32, n*headDim)
	for i := range q {
		q[i] = float32(i%17-8) * 0.031
	}
	for i := range kv {
		kv[i] = float32(i%23-11) * 0.019
	}
	idx := make([]int32, topK)
	for i := range idx {
		idx[i] = int32((i * 7) % n)
	}
	terms := make([]float32, topK)
	o := make([]float32, headDim)
	rows := v41SparseSinkRows{flat: kv}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		clear(o)
		if err := v41SparseSinkContractHeadRef(o, q, nil, idx, opt, rows, 0, 0, 0, topK, terms); err != nil {
			b.Fatal(err)
		}
	}
}
