package model

import (
	"math"
	"testing"
)

func v41SinkOracle(q, kv, sink []float32, idx []int32, b, m, heads, headDim, topk, n int, scale float32) []float32 {
	o := make([]float32, b*m*heads*headDim)
	for bi := 0; bi < b; bi++ {
		for mi := 0; mi < m; mi++ {
			idxBase := (bi*m + mi) * topk
			for h := 0; h < heads; h++ {
				qBase := ((bi*m+mi)*heads + h) * headDim
				dots := make([]float64, topk)
				valid := make([]bool, topk)
				best := math.Inf(-1)
				if sink != nil {
					best = float64(sink[h])
				}
				for i := 0; i < topk; i++ {
					row := int(idx[idxBase+i])
					if row < 0 {
						continue
					}
					valid[i] = true
					kvBase := (bi*n + row) * headDim
					var dot float64
					for d := 0; d < headDim; d++ {
						dot += float64(q[qBase+d]) * float64(kv[kvBase+d])
					}
					dots[i] = dot * float64(scale)
					if dots[i] > best {
						best = dots[i]
					}
				}
				if math.IsInf(best, -1) {
					continue
				}
				var sum float64
				if sink != nil {
					sum += math.Exp(float64(sink[h]) - best)
				}
				for i := 0; i < topk; i++ {
					if valid[i] {
						sum += math.Exp(dots[i] - best)
					}
				}
				if sum == 0 {
					continue
				}
				for i := 0; i < topk; i++ {
					if !valid[i] {
						continue
					}
					row := int(idx[idxBase+i])
					kvBase := (bi*n + row) * headDim
					w := math.Exp(dots[i]-best) / sum
					for d := 0; d < headDim; d++ {
						o[qBase+d] += float32(w * float64(kv[kvBase+d]))
					}
				}
			}
		}
	}
	return o
}

func v41SinkClose(t *testing.T, name string, got, want []float32, tol float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length %d want %d", name, len(got), len(want))
	}
	for i := range got {
		if math.Abs(float64(got[i]-want[i])) > float64(tol) {
			t.Fatalf("%s: element %d got %g want %g (tol %g)", name, i, got[i], want[i], tol)
		}
	}
}

func TestV41SparseAttentionSinkOracle(t *testing.T) {
	const b, m, heads, headDim, topk, n = 1, 2, 2, 4, 3, 2
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	q := []float32{
		1, 0, 0.5, -0.25, // pos 0 head 0
		0, 1, -0.5, 0.75, // pos 0 head 1
		-1, 0.25, 0, 0.5, // pos 1 head 0
		0.5, 0, -1, 0.25, // pos 1 head 1
	}
	kv := []float32{
		1, 0, 0, 0, // row 0
		0, 1, 0, 0, // row 1
	}
	idx := []int32{
		0, 1, -1, // pos 0: row 0, row 1, invalid
		1, -1, -1, // pos 1: row 1 only
	}
	sink := []float32{0.5, -0.25}

	want := v41SinkOracle(q, kv, sink, idx, b, m, heads, headDim, topk, n, scale)
	got, err := V41SparseAttentionSink(q, kv, sink, idx, V41SparseAttentionSinkOptions{
		B: b, M: m, Heads: heads, HeadDim: headDim, TopK: topk, N: n, Softmax: scale,
	})
	if err != nil {
		t.Fatal(err)
	}
	v41SinkClose(t, "sink oracle", got, want, 1e-5)

	noSink, err := V41SparseAttentionSink(q, kv, nil, idx, V41SparseAttentionSinkOptions{
		B: b, M: m, Heads: heads, HeadDim: headDim, TopK: topk, N: n, Softmax: scale,
	})
	if err != nil {
		t.Fatal(err)
	}
	differed := false
	for i := range noSink {
		if math.Abs(float64(noSink[i]-want[i])) > 1e-4 {
			differed = true
		}
	}
	if !differed {
		t.Fatal("sink did not change the denominator")
	}
}

// fak-test:runtime fast est=1ms lane=default
func TestV41SparseAttentionSinkHighMagnitudeScore(t *testing.T) {
	const headDim = 512
	q := make([]float32, headDim)
	kv := make([]float32, headDim)
	for i := range q {
		q[i] = 3.2e19
		kv[i] = 1
	}
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	score := float64(q[0]) * float64(headDim) * float64(scale)
	if math.IsNaN(score) || math.IsInf(score, 0) || math.Exp(-score) != 0 {
		t.Fatalf("fixture requires a finite score with zero sink contribution: %g", score)
	}

	wantBits := math.Float32bits(1)
	matchesKV := func(v float32) bool {
		return !math.IsNaN(float64(v)) && !math.IsInf(float64(v), 0) && math.Float32bits(v) == wantBits
	}
	for _, invalid := range []float32{float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1)), 0} {
		if matchesKV(invalid) {
			t.Fatalf("invalid output %g matched the analytic KV value", invalid)
		}
	}

	for _, tc := range []struct {
		name string
		sink []float32
	}{
		{name: "nil_sink"},
		{name: "zero_sink", sink: []float32{0}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := V41SparseAttentionSink(q, kv, tc.sink, []int32{0}, V41SparseAttentionSinkOptions{
				B: 1, M: 1, Heads: 1, HeadDim: headDim, TopK: 1, N: 1, Softmax: scale,
			})
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != headDim {
				t.Fatalf("output length %d want %d", len(got), headDim)
			}
			for i, v := range got {
				if !matchesKV(v) {
					t.Fatalf("element %d got %g (bits %#08x), want finite KV 1 (bits %#08x)", i, v, math.Float32bits(v), wantBits)
				}
			}
		})
	}
}

func TestV41SparseAttentionSinkIgnoresInvalidRows(t *testing.T) {
	const b, m, heads, headDim, topk, n = 1, 1, 1, 2, 3, 2
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	q := []float32{1, 2}
	kv := []float32{1, 0, 0, 1}
	base := []int32{0, -1, -1}
	moved := []int32{-1, 0, -1}

	opt := V41SparseAttentionSinkOptions{B: b, M: m, Heads: heads, HeadDim: headDim, TopK: topk, N: n, Softmax: scale}
	a, err := V41SparseAttentionSink(q, kv, nil, base, opt)
	if err != nil {
		t.Fatal(err)
	}
	bb, err := V41SparseAttentionSink(q, kv, nil, moved, opt)
	if err != nil {
		t.Fatal(err)
	}
	v41SinkClose(t, "invalid slot relocation", bb, a, 1e-6)

	empty, err := V41SparseAttentionSink(q, kv, nil, []int32{-1, -1, -1}, opt)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range empty {
		if v != 0 {
			t.Fatalf("all-invalid row produced non-zero output at %d: %g", i, v)
		}
	}

	if _, err := V41SparseAttentionSink(q, kv, nil, []int32{0, -1, int32(n)}, opt); err == nil {
		t.Fatal("out-of-range index was not refused")
	}
}

func TestV41SparseAttentionInverseRotationRestoresBasis(t *testing.T) {
	const b, m, heads, headDim, topk, n, rd = 1, 1, 2, 4, 1, 1, 2
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	q := []float32{1, 0, 0, 0, 0, 1, 0, 0}
	kv := []float32{1, 2, 3, 4}
	idx := []int32{0}

	forward := func(ropeDim int, fixed []float32) error {
		for i := 0; i < ropeDim; i += 2 {
			a, bb := fixed[i], fixed[i+1]
			fixed[i] = a*0 - bb*1
			fixed[i+1] = a*1 + bb*0
		}
		return nil
	}
	inverse := func(ropeDim int, fixed []float32) error {
		for i := 0; i < ropeDim; i += 2 {
			a, bb := fixed[i], fixed[i+1]
			fixed[i] = a*0 + bb*1
			fixed[i+1] = a*-1 + bb*0
		}
		return nil
	}

	plain, err := V41SparseAttentionSink(q, kv, nil, idx, V41SparseAttentionSinkOptions{
		B: b, M: m, Heads: heads, HeadDim: headDim, TopK: topk, N: n, Softmax: scale,
	})
	if err != nil {
		t.Fatal(err)
	}
	rotated := append([]float32(nil), plain...)
	for h := 0; h < heads; h++ {
		if err := forward(rd, rotated[h*headDim+headDim-rd:h*headDim+headDim]); err != nil {
			t.Fatal(err)
		}
	}
	restored, err := V41SparseAttentionSink([]float32{
		rotated[0], rotated[1], rotated[2], rotated[3],
		rotated[4], rotated[5], rotated[6], rotated[7],
	}, kv, nil, idx, V41SparseAttentionSinkOptions{
		B: b, M: m, Heads: heads, HeadDim: headDim, TopK: topk, N: n, Softmax: scale,
		Inverse: inverse, RopeDim: rd,
	})
	if err != nil {
		t.Fatal(err)
	}
	want := v41SinkOracle(q, kv, nil, idx, b, m, heads, headDim, topk, n, scale)
	for h := 0; h < heads; h++ {
		if err := inverse(rd, want[h*headDim+headDim-rd:h*headDim+headDim]); err != nil {
			t.Fatal(err)
		}
	}
	v41SinkClose(t, "inverse rotation", restored, want, 1e-5)

	if _, err := V41SparseAttentionSink(q, kv, nil, idx, V41SparseAttentionSinkOptions{
		B: b, M: m, Heads: heads, HeadDim: headDim, TopK: topk, N: n, Softmax: scale,
		Inverse: inverse, RopeDim: rd + 1,
	}); err == nil {
		t.Fatal("odd rope dim was not refused")
	}
}

func TestV41GroupedOutputProjectionOrder(t *testing.T) {
	const b, m, heads, headDim, groups, rank, dim = 1, 2, 4, 2, 2, 3, 5
	headsPerGroup := heads / groups
	aRow := headsPerGroup * headDim

	o := make([]float32, b*m*heads*headDim)
	for i := range o {
		o[i] = float32((i%7)-3) * 0.25
	}
	woA := make([]float32, groups*rank*aRow)
	for i := range woA {
		woA[i] = float32((i%5)-2) * 0.2
	}
	woB := make([]float32, dim*groups*rank)
	for i := range woB {
		woB[i] = float32((i%4)-1) * 0.5
	}

	got, err := V41GroupedOutputProjection(o, woA, woB, b, m, heads, headDim, groups, rank, dim)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != b*m*dim {
		t.Fatalf("output length %d want %d", len(got), b*m*dim)
	}

	want := make([]float32, b*m*dim)
	for pos := 0; pos < b*m; pos++ {
		joined := make([]float64, groups*rank)
		for g := 0; g < groups; g++ {
			for r := 0; r < rank; r++ {
				var acc float64
				for k := 0; k < aRow; k++ {
					acc += float64(o[pos*heads*headDim+g*aRow+k]) * float64(woA[(g*rank+r)*aRow+k])
				}
				joined[g*rank+r] = acc
			}
		}
		for d := 0; d < dim; d++ {
			var acc float64
			for k := 0; k < groups*rank; k++ {
				acc += float64(woB[d*groups*rank+k]) * joined[k]
			}
			want[pos*dim+d] = float32(acc)
		}
	}
	v41SinkClose(t, "grouped projection", got, want, 1e-5)

	reversed := make([]float32, b*m*dim)
	for pos := 0; pos < b*m; pos++ {
		for d := 0; d < dim; d++ {
			var acc float32
			for k := 0; k < heads*headDim; k++ {
				acc += o[pos*heads*headDim+k] * 0.01
			}
			reversed[pos*dim+d] = acc
		}
	}
	same := true
	for i := range reversed {
		if math.Abs(float64(reversed[i]-got[i])) > 1e-6 {
			same = false
		}
	}
	if same {
		t.Fatal("projection order is not distinguishable")
	}

	if _, err := V41GroupedOutputProjection(o, woA, woB, b, m, heads, headDim, groups, rank, dim+1); err == nil {
		t.Fatal("wrong wo_b length was not refused")
	}
	if _, err := V41GroupedOutputProjection(o, woA, woB, b, m, heads, headDim, 3, rank, dim); err == nil {
		t.Fatal("indivisible groups were not refused")
	}
}

func v41PaddedSinkOracle(q, kv []float32, idx []int32, topkLength []int32, b, m, heads, headDim, topk, n int, scale float32) []float32 {
	o := make([]float32, b*m*heads*headDim)
	for bi := 0; bi < b; bi++ {
		for mi := 0; mi < m; mi++ {
			idxBase := (bi*m + mi) * topk
			valid := int(topk)
			if topkLength != nil {
				valid = int(topkLength[bi*m+mi])
			}
			for h := 0; h < heads; h++ {
				qBase := ((bi*m+mi)*heads + h) * headDim
				dots := make([]float64, topk)
				ok := make([]bool, topk)
				best := math.Inf(-1)
				for i := 0; i < valid; i++ {
					row := int(idx[idxBase+i])
					if row < 0 {
						continue
					}
					ok[i] = true
					kvBase := (bi*n + row) * headDim
					var dot float64
					for d := 0; d < headDim; d++ {
						dot += float64(q[qBase+d]) * float64(kv[kvBase+d])
					}
					dots[i] = dot * float64(scale)
					if dots[i] > best {
						best = dots[i]
					}
				}
				if math.IsInf(best, -1) {
					continue
				}
				var sum float64
				for i := 0; i < topk; i++ {
					if ok[i] {
						sum += math.Exp(dots[i] - best)
					}
				}
				if sum == 0 {
					continue
				}
				for i := 0; i < topk; i++ {
					if !ok[i] {
						continue
					}
					row := int(idx[idxBase+i])
					kvBase := (bi*n + row) * headDim
					w := math.Exp(dots[i]-best) / sum
					for d := 0; d < headDim; d++ {
						o[qBase+d] += float32(w * float64(kv[kvBase+d]))
					}
				}
			}
		}
	}
	return o
}

func TestV41SparseAttentionSinkTopKLengthPadding(t *testing.T) {
	const b, m, heads, headDim, topk, n = 1, 2, 2, 4, 4, 3
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	q := []float32{
		1, 0, 0.5, -0.25, // pos 0 head 0
		0, 1, -0.5, 0.75, // pos 0 head 1
		-1, 0.25, 0, 0.5, // pos 1 head 0
		0.5, 0, -1, 0.25, // pos 1 head 1
	}
	kv := []float32{
		1, 0, 0, 0, // row 0
		0, 1, 0, 0, // row 1
		0, 0, 1, 0, // row 2
	}
	idx := []int32{
		0, 1, 2, 0,
		1, 2, -1, 2,
	}
	topkLength := []int32{2, 3}

	want := v41PaddedSinkOracle(q, kv, idx, topkLength, b, m, heads, headDim, topk, n, scale)
	got, err := V41SparseAttentionSink(q, kv, nil, idx, V41SparseAttentionSinkOptions{
		B: b, M: m, Heads: heads, HeadDim: headDim, TopK: topk, N: n, Softmax: scale,
		TopKLength: topkLength,
	})
	if err != nil {
		t.Fatal(err)
	}
	v41SinkClose(t, "topk_length padding", got, want, 1e-5)

	garbage := append([]int32(nil), idx...)
	garbage[2], garbage[3] = 2, 1 // pos 0 padding slots
	garbage[7] = 0                // pos 1 padding slot
	garbageOut, err := V41SparseAttentionSink(q, kv, nil, garbage, V41SparseAttentionSinkOptions{
		B: b, M: m, Heads: heads, HeadDim: headDim, TopK: topk, N: n, Softmax: scale,
		TopKLength: topkLength,
	})
	if err != nil {
		t.Fatal(err)
	}
	v41SinkClose(t, "padding relocation invariant", garbageOut, want, 1e-6)

	unmasked, err := V41SparseAttentionSink(q, kv, nil, idx, V41SparseAttentionSinkOptions{
		B: b, M: m, Heads: heads, HeadDim: headDim, TopK: topk, N: n, Softmax: scale,
	})
	if err != nil {
		t.Fatal(err)
	}
	differed := false
	for i := range unmasked {
		if math.Abs(float64(unmasked[i]-want[i])) > 1e-4 {
			differed = true
		}
	}
	if !differed {
		t.Fatal("topk_length padding was a no-op; the fixture does not exercise it")
	}

	zero, err := V41SparseAttentionSink(q, kv, nil, []int32{0, 1, 2, 0, 1, 2, -1, 2}, V41SparseAttentionSinkOptions{
		B: b, M: m, Heads: heads, HeadDim: headDim, TopK: topk, N: n, Softmax: scale,
		TopKLength: []int32{0, 3},
	})
	if err != nil {
		t.Fatal(err)
	}
	for h := 0; h < heads; h++ {
		for d := 0; d < headDim; d++ {
			if zero[h*headDim+d] != 0 {
				t.Fatalf("fully padded row produced non-zero output at head %d dim %d: %g", h, d, zero[h*headDim+d])
			}
		}
	}

	if _, err := V41SparseAttentionSink(q, kv, nil, idx, V41SparseAttentionSinkOptions{
		B: b, M: m, Heads: heads, HeadDim: headDim, TopK: topk, N: n, Softmax: scale,
		TopKLength: []int32{2},
	}); err == nil {
		t.Fatal("short topk length vector was not refused")
	}
	if _, err := V41SparseAttentionSink(q, kv, nil, idx, V41SparseAttentionSinkOptions{
		B: b, M: m, Heads: heads, HeadDim: headDim, TopK: topk, N: n, Softmax: scale,
		TopKLength: []int32{2, topk + 1},
	}); err == nil {
		t.Fatal("over-long topk length was not refused")
	}
	if _, err := V41SparseAttentionSink(q, kv, nil, idx, V41SparseAttentionSinkOptions{
		B: b, M: m, Heads: heads, HeadDim: headDim, TopK: topk, N: n, Softmax: scale,
		TopKLength: []int32{-1, 2},
	}); err == nil {
		t.Fatal("negative topk length was not refused")
	}
}

func TestV41SparseAttentionSinkRefusesMalformedInput(t *testing.T) {
	base := V41SparseAttentionSinkOptions{B: 1, M: 1, Heads: 1, HeadDim: 2, TopK: 1, N: 1, Softmax: 0.5}
	okQ := []float32{1, 1}
	okKV := []float32{1, 1}
	okIdx := []int32{0}

	bad := base
	bad.Softmax = 0
	if _, err := V41SparseAttentionSink(okQ, okKV, nil, okIdx, bad); err == nil {
		t.Fatal("zero softmax scale was not refused")
	}
	bad = base
	bad.HeadDim = 0
	if _, err := V41SparseAttentionSink(okQ, okKV, nil, okIdx, bad); err == nil {
		t.Fatal("zero head dim was not refused")
	}
	nan := []float32{1, float32(math.NaN())}
	if _, err := V41SparseAttentionSink(nan, okKV, nil, okIdx, base); err == nil {
		t.Fatal("non-finite query was not refused")
	}
	if _, err := V41SparseAttentionSink(okQ, okKV, nil, []int32{-2}, base); err == nil {
		t.Fatal("index below -1 was not refused")
	}
	if _, err := V41SparseAttentionSink(okQ, okKV, []float32{1, 2}, okIdx, base); err == nil {
		t.Fatal("wrong sink length was not refused")
	}
	if _, err := V41GroupedOutputProjection([]float32{1}, nil, nil, 1, 1, 1, 1, 1, 1, 1); err == nil {
		t.Fatal("short wo_a was not refused")
	}
}
