//go:build cuda && cgo

package compute

import (
	"math"
	"testing"
)

// fak-test:runtime integration est=5s lane=optin
func TestCUDAInk2BAttendPackedBitwise(t *testing.T) {
	cb, ok := Pick("cuda").(*cudaBackend)
	if !ok {
		t.Fatal("CUDA backend is required")
	}
	defer ink2SelectAttendSplit(ink2SelectAttendSplit(true))
	defer ink2SelectAttendExact(ink2SelectAttendExact(true))
	for _, tc := range []struct {
		name             string
		lanes, rows, cap int
		split, tree      bool
	}{
		{"monolithic14", 2, 14, 31, false, true},
		{"serial28", 4, 28, 31, true, false},
		{"tree56", 8, 56, 31, true, true},
		{"ragged51", 8, 51, 29, true, false},
		{"tiled13", 2, 13, 16416, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ink2SelectAttendSplit(tc.split)
			flag := "0"
			if tc.tree {
				flag = "1"
			}
			t.Setenv("FAK_INKLING2_PACKED_ATTN_TREE", flag)
			checkInk2PackedAttention(t, cb, tc.lanes, tc.rows, tc.cap, !tc.tree)
		})
	}
}

func checkInk2PackedAttention(t *testing.T, cb *cudaBackend, lanes, queries, cap int, exact bool) {
	t.Helper()
	const heads, kvHeads, dim, relLen, extent, window = 6, 2, 128, 16, 19, 23
	p := Ink2AttnParams{Heads: heads, KVHeads: kvHeads, HeadDim: dim, RelLen: relLen, Scale: float32(1 / math.Sqrt(dim))}
	st := Ink2SeqStrides{Q: heads * dim, R: heads * relLen, Sinks: heads, KCache: cap * kvHeads * dim,
		VCache: cap * kvHeads * dim, Scores: 2 * heads * cap, Out: heads * dim, Meta: 2}
	allocate := func(n int) Ink2Ref {
		t.Helper()
		v, err := cb.Ink2Alloc(n)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { cb.Free(v) })
		return Ink2At(v, 0)
	}
	write := func(dest Ink2Ref, values []float32) {
		t.Helper()
		if err := cb.Ink2Write(dest, values); err != nil {
			t.Fatal(err)
		}
	}
	values := func(n, salt int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(((i+13)*(i%67+7)+i/59+salt)%211-105) / 113
		}
		return v
	}
	q, r, rWant := allocate(queries*st.Q), allocate(queries*st.R), allocate(queries*st.R)
	sinks, rel := allocate(queries*st.Sinks), allocate(extent*relLen)
	kc, vc := allocate(lanes*st.KCache), allocate(lanes*st.VCache)
	meta, scores, scoreWant := allocate(queries*st.Meta), allocate(queries*st.Scores), allocate(st.Scores)
	out, want := allocate(queries*st.Out), allocate(queries*st.Out)
	write(q, values(queries*st.Q, 11))
	rInputs := values(queries*st.R, 23)
	write(sinks, values(queries*st.Sinks, 31))
	write(rel, values(extent*relLen, 43))
	write(kc, values(lanes*st.KCache, 61))
	write(vc, values(lanes*st.VCache, 83))
	refAt := func(ref Ink2Ref, offset int) Ink2Ref { return Ink2At(ref.T, ref.Off+offset) }
	launch := func() error {
		return cb.Ink2BAttendPacked(q, r, sinks, rel, kc, vc, scores, out, meta, p, extent, window, cap, st, false, queries)
	}
	defer cb.Ink2GraphReset()
	for phase := 0; phase < 3; phase++ {
		metadata := make([]float32, queries*st.Meta)
		for row := 0; row < queries; row++ {
			lane := (row*5 + 1 + phase) % lanes
			pos := (row*17+phase*37)%(cap+13) + cap - 8
			if row%7 == 0 {
				pos = row%5 + phase
			}
			metadata[2*row] = math.Float32frombits(uint32(pos))
			metadata[2*row+1] = math.Float32frombits(uint32(lane))
		}
		write(meta, metadata)
		write(r, rInputs)
		write(rWant, rInputs)
		ink2SelectAttendExact(exact)
		for row := 0; row < queries; row++ {
			lane := int(math.Float32bits(metadata[2*row+1]))
			if err := cb.Ink2BAttend(refAt(q, row*st.Q), refAt(rWant, row*st.R), refAt(sinks, row*st.Sinks), rel,
				refAt(kc, lane*st.KCache), refAt(vc, lane*st.VCache), scoreWant, refAt(want, row*st.Out),
				refAt(meta, 2*row), p, extent, window, cap, Ink2SeqStrides{}, false, 1); err != nil {
				t.Fatal(err)
			}
		}
		// Change the ordinary selector before the packed call. The packed policy remains independent.
		ink2SelectAttendExact(!exact)
		if phase == 0 {
			if err := launch(); err != nil {
				t.Fatal(err)
			}
		} else {
			if phase == 1 {
				if err := cb.Ink2GraphBegin(); err != nil {
					t.Fatal(err)
				}
				launchErr := launch()
				if endErr := cb.Ink2GraphEnd(); launchErr != nil || endErr != nil {
					t.Fatalf("capture packed attention launch=%v end=%v", launchErr, endErr)
				}
			}
			if err := cb.Ink2GraphLaunch(); err != nil {
				t.Fatal(err)
			}
		}
		a, err := cb.Ink2Read(want, queries*st.Out)
		if err != nil {
			t.Fatal(err)
		}
		b, err := cb.Ink2Read(out, queries*st.Out)
		if err != nil || len(a) != queries*st.Out || len(b) != len(a) {
			t.Fatalf("read lengths %d/%d err=%v", len(a), len(b), err)
		}
		for i, value := range a {
			if math.IsNaN(float64(value)) || math.Float32bits(value) != math.Float32bits(b[i]) {
				t.Fatalf("phase=%d query=%d element=%d ordinary=%08x packed=%08x", phase, i/st.Out, i%st.Out,
					math.Float32bits(value), math.Float32bits(b[i]))
			}
		}
	}
}
