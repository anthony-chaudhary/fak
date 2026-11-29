//go:build cuda && cgo

package compute

import (
	"math"
	"testing"
)

func TestCUDAInk2DFlash2AttendMatchesHost(t *testing.T) {
	cb := cudaNVFP4OrSkip(t)
	const rows, heads, kvHeads, dim = 4, 8, 2, 128
	const kvWidth = kvHeads * dim
	for _, tc := range []struct {
		name                  string
		pos, capacity, window int
		mustDiffer            bool
	}{
		{name: "short_context", pos: 2, capacity: 9, window: 16},
		{name: "wrapped_context_ring", pos: 17, capacity: 7, window: 6, mustDiffer: true},
		{name: "per_query_right_shift", pos: 6, capacity: 12, window: 4, mustDiffer: true},
		{name: "one_token_window_keeps_all_block_keys", pos: 6, capacity: 12, window: 1, mustDiffer: true},
		{name: "unbounded_window_keeps_wrapped_context", pos: 17, capacity: 7},
	} {
		t.Run(tc.name, func(t *testing.T) {
			data := func(n, salt int) []float32 {
				out := make([]float32, n)
				for i := range out {
					out[i] = float32((i*11+salt)%37-18) / 32
				}
				return out
			}
			poison := func(n int) []float32 {
				out := make([]float32, n)
				for i := range out {
					out[i] = float32(math.NaN())
				}
				return out
			}
			q, kb, vb := data(rows*heads*dim, 1), data(rows*kvWidth, 7), data(rows*kvWidth, 13)
			kc, vc := poison(tc.capacity*kvWidth), poison(tc.capacity*kvWidth)
			for pos := max(0, tc.pos-tc.capacity); pos < tc.pos; pos++ {
				keys, vals := data(kvWidth, pos+2), data(kvWidth, 2*pos)
				for i := range vals {
					vals[i] += 0.25 * float32(pos+1)
				}
				off := (pos % tc.capacity) * kvWidth
				copy(kc[off:], keys)
				copy(vc[off:], vals)
			}
			put := func(host []float32) Ink2Ref {
				t.Helper()
				buf, err := cb.Ink2Alloc(len(host))
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { cb.Free(buf) })
				ref := Ink2At(buf, 0)
				if err := cb.Ink2Write(ref, host); err != nil {
					t.Fatal(err)
				}
				return ref
			}
			qRef, kbRef, vbRef, kcRef, vcRef := put(q), put(kb), put(vb), put(kc), put(vc)
			posRef := put([]float32{math.Float32frombits(uint32(tc.pos))})
			reference := func(dflash bool) []float32 {
				out := make([]float32, len(q))
				for row := range rows {
					first := max(0, tc.pos-tc.capacity)
					if tc.window > 0 {
						if dflash {
							first = max(first, tc.pos+row-(tc.window-1))
						} else {
							first = max(first, tc.pos-tc.window)
						}
					}
					for head := range heads {
						qoff := (row*heads + head) * dim
						koff := (head / (heads / kvHeads)) * dim
						var scores []float64
						var values [][]float32
						add := func(key, val []float32, off int) {
							sum := 0.0
							for i := range dim {
								sum += float64(q[qoff+i]) * float64(key[off+koff+i])
							}
							scores = append(scores, sum/math.Sqrt(dim))
							values = append(values, val[off+koff:off+koff+dim])
						}
						for pos := first; pos < tc.pos; pos++ {
							add(kc, vc, (pos%tc.capacity)*kvWidth)
						}
						for block := range rows {
							add(kb, vb, block*kvWidth)
						}
						maximum := math.Inf(-1)
						for _, score := range scores {
							maximum = max(maximum, score)
						}
						var acc [dim]float64
						total := 0.0
						for j, score := range scores {
							weight := math.Exp(score - maximum)
							total += weight
							for i, value := range values[j] {
								acc[i] += weight * float64(value)
							}
						}
						for i := range dim {
							out[qoff+i] = float32(acc[i] / total)
						}
					}
				}
				return out
			}
			dflashOut, dsparkOut := put(poison(len(q))), put(poison(len(q)))
			if err := cb.Ink2DFAttend(qRef, kbRef, vbRef, kcRef, vcRef, dflashOut, posRef,
				rows, heads, kvHeads, dim, tc.window, tc.capacity); err != nil {
				t.Fatal(err)
			}
			if err := cb.Ink2DAttend(qRef, kbRef, vbRef, kcRef, vcRef, dsparkOut, posRef,
				rows, heads, kvHeads, dim, tc.window, tc.capacity); err != nil {
				t.Fatal(err)
			}
			check := func(ref Ink2Ref, want []float32) {
				t.Helper()
				got, err := cb.Ink2Read(ref, len(q))
				if err != nil {
					t.Fatal(err)
				}
				for i := range want {
					limit := 3e-5 * (1 + math.Abs(float64(want[i])))
					if math.IsNaN(float64(got[i])) || math.Abs(float64(got[i])-float64(want[i])) > limit {
						t.Fatalf("attention element %d=%g want %g within %g", i, got[i], want[i], limit)
					}
				}
			}
			dflash, dspark := reference(true), reference(false)
			check(dflashOut, dflash)
			check(dsparkOut, dspark)
			if tc.mustDiffer {
				separation := 0.0
				for i := range dflash {
					separation = max(separation, math.Abs(float64(dflash[i])-float64(dspark[i])))
				}
				if separation < 0.01 {
					t.Fatalf("fixture does not distinguish the window contracts: max delta %g", separation)
				}
			}
		})
	}
}
