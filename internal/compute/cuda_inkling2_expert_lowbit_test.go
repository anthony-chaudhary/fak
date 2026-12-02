//go:build cuda && cgo

package compute

import (
	"math"
	"math/rand"
	"testing"
	"unsafe"
)

// ink2LowbitHostSitu is k_ink2_expert_iq's ink2_situ_val: the SITU activation of one
// gate/up pair in float64, rounded to float32 like the staged shared-memory value.
func ink2LowbitHostSitu(g, u float32, beta, lb float64) float32 {
	gf, uf := float64(g), float64(u)
	a := beta * math.Tanh(gf/beta) * (1 / (1 + math.Exp(-gf)))
	if lb > 0 {
		uf = lb * math.Tanh(uf/lb)
	}
	return float32(a * uf)
}

// The Ora Inkling-2-Mini routed experts are IQ2_XXS / IQ1_M stacks. The indexed decode
// kernel (direct and pointer-table), the grouped prefill/verify kernel, and the sorted
// verify path must each match a float64 host dot over DequantRawIQ of the same
// super-blocks; the pointer-table GEMV must equal the direct one bit for bit.
// fak-test:runtime integration est=3s lane=optin
func TestCUDAInk2ExpertLowbitIQMatchesHost(t *testing.T) {
	cb := cudaNVFP4OrSkip(t)
	const experts = 9
	for _, dt := range []Dtype{IQ2_XXS, IQ1_M} {
		for _, c := range []struct {
			rows, in, k, xs, sw int
		}{{1536, 1024, 8, 0, 0}, {1024, 1536, 8, 1536, 0}, {37, 512, 3, 512, 0}, {300, 768, 4, 1536, 768}} {
			r := rand.New(rand.NewSource(int64(c.rows*977 + c.in + int(dt))))
			seed := uint64(c.rows*131+c.in) ^ uint64(dt)
			raw := iqGEMVTestRawFor(dt, experts*c.rows, c.in, seed)
			stack := cb.Upload(NewRawIQ(cb, dt, []int{experts * c.rows, c.in}, raw), dt)
			xn := c.in
			if c.xs > 0 {
				xn = c.k * c.xs
			}
			x := make([]float32, xn)
			for i := range x {
				x[i] = float32(r.NormFloat64())
			}
			idv := r.Perm(experts)[:c.k]
			ids := make([]float32, c.k)
			for i, id := range idv {
				ids[i] = math.Float32frombits(uint32(id))
			}
			esc := make([]float32, experts)
			for i := range esc {
				esc[i] = 0.5 + r.Float32()
			}
			alloc := func(n int) Tensor {
				tt, err := cb.Ink2Alloc(n)
				if err != nil {
					t.Fatal(err)
				}
				return tt
			}
			dx, dids, des := alloc(xn), alloc(c.k), alloc(experts)
			for _, w := range []struct {
				dst Tensor
				src []float32
			}{{dx, x}, {dids, ids}, {des, esc}} {
				if err := cb.Ink2Write(Ink2At(w.dst, 0), w.src); err != nil {
					t.Fatal(err)
				}
			}
			var situ *Ink2Situ
			if c.sw > 0 {
				situ = &Ink2Situ{Width: c.sw, Beta: 2.5, LinearBeta: 7}
			}
			// act(s, i) is the staged activation of slot s, element i.
			act := func(s, i int) float64 {
				if situ == nil {
					return float64(x[s*c.xs+i])
				}
				if i >= c.sw {
					return 0
				}
				return float64(ink2LowbitHostSitu(x[s*c.xs+i], x[s*c.xs+c.sw+i], situ.Beta, situ.LinearBeta))
			}
			read := func(y Tensor, n int) []float32 {
				out, err := cb.Ink2Read(Ink2At(y, 0), n)
				if err != nil {
					t.Fatal(err)
				}
				return out
			}
			y := alloc(c.k * c.rows)
			ok, err := cb.Ink2ExpertMatVec(stack, c.rows, Ink2At(dids, 0), Ink2At(dx, 0), c.xs, Ink2At(y, 0), c.k, Ink2At(des, 0), situ)
			if err != nil || !ok {
				t.Fatalf("%s: Ink2ExpertMatVec ok=%v err=%v", dt, ok, err)
			}
			got := read(y, c.k*c.rows)

			// Pointer-table variant: one device pointer per expert into the same stack.
			bb, _ := RawIQBlockBytes(dt)
			expertBytes := c.rows * (c.in / 256) * bb
			table, err := cb.Ink2PtrTableAlloc(experts)
			if err != nil {
				t.Fatal(err)
			}
			base := cb.Ink2TensorBasePtr(stack)
			hostPtrs := make([]unsafe.Pointer, experts)
			for e := range hostPtrs {
				hostPtrs[e] = unsafe.Add(base, e*expertBytes)
			}
			if err := cb.Ink2PtrTableWrite(table, hostPtrs); err != nil {
				t.Fatal(err)
			}
			yp := alloc(c.k * c.rows)
			ok, err = cb.Ink2ExpertMatVecPtrs(stack, table, c.rows, Ink2At(dids, 0), Ink2At(dx, 0), c.xs, Ink2At(yp, 0), c.k, Ink2At(des, 0), situ)
			cb.Ink2PtrTableFree(table)
			if err != nil || !ok {
				t.Fatalf("%s: Ink2ExpertMatVecPtrs ok=%v err=%v", dt, ok, err)
			}
			for i, v := range read(yp, c.k*c.rows) {
				if math.Float32bits(v) != math.Float32bits(got[i]) {
					t.Fatalf("%s %dx%d: ptr-table y[%d] %v, direct %v", dt, c.rows, c.in, i, v, got[i])
				}
			}

			w := DequantRawIQ(dt, experts*c.rows, c.in, raw)
			for s, id := range idv {
				for o := 0; o < c.rows; o++ {
					var dot, mag float64
					for i, wv := range w[(id*c.rows+o)*c.in : (id*c.rows+o+1)*c.in] {
						p := float64(wv) * act(s, i)
						dot += p
						mag += math.Abs(p)
					}
					dot *= float64(esc[id])
					mag *= float64(esc[id])
					if g := float64(got[s*c.rows+o]); math.Abs(g-dot) > 2e-5*mag+1e-6 {
						t.Fatalf("%s %dx%d sw=%d slot %d row %d: device %v, host %v (|w||x| %v)", dt, c.rows, c.in, c.sw, s, o, g, dot, mag)
					}
				}
			}
		}
	}
}

// Batched prefill and speculative verify route every (token, expert) pair through
// Ink2PExpertGrouped (or Ink2PExpertSorted); for IQ2_XXS / IQ1_M both must match the
// float64 host reference so prefill and verify agree with decode.
// fak-test:runtime integration est=3s lane=optin
func TestCUDAInk2PExpertGroupedLowbitIQMatchesHost(t *testing.T) {
	cb := cudaNVFP4OrSkip(t)
	const nexp = 12
	for _, dt := range []Dtype{IQ2_XXS, IQ1_M} {
		for _, c := range []struct{ rows, in, tokens, k int }{{1536, 1024, 9, 4}, {1024, 1536, 33, 8}, {37, 512, 5, 3}} {
			r := rand.New(rand.NewSource(int64(c.rows*31 + c.tokens + int(dt))))
			raw := iqGEMVTestRawFor(dt, nexp*c.rows, c.in, uint64(c.rows*7+c.in)^uint64(dt)<<8)
			stack := cb.Upload(NewRawIQ(cb, dt, []int{nexp * c.rows, c.in}, raw), dt)
			npairs := c.tokens * c.k
			x := make([]float32, c.tokens*c.in)
			for i := range x {
				x[i] = float32(r.NormFloat64())
			}
			ids := make([]int, npairs)
			idf := make([]float32, npairs)
			for tok := 0; tok < c.tokens; tok++ {
				for j, e := range r.Perm(nexp)[:c.k] {
					ids[tok*c.k+j] = e
					idf[tok*c.k+j] = math.Float32frombits(uint32(e))
				}
			}
			esc := make([]float32, nexp)
			for i := range esc {
				esc[i] = 0.5 + r.Float32()
			}
			alloc := func(n int) Tensor {
				tt, err := cb.Ink2Alloc(n)
				if err != nil {
					t.Fatal(err)
				}
				return tt
			}
			dx, dids, des := alloc(len(x)), alloc(npairs), alloc(nexp)
			for _, wr := range []struct {
				dst Tensor
				src []float32
			}{{dx, x}, {dids, idf}, {des, esc}} {
				if err := cb.Ink2Write(Ink2At(wr.dst, 0), wr.src); err != nil {
					t.Fatal(err)
				}
			}
			w := DequantRawIQ(dt, nexp*c.rows, c.in, raw)
			check := func(path string, got []float32) {
				t.Helper()
				for p := 0; p < npairs; p++ {
					tok, e := p/c.k, ids[p]
					for o := 0; o < c.rows; o++ {
						var dot, mag float64
						for i, wv := range w[(e*c.rows+o)*c.in : (e*c.rows+o+1)*c.in] {
							pr := float64(wv) * float64(x[tok*c.in+i])
							dot += pr
							mag += math.Abs(pr)
						}
						dot *= float64(esc[e])
						mag *= float64(esc[e])
						if g := float64(got[p*c.rows+o]); math.Abs(g-dot) > 2e-5*mag+1e-6 || math.IsNaN(g) {
							t.Fatalf("%s %s %dx%d T=%d pair %d row %d: device %v, host %v (|w||x| %v)", dt, path, c.rows, c.in, c.tokens, p, o, g, dot, mag)
						}
					}
				}
			}
			nanY := func() Tensor {
				y := alloc(npairs * c.rows)
				nan := make([]float32, npairs*c.rows)
				for i := range nan {
					nan[i] = float32(math.NaN())
				}
				if err := cb.Ink2Write(Ink2At(y, 0), nan); err != nil {
					t.Fatal(err)
				}
				return y
			}
			read := func(y Tensor) []float32 {
				out, err := cb.Ink2Read(Ink2At(y, 0), npairs*c.rows)
				if err != nil {
					t.Fatal(err)
				}
				return out
			}
			// The MMQ v2 kernel has no IQ2_XXS/IQ1_M decode, so both arms must take the
			// float grouped kernel; the "iq" arm pins that the opt-out keeps it too.
			for _, old := range []string{"", "iq"} {
				t.Setenv("FAK_INKLING2_PREFILL_OLD", old)
				scratch := alloc(Ink2PGroupScratch(npairs, nexp))
				y := nanY()
				ok, err := cb.Ink2PExpertGrouped(stack, c.rows, nexp, Ink2At(dids, 0), Ink2At(dx, 0), c.k, c.in, Ink2At(y, 0), npairs, Ink2At(des, 0), Ink2At(scratch, 0), false)
				if err != nil || !ok {
					t.Fatalf("%s grouped: ok=%v err=%v", dt, ok, err)
				}
				check("grouped/old="+old, read(y))
			}
			scratch := alloc(Ink2PGroupScratch(npairs, nexp))
			sortIds, sortX, y := alloc(npairs), alloc(npairs*c.in), nanY()
			sortY := alloc(npairs * c.rows)
			ok, err := cb.Ink2PExpertSorted(stack, c.rows, nexp, Ink2At(dids, 0), Ink2At(dx, 0), c.k, c.in, Ink2At(y, 0), npairs,
				Ink2At(des, 0), Ink2At(scratch, 0), Ink2At(sortIds, 0), Ink2At(sortX, 0), Ink2At(sortY, 0))
			if err != nil || !ok {
				t.Fatalf("%s sorted: ok=%v err=%v", dt, ok, err)
			}
			check("sorted", read(y))
		}
	}
}
