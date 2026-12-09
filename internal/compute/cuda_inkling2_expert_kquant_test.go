//go:build cuda && cgo

package compute

import (
	"math"
	"math/rand"
	"testing"
	"unsafe"
)

func ink2KQuantBlockBytes(dt Dtype) int {
	switch dt {
	case Q2_K:
		return q2kSuperBlock
	case Q4_K:
		return q4kSuperBlock
	case Q5_K:
		return 176
	case Q6_K:
		return 210
	default:
		panic("unexpected k-quant dtype")
	}
}

func ink2KQuantRaw(dt Dtype, totalRows, in int, seed int64) []byte {
	r := rand.New(rand.NewSource(seed))
	sb := ink2KQuantBlockBytes(dt)
	nsb := in / 256
	raw := make([]byte, totalRows*nsb*sb)
	r.Read(raw)
	for b := 0; b < totalRows*nsb; b++ {
		blk := raw[b*sb : (b+1)*sb]
		switch dt {
		case Q4_K, Q5_K:
			blk[0], blk[1] = 0x00, 0x38
			blk[2], blk[3] = 0x00, 0x34
		case Q6_K:
			blk[208], blk[209] = 0x00, 0x38
		case Q2_K:
			blk[80], blk[81] = 0x00, 0x38
			blk[82], blk[83] = 0x00, 0x34
		}
	}
	return raw
}

func ink2KQuantDequant(dt Dtype, totalRows, in int, raw []byte) []float32 {
	sb := ink2KQuantBlockBytes(dt)
	nsb := in / 256
	out := make([]float32, totalRows*in)
	for o := 0; o < totalRows; o++ {
		for b := 0; b < nsb; b++ {
			blk := raw[(o*nsb+b)*sb : (o*nsb+b+1)*sb]
			dst := out[o*in+b*256 : o*in+(b+1)*256]
			switch dt {
			case Q4_K:
				q4kDequantBlock(dst, blk)
			case Q5_K:
				dequantQ5K(dst, blk)
			case Q6_K:
				dequantQ6K(dst, blk)
			case Q2_K:
				q2kDequantSuperBlock(dst, blk)
			}
		}
	}
	return out
}

func ink2KQuantHostTensor(cb Backend, dt Dtype, shape []int, raw []byte) Tensor {
	switch dt {
	case Q2_K:
		return NewQ2K(cb, shape, raw)
	case Q4_K:
		return NewQ4K(cb, shape, raw)
	case Q5_K:
		return NewQ5K(cb, shape, raw)
	case Q6_K:
		return NewQ6K(cb, shape, raw)
	default:
		panic("unexpected k-quant dtype")
	}
}

// fak-test:runtime integration est=4s lane=optin
func TestCUDAInk2ExpertKQuantAndQ8MatchesHost(t *testing.T) {
	cb := cudaNVFP4OrSkip(t)
	const experts = 8
	for _, dt := range []Dtype{Q4_K, Q5_K, Q6_K, Q2_K} {
		for _, c := range []struct {
			rows, in, tokens, k int
		}{{128, 512, 5, 4}, {37, 256, 3, 2}} {
			r := rand.New(rand.NewSource(int64(c.rows*977 + c.in + int(dt))))
			raw := ink2KQuantRaw(dt, experts*c.rows, c.in, int64(c.rows*131+c.in)+int64(dt))
			stack := cb.Upload(ink2KQuantHostTensor(cb, dt, []int{experts * c.rows, c.in}, raw), dt)
			defer cb.Free(stack)
			w := ink2KQuantDequant(dt, experts*c.rows, c.in, raw)

			npairs := c.tokens * c.k
			x := make([]float32, c.tokens*c.in)
			for i := range x {
				x[i] = float32(r.NormFloat64())
			}
			ids := make([]int, npairs)
			idf := make([]float32, npairs)
			for tok := 0; tok < c.tokens; tok++ {
				for j, e := range r.Perm(experts)[:c.k] {
					ids[tok*c.k+j] = e
					idf[tok*c.k+j] = math.Float32frombits(uint32(e))
				}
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
				t.Cleanup(func() { cb.Free(tt) })
				return tt
			}
			dx, dids, des := alloc(len(x)), alloc(npairs), alloc(experts)
			for _, wr := range []struct {
				dst Tensor
				src []float32
			}{{dx, x}, {dids, idf}, {des, esc}} {
				if err := cb.Ink2Write(Ink2At(wr.dst, 0), wr.src); err != nil {
					t.Fatal(err)
				}
			}

			yDec := alloc(c.k * c.rows)
			ok, err := cb.Ink2ExpertMatVec(stack, c.rows, Ink2At(dids, 0), Ink2At(dx, 0), 0, Ink2At(yDec, 0), c.k, Ink2At(des, 0), nil)
			if err != nil || !ok {
				t.Fatalf("%s decode: ok=%v err=%v", dt, ok, err)
			}
			gotDec, err := cb.Ink2Read(Ink2At(yDec, 0), c.k*c.rows)
			if err != nil {
				t.Fatal(err)
			}

			sb := ink2KQuantBlockBytes(dt)
			expertBytes := c.rows * (c.in / 256) * sb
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
				cb.Ink2PtrTableFree(table)
				t.Fatal(err)
			}
			yPtr := alloc(c.k * c.rows)
			ok, err = cb.Ink2ExpertMatVecPtrs(stack, table, c.rows, Ink2At(dids, 0), Ink2At(dx, 0), 0, Ink2At(yPtr, 0), c.k, Ink2At(des, 0), nil)
			cb.Ink2PtrTableFree(table)
			if err != nil || !ok {
				t.Fatalf("%s ptrs: ok=%v err=%v", dt, ok, err)
			}
			gotPtr, err := cb.Ink2Read(Ink2At(yPtr, 0), c.k*c.rows)
			if err != nil {
				t.Fatal(err)
			}
			for i := range gotDec {
				if math.Abs(float64(gotPtr[i]-gotDec[i])) > 1e-6 {
					t.Fatalf("%s ptrs mismatch at %d: %v vs %v", dt, i, gotPtr[i], gotDec[i])
				}
			}

			scr := alloc(Ink2PGroupScratch(npairs, experts))
			yGrp := alloc(npairs * c.rows)
			ok, err = cb.Ink2PExpertGrouped(stack, c.rows, experts, Ink2At(dids, 0), Ink2At(dx, 0), c.k, c.in, Ink2At(yGrp, 0), npairs, Ink2At(des, 0), Ink2At(scr, 0), false)
			if err != nil || !ok {
				t.Fatalf("%s grouped: ok=%v err=%v", dt, ok, err)
			}
			gotGrp, err := cb.Ink2Read(Ink2At(yGrp, 0), npairs*c.rows)
			if err != nil {
				t.Fatal(err)
			}

			sortIds, sortX, sortY := alloc(npairs), alloc(npairs*c.in), alloc(npairs*c.rows)
			ySrt := alloc(npairs * c.rows)
			ok, err = cb.Ink2PExpertSorted(stack, c.rows, experts, Ink2At(dids, 0), Ink2At(dx, 0), c.k, c.in, Ink2At(ySrt, 0), npairs, Ink2At(des, 0), Ink2At(scr, 0), Ink2At(sortIds, 0), Ink2At(sortX, 0), Ink2At(sortY, 0))
			if err != nil || !ok {
				t.Fatalf("%s sorted: ok=%v err=%v", dt, ok, err)
			}
			gotSrt, err := cb.Ink2Read(Ink2At(ySrt, 0), npairs*c.rows)
			if err != nil {
				t.Fatal(err)
			}

			check := func(name string, got []float32, count int) {
				t.Helper()
				for p := 0; p < count; p++ {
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
						if g := float64(got[p*c.rows+o]); math.Abs(g-dot) > 2e-5*mag+1e-5 {
							t.Fatalf("%s %s pair=%d row=%d: got %v want %v", dt, name, p, o, g, dot)
						}
					}
				}
			}
			check("decode", gotDec, c.k)
			check("grouped", gotGrp, npairs)
			check("sorted", gotSrt, npairs)
		}
	}

	const (
		q8Rows   = 64
		q8In     = 288
		q8Tokens = 4
		q8K      = 3
	)
	r := rand.New(rand.NewSource(8080))
	nblk := q8In / 32
	codes := make([]int8, experts*q8Rows*q8In)
	scales := make([]float32, experts*q8Rows*nblk)
	for i := range codes {
		codes[i] = int8(r.Intn(255) - 127)
	}
	for i := range scales {
		scales[i] = 0.01 + r.Float32()*0.1
	}
	q8Stack := cb.Upload(NewQ8(cb, []int{experts * q8Rows, q8In}, codes, scales, 32), Q8_0)
	defer cb.Free(q8Stack)
	npairs := q8Tokens * q8K
	x := make([]float32, q8Tokens*q8In)
	for i := range x {
		x[i] = float32(r.NormFloat64())
	}
	ids := make([]int, npairs)
	idf := make([]float32, npairs)
	for tok := 0; tok < q8Tokens; tok++ {
		for j, e := range r.Perm(experts)[:q8K] {
			ids[tok*q8K+j] = e
			idf[tok*q8K+j] = math.Float32frombits(uint32(e))
		}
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
		t.Cleanup(func() { cb.Free(tt) })
		return tt
	}
	dx, dids, des := alloc(len(x)), alloc(npairs), alloc(experts)
	for _, wr := range []struct {
		dst Tensor
		src []float32
	}{{dx, x}, {dids, idf}, {des, esc}} {
		if err := cb.Ink2Write(Ink2At(wr.dst, 0), wr.src); err != nil {
			t.Fatal(err)
		}
	}
	yDec := alloc(q8K * q8Rows)
	ok, err := cb.Ink2ExpertMatVec(q8Stack, q8Rows, Ink2At(dids, 0), Ink2At(dx, 0), 0, Ink2At(yDec, 0), q8K, Ink2At(des, 0), nil)
	if err != nil || !ok {
		t.Fatalf("Q8_0 decode: ok=%v err=%v", ok, err)
	}
	gotDec, err := cb.Ink2Read(Ink2At(yDec, 0), q8K*q8Rows)
	if err != nil {
		t.Fatal(err)
	}
	scr := alloc(Ink2PGroupScratch(npairs, experts))
	yGrp := alloc(npairs * q8Rows)
	ok, err = cb.Ink2PExpertGrouped(q8Stack, q8Rows, experts, Ink2At(dids, 0), Ink2At(dx, 0), q8K, q8In, Ink2At(yGrp, 0), npairs, Ink2At(des, 0), Ink2At(scr, 0), false)
	if err != nil || !ok {
		t.Fatalf("Q8_0 grouped: ok=%v err=%v", ok, err)
	}
	gotGrp, err := cb.Ink2Read(Ink2At(yGrp, 0), npairs*q8Rows)
	if err != nil {
		t.Fatal(err)
	}
	checkQ8 := func(name string, got []float32, count int) {
		t.Helper()
		for p := 0; p < count; p++ {
			tok, e := p/q8K, ids[p]
			for o := 0; o < q8Rows; o++ {
				var dot, mag float64
				row := e*q8Rows + o
				for i := 0; i < q8In; i++ {
					wv := float64(codes[row*q8In+i]) * float64(scales[row*nblk+i/32])
					pr := wv * float64(x[tok*q8In+i])
					dot += pr
					mag += math.Abs(pr)
				}
				dot *= float64(esc[e])
				mag *= float64(esc[e])
				if g := float64(got[p*q8Rows+o]); math.Abs(g-dot) > 2e-5*mag+1e-5 {
					t.Fatalf("Q8_0 %s pair=%d row=%d: got %v want %v", name, p, o, g, dot)
				}
			}
		}
	}
	checkQ8("decode", gotDec, q8K)
	checkQ8("grouped", gotGrp, npairs)
}
