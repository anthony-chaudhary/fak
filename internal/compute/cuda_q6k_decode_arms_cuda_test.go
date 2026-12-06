//go:build cuda && cgo

package compute

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"testing"
)

const q6kMMVQRelMaxAbs = 1e-2

var q6kMMVQParityShapes = []struct{ out, in int }{{321, 256}, {1024, 5120}}

func cudaQ6KMMVQOrSkip(t *testing.T) *cudaBackend {
	t.Helper()
	cb := cudaOrSkip(t)
	if err := CheckCUDAQ6KDecodeArm(CUDAQ6KDecodeMMVQ, cudaBackendSM(cb)); err != nil {
		t.Skipf("Q6_K mmvq decode arm refused on %s: %v", cb.Tier(), err)
	}
	before := CUDAQ6KDecodeArmInUse()
	t.Cleanup(func() {
		if err := SetCUDAQ6KDecodeArm(before); err != nil {
			t.Errorf("restore Q6_K decode arm %q: %v", before, err)
		}
	})
	return cb
}

func runQ6KDecodeArm(t *testing.T, cb *cudaBackend, wQ6K Tensor, X []float32, in, P int, arm CUDAQ6KDecodeArm) []float32 {
	t.Helper()
	if err := SetCUDAQ6KDecodeArm(arm); err != nil {
		t.Fatalf("SetCUDAQ6KDecodeArm(%s): %v", arm, err)
	}
	before := cb.q6kMMVQLaunchesForTest()
	var y Tensor
	if P == 1 {
		x := mkResident(cb, []int{in}, X)
		defer cb.Free(x)
		y = cb.MatMul(wQ6K, x)
	} else {
		x := mkResident(cb, []int{P, in}, X)
		defer cb.Free(x)
		y = cb.BatchedMatMul(wQ6K, x, P)
	}
	defer cb.Free(y)
	got := cb.Read(y)
	wantLaunches := uint64(0)
	if cudaQ6KDecodeMMVQEligible(arm, Q6_K, P, cudaQ56KMMVQQualification) {
		wantLaunches = 1
	}
	if n := cb.q6kMMVQLaunchesForTest() - before; n != wantLaunches {
		t.Fatalf("Q6_K decode arm=%s P=%d mmvq launches = %d, want %d", arm, P, n, wantLaunches)
	}
	return got
}

// fak-test:runtime slow est=15s
func TestCUDAQ6KDecodeArmMMVQMatchesRef(t *testing.T) {
	cb := cudaQ6KMMVQOrSkip(t)
	ref := Default()
	for _, shape := range q6kMMVQParityShapes {
		var seed lcg = 0x6d56
		g := &seed
		raw := randQ6KBytes(g, shape.out, shape.in)
		wRef := mkResident(ref, []int{shape.out, shape.in}, dequantQ6KWeight(raw, shape.out, shape.in))
		wQ6K := cb.Upload(NewQ6K(cb, []int{shape.out, shape.in}, raw), Q6_K)
		for _, P := range []int{1, 2, 3} {
			t.Run(fmt.Sprintf("%dx%d/P%d", shape.out, shape.in, P), func(t *testing.T) {
				X := rscale(g, P*shape.in, 1.0)
				want := ref.Read(ref.BatchedMatMul(wRef, mkResident(ref, []int{P, shape.in}, X), P))
				got := runQ6KDecodeArm(t, cb, wQ6K, X, shape.in, P, CUDAQ6KDecodeMMVQ)
				cos, maxAbs := cosine(want, got), maxAbsDelta(want, got)
				scale := 0.0
				for _, v := range want {
					scale = math.Max(scale, math.Abs(float64(v)))
				}
				if cos < cudaQ4KCosineMin || maxAbs > q6kMMVQRelMaxAbs*scale {
					t.Fatalf("mmvq Q6_K decode: cosine=%.8f maxAbs=%.3e of max |y| %.3e", cos, maxAbs, scale)
				}
				for r := 0; r < P; r++ {
					if a, b := argmaxF32(got[r*shape.out:(r+1)*shape.out]), argmaxF32(want[r*shape.out:(r+1)*shape.out]); a != b {
						t.Fatalf("mmvq Q6_K decode row %d argmax mismatch: got=%d want=%d", r, a, b)
					}
				}
			})
		}
		cb.Free(wQ6K)
		ref.Free(wRef)
	}
}

// fak-test:runtime slow est=15s
func TestCUDAQ6KDecodeArmMMVQMatchesInt8Model(t *testing.T) {
	cb := cudaQ6KMMVQOrSkip(t)
	for _, shape := range q6kMMVQParityShapes {
		var seed lcg = 0x6d57
		g := &seed
		raw := randQ6KBytes(g, shape.out, shape.in)
		wQ6K := cb.Upload(NewQ6K(cb, []int{shape.out, shape.in}, raw), Q6_K)
		for _, P := range []int{1, 2, 3} {
			t.Run(fmt.Sprintf("%dx%d/P%d", shape.out, shape.in, P), func(t *testing.T) {
				X := rscale(g, P*shape.in, 1.0)
				model := q6kMMVQInt8Model(raw, X, shape.out, shape.in, P)
				got := runQ6KDecodeArm(t, cb, wQ6K, X, shape.in, P, CUDAQ6KDecodeMMVQ)
				scale := 0.0
				for _, v := range model {
					scale = math.Max(scale, math.Abs(float64(v)))
				}
				if d, limit := maxAbsDelta(model, got), 2e-5*scale; d > limit {
					t.Fatalf("mmvq Q6_K decode vs int8 model: maxAbs=%.3e > %.3e", d, limit)
				}
			})
		}
		cb.Free(wQ6K)
	}
}

// fak-test:runtime slow est=5s
func TestCUDAQ6KDecodeArmRouting(t *testing.T) {
	cb := cudaQ6KMMVQOrSkip(t)
	if os.Getenv(CUDAQ6KDecodeEnv) == "" {
		if got, want := CUDAQ6KDecodeArmInUse(), DefaultCUDAQ6KDecodeArm(cudaBackendSM(cb)); got != want {
			t.Fatalf("default Q6_K decode arm = %s, want %s", got, want)
		}
	}
	var seed lcg = 0x6d58
	g := &seed
	const out, in = 64, 256
	raw := randQ6KBytes(g, out, in)
	w := cb.Upload(NewQ6K(cb, []int{out, in}, raw), Q6_K)
	defer cb.Free(w)
	X := rscale(g, in, 1.0)
	_ = runQ6KDecodeArm(t, cb, w, X, in, 1, CUDAQ6KDecodeF32)
	_ = runQ6KDecodeArm(t, cb, w, X, in, 1, CUDAQ6KDecodeMMVQ)
}

func q6kMMVQInt8Model(raw []byte, X []float32, out, in, P int) []float32 {
	groups := in / 32
	qx := make([]int32, P*in)
	d8 := make([]float64, P*groups)
	for t := 0; t < P; t++ {
		for gi := 0; gi < groups; gi++ {
			xs := X[t*in+gi*32 : t*in+gi*32+32]
			var amax float32
			for _, v := range xs {
				amax = float32(math.Max(float64(amax), math.Abs(float64(v))))
			}
			if amax == 0 {
				continue
			}
			d := amax / 127
			for l, v := range xs {
				qx[t*in+gi*32+l] = int32(math.Round(float64(v / d)))
			}
			d8[t*groups+gi] = float64(roundF16RNE(d))
		}
	}
	y := make([]float32, P*out)
	for t := 0; t < P; t++ {
		for o := 0; o < out; o++ {
			acc := 0.0
			for sb := 0; sb < in/256; sb++ {
				b := raw[(o*(in/256)+sb)*210:]
				ql := b[:128]
				qh := b[128:192]
				sc := b[192:208]
				d := float64(f16BitsToF32(binary.LittleEndian.Uint16(b[208:210])))
				sbAcc := 0.0
				for h := 0; h < 2; h++ {
					for l := 0; l < 32; l++ {
						is := l / 16
						q1 := int32((ql[h*64+l]&0x0f)|(((qh[h*32+l]>>0)&3)<<4)) - 32
						q2 := int32((ql[h*64+l+32]&0x0f)|(((qh[h*32+l]>>2)&3)<<4)) - 32
						q3 := int32((ql[h*64+l]>>4)|(((qh[h*32+l]>>4)&3)<<4)) - 32
						q4 := int32((ql[h*64+l+32]>>4)|(((qh[h*32+l]>>6)&3)<<4)) - 32
						base := sb*256 + h*128
						g0 := (base + l) / 32
						g1 := (base + l + 32) / 32
						g2 := (base + l + 64) / 32
						g3 := (base + l + 96) / 32
						sbAcc += d8[t*groups+g0] * float64(q1*qx[t*in+base+l]*int32(int8(sc[h*8+is])))
						sbAcc += d8[t*groups+g1] * float64(q2*qx[t*in+base+l+32]*int32(int8(sc[h*8+is+2])))
						sbAcc += d8[t*groups+g2] * float64(q3*qx[t*in+base+l+64]*int32(int8(sc[h*8+is+4])))
						sbAcc += d8[t*groups+g3] * float64(q4*qx[t*in+base+l+96]*int32(int8(sc[h*8+is+6])))
					}
				}
				acc += d * sbAcc
			}
			y[t*out+o] = float32(acc)
		}
	}
	return y
}
