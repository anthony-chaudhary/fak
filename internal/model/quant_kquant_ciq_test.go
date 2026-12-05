package model

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestCIQQ8_0Q4_0MatchesF32(t *testing.T) {
	const (
		out = 9   // odd, to exercise the parallel row split's tail
		in  = 512 // 8 blocks of 32 per row
	)
	for _, kind := range []kQuantKind{kindQ8_0, kindQ4_0} {
		name := "Q8_0"
		if kind == kindQ4_0 {
			name = "Q4_0"
		}
		t.Run(name, func(t *testing.T) {
			bw := kind.blockWeights()
			nblk := in / bw
			bb := kind.blockBytes()
			raw := make([]byte, out*nblk*bb)
			lcgBytes(raw, 0x123456789abcdef0)
			for o := 0; o < out; o++ {
				for b := 0; b < nblk; b++ {
					blk := raw[(o*nblk+b)*bb:]
					binary.LittleEndian.PutUint16(blk[0:], f16One) // d = 1.0 -> finite decoded weights
				}
			}
			qt := quantizeKQuantFromRaw(raw, out, in, kind)
			x := make([]float32, in)
			for i := range x {
				x[i] = float32((i*7)%23) - 11
			}

			setKQuantSDOTForTest(false)
			want := kQuantMatRows(qt, x)

			setKQuantSDOTForTest(true)
			t.Cleanup(func() { kQuantSDOTForce = 0 })
			got := kQuantMatRows(qt, x)

			yb := [][]float32{make([]float32, qt.out)}
			kQuantBatchRows([]*kQuantTensor{qt}, [][]float32{x}, qt.out, yb)
			for o := range got {
				if math.Float32bits(yb[0][o]) != math.Float32bits(got[o]) {
					t.Fatalf("CIQ %s kQuantBatchRows row %d = %v, want kQuantMatRows %v", name, o, yb[0][o], got[o])
				}
			}

			var dot, ng, nw float64
			var maxRel float64
			for o := 0; o < out; o++ {
				dot += float64(got[o]) * float64(want[o])
				ng += float64(got[o]) * float64(got[o])
				nw += float64(want[o]) * float64(want[o])
				den := math.Abs(float64(want[o]))
				if den < 1 {
					den = 1
				}
				if rel := math.Abs(float64(got[o]-want[o])) / den; rel > maxRel {
					maxRel = rel
				}
			}
			cos := dot / (math.Sqrt(ng)*math.Sqrt(nw) + 1e-12)
			if cos < 0.9999 {
				t.Fatalf("CIQ %s vs f32 cosine %.6f < 0.9999 (got=%v want=%v)", name, cos, got, want)
			}
			relGate := 0.02
			if kind == kindQ4_0 {
				relGate = 0.03
			}
			if maxRel > relGate {
				t.Fatalf("CIQ %s vs f32 max rel err %.4f > %.3f", name, maxRel, relGate)
			}
			t.Logf("%s CIQ vs f32: cosine=%.8f maxRel=%.5f", name, cos, maxRel)
		})
	}
}

func TestCIQGate(t *testing.T) {
	t.Cleanup(func() { kQuantSDOTForce = 0 })
	kQuantSDOTForce = -1
	for _, k := range []kQuantKind{kindQ8_0, kindQ4_0, kindQ5K, kindQ6K} {
		if kQuantSDOTEnabled(k) {
			t.Fatalf("kind %v enabled with the gate forced OFF", k)
		}
	}
	kQuantSDOTForce = 1
	for _, k := range []kQuantKind{kindQ8_0, kindQ4_0, kindQ5K, kindQ6K} {
		if !kQuantSDOTEnabled(k) {
			t.Fatalf("kind %v disabled with the gate forced ON", k)
		}
	}
	if kQuantSDOTEnabled(kindIQ3XXS) {
		t.Fatalf("kindIQ3XXS must not ride the int8 SDOT gate")
	}
}
