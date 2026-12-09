package compute

// fak-test:runtime fast est=5s

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"
)

var cpurefGSQRCOIQDtypes = []Dtype{
	IQ2_XXS,
	IQ2_XS,
	IQ2_S,
	IQ3_XXS,
	IQ3_S,
	IQ4_XS,
	IQ4_NL,
	IQ1_S,
	IQ1_M,
}

func cpurefF32ToF16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16(bits>>16) & 0x8000
	exp := int((bits>>23)&0xff) - 127 + 15
	frac := bits & 0x7fffff
	return sign | uint16(exp)<<10 | uint16(frac>>13)
}

func cpurefDeterministicIQPayload(seed int64, dt Dtype, out, in int) []byte {
	f := rawIQFormats[dt]
	rng := rand.New(rand.NewSource(seed))
	nBlocks := out * (in / rawIQSuper)
	raw := make([]byte, nBlocks*f.blockBytes)
	rng.Read(raw)
	for b := 0; b < nBlocks; b++ {
		blk := raw[b*f.blockBytes : (b+1)*f.blockBytes]
		switch dt {
		case IQ4_NL:
			for off := 0; off < f.blockBytes; off += iq4nlBlockBytes {
				binary.LittleEndian.PutUint16(blk[off:], cpurefF32ToF16Bits(float32(0.01+rng.Float64()*0.04)))
			}
		case IQ1_M:
			d := cpurefF32ToF16Bits(float32(0.01 + rng.Float64()*0.04))
			for i := 0; i < 4; i++ {
				w := binary.LittleEndian.Uint16(blk[48+2*i:])&0x0fff | (d>>(4*uint(i))&0xf)<<12
				binary.LittleEndian.PutUint16(blk[48+2*i:], w)
			}
		default:
			binary.LittleEndian.PutUint16(blk, cpurefF32ToF16Bits(float32(0.01+rng.Float64()*0.04)))
		}
	}
	return raw
}

func TestCPURefSupportsDeviceWeightDtypeIQ(t *testing.T) {
	be := &cpuBackend{}
	for _, dt := range cpurefGSQRCOIQDtypes {
		if !be.SupportsDeviceWeightDtype(dt) {
			t.Fatalf("SupportsDeviceWeightDtype(%s) = false, want true", dt)
		}
	}
}

func TestCPURefMatMulAndBatchedMatMulIQParity(t *testing.T) {
	be := &cpuBackend{}
	cases := []struct {
		name       string
		out, in, P int
		seed       int64
	}{
		{name: "1x256_P1", out: 1, in: 256, P: 1, seed: 1474101},
		{name: "5x512_P3", out: 5, in: 512, P: 3, seed: 1474102},
		{name: "9x1024_P4", out: 9, in: 1024, P: 4, seed: 1474103},
	}

	for _, dt := range cpurefGSQRCOIQDtypes {
		dt := dt
		for _, tc := range cases {
			tc := tc
			t.Run(dt.String()+"/"+tc.name, func(t *testing.T) {
				raw := cpurefDeterministicIQPayload(tc.seed+int64(dt)*31, dt, tc.out, tc.in)
				wf := DequantRawIQ(dt, tc.out, tc.in, raw)
				var nonzero int
				for _, v := range wf {
					if v != 0 {
						nonzero++
					}
				}
				if nonzero == 0 {
					t.Fatalf("%s dequant produced all-zero weights", dt)
				}

				rng := rand.New(rand.NewSource(tc.seed + int64(dt)*97))
				X := make([]float32, tc.P*tc.in)
				for i := range X {
					X[i] = float32(rng.Float64()*2 - 1)
				}

				wIQ := NewRawIQ(be, dt, []int{tc.out, tc.in}, raw)
				wF32 := NewF32(be, []int{tc.out, tc.in}, wf)

				checkParity := func(label string, got, want []float32, xRow []float32) {
					t.Helper()
					if len(got) != tc.out || len(want) != tc.out {
						t.Fatalf("%s len got=%d want=%d expected=%d", label, len(got), len(want), tc.out)
					}
					for o := 0; o < tc.out; o++ {
						if math.IsNaN(float64(got[o])) || math.IsInf(float64(got[o]), 0) {
							t.Fatalf("%s row %d non-finite output: %v", label, o, got[o])
						}
						var mag float64
						for i := 0; i < tc.in; i++ {
							mag += math.Abs(float64(wf[o*tc.in+i]) * float64(xRow[i]))
						}
						bound := 1e-5 * math.Max(1, mag)
						if delta := math.Abs(float64(got[o]) - float64(want[o])); delta > bound {
							t.Fatalf("%s row %d: got=%g want=%g |delta|=%g > %g", label, o, got[o], want[o], delta, bound)
						}
					}
				}

				gotBatch := be.Read(be.BatchedMatMul(wIQ, NewF32(be, []int{tc.P, tc.in}, X), tc.P))
				wantBatch := be.Read(be.BatchedMatMul(wF32, NewF32(be, []int{tc.P, tc.in}, X), tc.P))
				if len(gotBatch) != tc.P*tc.out || len(wantBatch) != tc.P*tc.out {
					t.Fatalf("BatchedMatMul len got=%d want=%d expected=%d", len(gotBatch), len(wantBatch), tc.P*tc.out)
				}

				for p := 0; p < tc.P; p++ {
					xRow := X[p*tc.in : (p+1)*tc.in]
					xT := NewF32(be, []int{tc.in}, xRow)
					gotSingle := be.Read(be.MatMul(wIQ, xT))
					wantSingle := be.Read(be.MatMul(wF32, xT))

					checkParity("MatMul", gotSingle, wantSingle, xRow)
					batchRow := gotBatch[p*tc.out : (p+1)*tc.out]
					checkParity("BatchedMatMul", batchRow, wantBatch[p*tc.out:(p+1)*tc.out], xRow)
					assertBitEqual(t, "BatchedMatMul_vs_MatMul", batchRow, gotSingle)
				}
			})
		}
	}
}
