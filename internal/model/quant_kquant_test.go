package model

import (
	"bytes"
	"encoding/binary"
	"os"
	"testing"
	"unsafe"
)

func lcgBytes(b []byte, seed uint64) {
	s := seed
	for i := range b {
		s = s*6364136223846793005 + 1442695040888963407
		b[i] = byte(s >> 33)
	}
}

const f16One = 0x3C00

func TestResidentQ6KPageAlignment(t *testing.T) {
	page := os.Getpagesize()
	if page <= 1 {
		t.Skip("page size unavailable")
	}
	const out, in = 257, 256
	n := out * (in / qkK) * q6kBlockBytes
	raw := makePageAlignedResidentBytes(n)
	for i := range raw {
		raw[i] = byte(i * 29)
	}
	original := append([]byte(nil), raw...)

	qt := quantizeKQuantFromRaw(raw, out, in, kindQ6K)
	if unsafe.SliceData(qt.raw) == unsafe.SliceData(raw) {
		t.Fatal("resident Q6_K retained caller-owned storage")
	}
	if len(qt.raw) != n || !bytes.Equal(qt.raw, original) {
		t.Fatalf("resident Q6_K payload changed: len=%d want=%d equal=%v", len(qt.raw), n, bytes.Equal(qt.raw, original))
	}
	if !bytes.Equal(raw, original) {
		t.Fatal("resident Q6_K adoption mutated caller bytes")
	}
	if uintptr(unsafe.Pointer(&qt.raw[0]))%uintptr(page) != 0 {
		t.Fatalf("resident Q6_K pointer is not page aligned")
	}
	if cap(qt.raw) < pageRoundResidentLen(n, page) {
		t.Fatalf("resident Q6_K cap=%d, want at least page-rounded %d", cap(qt.raw), pageRoundResidentLen(n, page))
	}

	raw[0] ^= 0xff
	if !bytes.Equal(qt.raw, original) {
		t.Fatal("mutating caller storage changed resident Q6_K bytes")
	}
}

func refKQuantMatRows(qt *kQuantTensor, x []float32) []float32 {
	bb := qt.kind.blockBytes()
	blockWeights := qt.kind.blockWeights()
	y := make([]float32, qt.out)
	buf := make([]float32, blockWeights)
	for o := 0; o < qt.out; o++ {
		row := qt.raw[o*qt.rowBytes():]
		var acc float32
		for b := 0; b < qt.nblk; b++ {
			kQuantDequantSuperBlock(buf, row[b*bb:(b+1)*bb], qt.kind)
			xs := x[b*blockWeights:]
			var s0, s1, s2, s3 float32
			for i := 0; i < blockWeights; i += 4 {
				s0 += buf[i] * xs[i]
				s1 += buf[i+1] * xs[i+1]
				s2 += buf[i+2] * xs[i+2]
				s3 += buf[i+3] * xs[i+3]
			}
			acc += (s0 + s1) + (s2 + s3)
		}
		y[o] = acc
	}
	return y
}

func TestKQuantMatRowsMatchesDequantRef(t *testing.T) {
	setKQuantSDOTForTest(false)
	t.Cleanup(func() { kQuantSDOTForce = 0 })
	const (
		out = 9   // odd, to exercise the parallel row split's tail
		in  = 512 // 2 super-blocks per row
	)
	for _, tc := range []struct {
		name string
		kind kQuantKind
	}{{"Q5_K", kindQ5K}, {"Q6_K", kindQ6K}, {"IQ3_XXS", kindIQ3XXS}, {"IQ4_XS", kindIQ4XS}, {"Q8_0", kindQ8_0}, {"Q4_0", kindQ4_0}, {"Q2_K", kindQ2K}, {"IQ4_NL", kindIQ4NL}} {
		t.Run(tc.name, func(t *testing.T) {
			nblk := in / tc.kind.blockWeights()
			bb := tc.kind.blockBytes()
			raw := make([]byte, out*nblk*bb)
			lcgBytes(raw, 0x9e3779b97f4a7c15)
			pinResidentQuantScales(raw, out, nblk, tc.kind)
			qt := quantizeKQuantFromRaw(raw, out, in, tc.kind)
			x := make([]float32, in)
			for i := range x {
				x[i] = float32((i*7)%23) - 11
			}
			got := kQuantMatRows(qt, x)
			want := refKQuantMatRows(qt, x)
			if len(got) != out {
				t.Fatalf("len(got)=%d, want %d", len(got), out)
			}
			for o := 0; o < out; o++ {
				if got[o] != want[o] {
					t.Fatalf("row %d: kQuantMatRows=%v, ref=%v (GEMV not bit-identical to dequant-then-dot)", o, got[o], want[o])
				}
			}
		})
	}
}

func TestKQuantMatRowsIntoBatchMatchesPerToken(t *testing.T) {
	setKQuantSDOTForTest(false)
	t.Cleanup(func() { kQuantSDOTForce = 0 })
	const (
		out = 9   // odd, to exercise the parallel row split's tail
		in  = 512 // 2 super-blocks per row
	)
	for _, tc := range []struct {
		name string
		kind kQuantKind
	}{{"Q6_K", kindQ6K}, {"Q5_K", kindQ5K}} {
		t.Run(tc.name, func(t *testing.T) {
			nblk := in / tc.kind.blockWeights()
			bb := tc.kind.blockBytes()
			raw := make([]byte, out*nblk*bb)
			lcgBytes(raw, 0x243f6a8885a308d3)
			pinResidentQuantScales(raw, out, nblk, tc.kind)
			qt := quantizeKQuantFromRaw(raw, out, in, tc.kind)
			for _, P := range []int{1, 3, 16} {
				t.Run("P"+itoaP(P), func(t *testing.T) {
					X := make([]float32, P*in)
					for i := range X {
						X[i] = float32((i*13)%37) - 18
					}
					want := make([]float32, P*out)
					for tok := 0; tok < P; tok++ {
						kQuantMatRowsInto(qt, X[tok*in:(tok+1)*in], want[tok*out:(tok+1)*out])
					}
					got := make([]float32, P*out)
					kQuantMatRowsIntoBatch(qt, X, P, got)
					for tok := 0; tok < P; tok++ {
						for o := 0; o < out; o++ {
							idx := tok*out + o
							if got[idx] != want[idx] {
								t.Fatalf("P=%d tok=%d row=%d: batch=%v per-token=%v (dequant-once GEMM not bit-identical)",
									P, tok, o, got[idx], want[idx])
							}
						}
					}
				})
			}
		})
	}
}

func itoaP(n int) string {
	if n == 0 {
		return "0"
	}
	var b [20]byte
	i := len(b)
	for n > 0 {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
	}
	return string(b[i:])
}

func pinResidentQuantScales(raw []byte, out, nblk int, kind kQuantKind) {
	bb := kind.blockBytes()
	for o := 0; o < out; o++ {
		for b := 0; b < nblk; b++ {
			blk := raw[(o*nblk+b)*bb:]
			switch kind {
			case kindQ6K:
				binary.LittleEndian.PutUint16(blk[q6kBlockBytes-2:], f16One)
			case kindQ2K:
				binary.LittleEndian.PutUint16(blk[80:], f16One) // d = 1.0
				binary.LittleEndian.PutUint16(blk[82:], 0)      // min = 0
			default:
				binary.LittleEndian.PutUint16(blk[0:], f16One)
				if kind == kindQ5K {
					binary.LittleEndian.PutUint16(blk[2:], 0) // min = 0
				}
			}
		}
	}
}

func TestKQuantDequantGolden(t *testing.T) {
	t.Run("Q6_K", func(t *testing.T) {
		blk := make([]byte, q6kBlockBytes)
		for i := 0; i < qkK/16; i++ { // 16 scales
			blk[qkK/2+qkK/4+i] = 1
		}
		binary.LittleEndian.PutUint16(blk[q6kBlockBytes-2:], f16Two())
		dst := make([]float32, qkK)
		q6kDequantSuperBlock(dst, blk)
		for i := 0; i < qkK; i++ {
			if dst[i] != -64 {
				t.Fatalf("Q6_K[%d]=%v, want -64 (d=2, scale=1, code=-32)", i, dst[i])
			}
		}
	})
	t.Run("Q5_K", func(t *testing.T) {
		blk := make([]byte, q5kBlockBytes)
		binary.LittleEndian.PutUint16(blk[0:], f16Two()) // d=2
		binary.LittleEndian.PutUint16(blk[2:], 0)        // min=0
		sc := blk[4 : 4+12]
		sc[0], sc[1], sc[2], sc[3] = 1, 1, 1, 1
		sc[4], sc[5], sc[6], sc[7] = 0, 0, 0, 0
		sc[8], sc[9], sc[10], sc[11] = 1, 1, 1, 1
		ql := blk[4+12+qkK/8 : q5kBlockBytes]
		for i := range ql {
			ql[i] = 0x33
		}
		dst := make([]float32, qkK)
		q5kDequantSuperBlock(dst, blk)
		for i := 0; i < qkK; i++ {
			if dst[i] != 6 {
				t.Fatalf("Q5_K[%d]=%v, want 6 (d=2, scale=1, min=0, code=3)", i, dst[i])
			}
		}
	})
	t.Run("Q4_0", func(t *testing.T) {
		blk := make([]byte, q4_0BlockBytes)
		binary.LittleEndian.PutUint16(blk[0:], f16Two()) // d=2
		for i := 0; i < q4_0BlockWeights/2; i++ {
			blk[2+i] = 0xA1
		}
		dst := make([]float32, q4_0BlockWeights)
		q4_0DequantBlock(dst, blk)
		for i := 0; i < q4_0BlockWeights/2; i++ {
			if dst[i] != -14 {
				t.Fatalf("Q4_0[%d]=%v, want -14 (low nibble 1 is element j: d=2, code 1-8=-7)", i, dst[i])
			}
			if dst[i+q4_0BlockWeights/2] != 4 {
				t.Fatalf("Q4_0[%d]=%v, want 4 (high nibble 0xA is element j+16: d=2, code 10-8=2)",
					i+q4_0BlockWeights/2, dst[i+q4_0BlockWeights/2])
			}
		}
	})
	t.Run("Q8_0", func(t *testing.T) {
		blk := make([]byte, q8_0BlockBytes)
		binary.LittleEndian.PutUint16(blk[0:], f16Two()) // d=2
		for i := 0; i < q8_0BlockWeights; i++ {
			blk[2+i] = byte(int8(i%5) - 2)
		}
		dst := make([]float32, q8_0BlockWeights)
		q8_0DequantBlock(dst, blk)
		for i := 0; i < q8_0BlockWeights; i++ {
			want := float32(int8(i%5)-2) * 2
			if dst[i] != want {
				t.Fatalf("Q8_0[%d]=%v, want %v (d=2, signed code)", i, dst[i], want)
			}
		}
	})
	t.Run("IQ4_XS", func(t *testing.T) {
		blk := make([]byte, iq4xsBlockBytes)
		binary.LittleEndian.PutUint16(blk[0:], f16One) // d=1
		binary.LittleEndian.PutUint16(blk[2:], 0xAAAA) // high scale bits = 2
		for ib := 0; ib < qkK/32; ib++ {
			blk[4+ib/2] |= 1 << (4 * uint(ib%2)) // low scale bits = 1
			for j := 0; j < 16; j++ {
				blk[4+qkK/64+ib*16+j] = 0x98 // low code 8, high code 9
			}
		}
		dst := make([]float32, qkK)
		iq4xsDequantSuperBlock(dst, blk)
		for ib := 0; ib < qkK/32; ib++ {
			off := ib * 32
			for j := 0; j < 16; j++ {
				if dst[off+j] != 1 {
					t.Fatalf("IQ4_XS[%d]=%v, want 1 (ls=33, code=8)", off+j, dst[off+j])
				}
				if dst[off+j+16] != 13 {
					t.Fatalf("IQ4_XS[%d]=%v, want 13 (ls=33, code=9)", off+j+16, dst[off+j+16])
				}
			}
		}
	})
	t.Run("IQ3_XXS", func(t *testing.T) {
		blk := make([]byte, iq3xxsBlockBytes)
		binary.LittleEndian.PutUint16(blk[0:], f16One) // d=1; zero aux => db=0.25
		dst := make([]float32, qkK)
		iq3xxsDequantSuperBlock(dst, blk)
		for i, v := range dst {
			if v != 1 {
				t.Fatalf("IQ3_XXS[%d]=%v, want 1 (grid[0]=4, positive signs, db=0.25)", i, v)
			}
		}
	})
	t.Run("Q2_K", func(t *testing.T) {
		blk := make([]byte, q2kBlockBytes)
		for i := 0; i < qkK/16; i++ {
			blk[i] = 1 // sc = 1 (sc&0xf = 1, sc>>4 = 0)
		}
		for i := 0; i < qkK/4; i++ {
			blk[qkK/16+i] = 0xff // all 4 2-bit codes = 3
		}
		binary.LittleEndian.PutUint16(blk[80:], f16Two()) // d = 2.0
		binary.LittleEndian.PutUint16(blk[82:], 0)        // min = 0
		dst := make([]float32, qkK)
		q2kDequantSuperBlock(dst, blk)
		for i := 0; i < qkK; i++ {
			if dst[i] != 6 {
				t.Fatalf("Q2_K[%d]=%v, want 6 (d=2, scale=1, code=3)", i, dst[i])
			}
		}
	})
}

func f16Two() uint16 { return 0x4000 }

func TestResidentMatRowsDispatchesKQuant(t *testing.T) {
	const out, in = 4, 256
	name := "model.layers.3.mlp.experts.1.down_proj.weight"
	bb := kindQ6K.blockBytes()
	raw := make([]byte, out*(in/qkK)*bb)
	lcgBytes(raw, 0xdeadbeef)
	for o := 0; o < out; o++ {
		binary.LittleEndian.PutUint16(raw[o*bb+q6kBlockBytes-2:], f16One)
	}

	b := NewQuantBuilder(Config{}, false)
	if err := b.AddResidentQ6K(name, []int{out, in}, raw); err != nil {
		t.Fatalf("AddResidentQ6K: %v", err)
	}
	if b.m.kqw[name] == nil {
		t.Fatalf("AddResidentQ6K did not store %q in kqw", name)
	}

	m := &Model{kqw: map[string]*kQuantTensor{name: quantizeKQuantFromRaw(raw, out, in, kindQ6K)}}
	x := make([]float32, in)
	for i := range x {
		x[i] = float32(i%5) - 2
	}
	got := m.residentMatRows(name, x, out, in)
	want := kQuantMatRows(m.kqw[name], x)
	for o := 0; o < out; o++ {
		if got[o] != want[o] {
			t.Fatalf("row %d: residentMatRows=%v, kQuantMatRows=%v (dispatch mismatch)", o, got[o], want[o])
		}
	}
	if !m.hasKQuant(name) || m.KQuantCount() != 1 {
		t.Fatalf("hasKQuant=%v count=%d, want true/1", m.hasKQuant(name), m.KQuantCount())
	}
}

func TestResidentMatRowsDispatchesIQAndQ8RawExperts(t *testing.T) {
	const out, in = 4, 256
	name := "model.layers.3.mlp.experts.1.gate_proj.weight"
	for _, tc := range []struct {
		name string
		kind kQuantKind
		add  func(*QuantBuilder, string, []int, []byte) error
	}{
		{"IQ3_XXS", kindIQ3XXS, (*QuantBuilder).AddResidentIQ3XXS},
		{"IQ4_XS", kindIQ4XS, (*QuantBuilder).AddResidentIQ4XS},
		{"Q8_0", kindQ8_0, (*QuantBuilder).AddResidentQ8_0},
		{"Q4_0", kindQ4_0, (*QuantBuilder).AddResidentQ4_0},
		{"Q2_K", kindQ2K, (*QuantBuilder).AddResidentQ2K},
	} {
		t.Run(tc.name, func(t *testing.T) {
			nblk := in / tc.kind.blockWeights()
			raw := make([]byte, out*nblk*tc.kind.blockBytes())
			lcgBytes(raw, 0xbead1234)
			pinResidentQuantScales(raw, out, nblk, tc.kind)

			b := NewQuantBuilder(Config{}, false)
			if err := tc.add(b, name, []int{out, in}, raw); err != nil {
				t.Fatalf("AddResident%s: %v", tc.name, err)
			}
			if b.m.kqw[name] == nil || b.m.kqw[name].kind != tc.kind {
				t.Fatalf("AddResident%s did not store %q as %s", tc.name, name, tc.kind)
			}

			m := &Model{kqw: map[string]*kQuantTensor{name: quantizeKQuantFromRaw(raw, out, in, tc.kind)}}
			x := make([]float32, in)
			for i := range x {
				x[i] = float32(i%7) - 3
			}
			got := m.residentMatRows(name, x, out, in)
			want := kQuantMatRows(m.kqw[name], x)
			for o := 0; o < out; o++ {
				if got[o] != want[o] {
					t.Fatalf("row %d: residentMatRows=%v, kQuantMatRows=%v (dispatch mismatch)", o, got[o], want[o])
				}
			}
		})
	}
}

// fak-test:runtime fast est=1ms
func TestIQ4NLDequantGolden(t *testing.T) {
	blk := make([]byte, iq4nlBlockBytes)
	binary.LittleEndian.PutUint16(blk[0:], 0x4000)
	for j := 0; j < 16; j++ {
		blk[2+j] = 0x1F
	}
	dst := make([]float32, iq4nlBlockWeights)
	kQuantDequantSuperBlock(dst, blk, kindIQ4NL)
	for j := 0; j < 16; j++ {
		if dst[j] != 226 || dst[j+16] != -208 {
			t.Fatalf("weight %d/%d = %v/%v, want 226/-208", j, j+16, dst[j], dst[j+16])
		}
	}
	if kindIQ4NL.blockBytes() != 18 || kindIQ4NL.blockWeights() != 32 || kindIQ4NL.String() != "IQ4_NL" {
		t.Fatal("IQ4_NL block geometry")
	}
}
