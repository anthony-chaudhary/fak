package model

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestQuantizeQ8MatchesIndependentBlockReference(t *testing.T) {
	const out, in = 3, 4 * qBlk
	w := make([]float32, out*in)
	for o := 0; o < out; o++ {
		for i := 0; i < in; i++ {
			blk := i / qBlk
			switch {
			case blk == 1 && o == 0:
			case blk == 2:
				w[o*in+i] = float32(o+1) * 0.5 * float32((i%qBlk)-16)
			default:
				w[o*in+i] = float32((i*37+o*11)%251-125) * 0.017
			}
		}
	}

	qt := quantizeQ8(w, out, in)
	if qt.out != out || qt.in != in || qt.nblk != in/qBlk {
		t.Fatalf("quantizeQ8 shape = (out %d, in %d, nblk %d), want (%d, %d, %d)",
			qt.out, qt.in, qt.nblk, out, in, in/qBlk)
	}
	if len(qt.q) != out*in || len(qt.d) != out*qt.nblk {
		t.Fatalf("quantizeQ8 storage = (codes %d, scales %d), want (%d, %d)",
			len(qt.q), len(qt.d), out*in, out*qt.nblk)
	}

	nonZeroBlocks := 0
	for o := 0; o < out; o++ {
		for b := 0; b < qt.nblk; b++ {
			blk := w[o*in+b*qBlk : o*in+(b+1)*qBlk]
			var amax float32
			for _, v := range blk {
				if v < 0 {
					v = -v
				}
				if v > amax {
					amax = v
				}
			}
			wantD := amax / 127
			if got := qt.d[o*qt.nblk+b]; math.Float32bits(got) != math.Float32bits(wantD) {
				t.Fatalf("row %d block %d: scale = %v (bits %#x), want %v (bits %#x)",
					o, b, got, math.Float32bits(got), wantD, math.Float32bits(wantD))
			}
			if wantD == 0 {
				for i := 0; i < qBlk; i++ {
					if got := qt.q[o*in+b*qBlk+i]; got != 0 {
						t.Fatalf("row %d block %d elem %d: zero block encoded code %d, want 0", o, b, i, got)
					}
				}
				continue
			}
			nonZeroBlocks++
			inv := float32(1.0) / wantD
			for i := 0; i < qBlk; i++ {
				prod := blk[i] * inv
				r := math.Round(float64(prod))
				if r > 127 {
					r = 127
				}
				if r < -127 {
					r = -127
				}
				if got, want := qt.q[o*in+b*qBlk+i], int8(r); got != want {
					t.Fatalf("row %d block %d elem %d: code = %d, want %d (x=%v d=%v)",
						o, b, i, got, want, blk[i], wantD)
				}
			}
		}
	}
	if nonZeroBlocks == 0 {
		t.Fatal("witness is vacuous: no non-zero block was quantized")
	}
}

func TestNewQ8TensorAllocatesZeroedStorage(t *testing.T) {
	const out, in, nblk = 2, 96, 24 // nblk deliberately != in/qBlk (= 3)
	qt := newQ8Tensor(out, in, nblk)
	if qt.out != out || qt.in != in || qt.nblk != nblk {
		t.Fatalf("newQ8Tensor dims = (%d, %d, %d), want (%d, %d, %d)", qt.out, qt.in, qt.nblk, out, in, nblk)
	}
	if len(qt.q) != out*in || len(qt.d) != out*nblk {
		t.Fatalf("newQ8Tensor storage = (codes %d, scales %d), want (%d, %d)",
			len(qt.q), len(qt.d), out*in, out*nblk)
	}
	for i, c := range qt.q {
		if c != 0 {
			t.Fatalf("code %d = %d, want 0", i, c)
		}
	}
	for i, d := range qt.d {
		if d != 0 {
			t.Fatalf("scale %d = %v, want 0", i, d)
		}
	}
	if qt.accelF32 != nil {
		t.Fatalf("accelF32 = %v, want nil until q8PrepareAccelWeight runs", qt.accelF32)
	}
}

func TestDecodeGroupIdxWordsSignExtendsPerWidth(t *testing.T) {
	want := []int{0, 1, 7, -1, -7, 2147483647}

	b32 := make([]byte, len(want)*4)
	for i, v := range want {
		binary.LittleEndian.PutUint32(b32[i*4:], uint32(int32(v)))
	}
	got32 := make([]int, len(want))
	decodeGroupIdxWords(got32, b32, 4)
	for i := range want {
		if got32[i] != want[i] {
			t.Fatalf("width 4: out[%d] = %d, want %d", i, got32[i], want[i])
		}
	}

	b64 := make([]byte, len(want)*8)
	for i, v := range want {
		binary.LittleEndian.PutUint64(b64[i*8:], uint64(int64(v)))
	}
	got64 := make([]int, len(want))
	decodeGroupIdxWords(got64, b64, 8)
	for i := range want {
		if got64[i] != want[i] {
			t.Fatalf("width 8: out[%d] = %d, want %d", i, got64[i], want[i])
		}
	}

	strided := make([]int, len(want))
	decodeGroupIdxWords(strided, b64, 4)
	same := true
	for i := range want {
		if strided[i] != want[i] {
			same = false
			break
		}
	}
	if same {
		t.Fatal("witness is vacuous: width 4 and width 8 decoded the 64-bit buffer identically")
	}
}
