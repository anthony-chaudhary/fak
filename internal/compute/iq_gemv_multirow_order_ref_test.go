package compute

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"
)

// CPU order reference for k_iq2xs_gemv_multi and k_iq1m_gemv_multi (cuda/iq_gemv_multirow.cuh).
// It reproduces the kernel's lane mapping (lane*8 + sb*256 for the eight activations a lane
// reads), the per-super-block accumulation, and the shfl_down(16,8,4,2,1) tree that folds the
// 32 lane partials. The weights are the verbatim dequant, so this checks order and mapping
// only, within float tolerance. The G4 bytes.Equal witnesses are the authority on bits.

// multirowRefTree folds 32 lane partials with the shfl_down 16,8,4,2,1 tree; lane 0 holds the sum.
func multirowRefTree(lanes [32]float32) float32 {
	v := lanes
	for delta := 16; delta > 0; delta >>= 1 {
		for lane := 0; lane < 32; lane++ {
			if lane+delta < 32 {
				v[lane] += v[lane+delta]
			}
		}
	}
	return v[0]
}

// multirowRefLaneSums accumulates one dequantized row against one activation vector, lane by
// lane, in the kernel's order: for each super-block the lane's eight weights, then the sum.
func multirowRefLaneSums(w, x []float32, in int, lanes *[32]float32) {
	nsb := in / 256
	for lane := 0; lane < 32; lane++ {
		var sum float32
		for sb := 0; sb < nsb; sb++ {
			var part float32
			for j := 0; j < 8; j++ {
				idx := sb*256 + lane*8 + j
				part = float32(math.FMA(float64(w[idx]), float64(x[idx]), float64(part)))
			}
			sum += part
		}
		lanes[lane] = sum
	}
}

// multirowRefRaw fills a finite raw i-quant payload: IQ2_XS blocks get f16 d = 1.0, IQ1_M blocks
// get a f16 super-scale of 1.0 spread over the four scale-word nibbles.
func multirowRefRaw(dt Dtype, out, in int, seed int64) []byte {
	bb, _ := RawIQBlockBytes(dt)
	rng := rand.New(rand.NewSource(seed))
	raw := make([]byte, out*(in/256)*bb)
	rng.Read(raw)
	for base := 0; base < len(raw); base += bb {
		blk := raw[base : base+bb]
		switch dt {
		case IQ2_XS:
			binary.LittleEndian.PutUint16(blk[0:], 0x3c00)
		case IQ1_M:
			const d = uint16(0x3c00)
			for i := 0; i < 4; i++ {
				w := binary.LittleEndian.Uint16(blk[48+2*i:])&0x0fff | (d>>(4*uint(i))&0xf)<<12
				binary.LittleEndian.PutUint16(blk[48+2*i:], w)
			}
		}
	}
	return raw
}

func TestMultiRowOrderRefTreeIsShflDown(t *testing.T) {
	var ones [32]float32
	for i := range ones {
		ones[i] = 1
	}
	if got := multirowRefTree(ones); got != 32 {
		t.Fatalf("tree of 32 ones = %v, want 32", got)
	}
	var lane0 [32]float32
	lane0[0] = 5
	if got := multirowRefTree(lane0); got != 5 {
		t.Fatalf("tree with only lane 0 set = %v, want 5", got)
	}
}

func TestMultiRowOrderRefMatchesDotWithinTolerance(t *testing.T) {
	const out, in, P = 12, 512, 3
	for _, dt := range []Dtype{IQ2_XS, IQ1_M} {
		raw := multirowRefRaw(dt, out, in, 0x2c0de)
		w := DequantRawIQ(dt, out, in, raw)
		x := make([]float32, P*in)
		for i := range x {
			x[i] = float32(math.Sin(float64(i)*0.013)) * 0.5
		}
		for tok := 0; tok < P; tok++ {
			xr := x[tok*in : (tok+1)*in]
			for o := 0; o < out; o++ {
				var lanes [32]float32
				multirowRefLaneSums(w[o*in:(o+1)*in], xr, in, &lanes)
				got := float64(multirowRefTree(lanes))
				var want float64
				for i := 0; i < in; i++ {
					want += float64(w[o*in+i]) * float64(xr[i])
				}
				if math.Abs(got-want) > 1e-3*(1+math.Abs(want)) {
					t.Fatalf("%s row %d out %d: order ref %v, dot %v", dt.String(), tok, o, got, want)
				}
			}
		}
	}
}
