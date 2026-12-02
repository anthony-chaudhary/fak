package compute

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/kquantbits"
)

// CPU shape/order reference for k_iq2xxs_gemv and k_iq2xxs_gemv_multi (cuda/iq_gemv_multirow.cuh).
// It reproduces the lane mapping (ib32 = lane>>2, l = lane&3), the per-super-block fmaf chain, and the
// shfl_down(16,8,4,2,1) tree in float32. It is an order check only: CPU fmaf via float64 FMA is not a
// proof of the device bits. The G4 bytes.Equal witness is the authority.

func iq2xxsRefFMA(a, b, c float32) float32 {
	return float32(math.FMA(float64(a), float64(b), float64(c)))
}

// iq2xxsRefLaneSums returns the 32 per-lane partial sums for one weight row against one x vector.
func iq2xxsRefLaneSums(raw []byte, x []float32, in int, lanes *[32]float32) {
	nsb := in / 256
	for lane := 0; lane < 32; lane++ {
		ib32, l := lane>>2, lane&3
		var sum float32
		for sb := 0; sb < nsb; sb++ {
			blk := raw[sb*iq2xxsSuperBlock : (sb+1)*iq2xxsSuperBlock]
			d := math.Float32frombits(kquantbits.F16BitsToF32Bits(binary.LittleEndian.Uint16(blk[0:])))
			qs := blk[2:]
			aux0 := binary.LittleEndian.Uint32(qs[8*ib32:])
			aux1 := binary.LittleEndian.Uint32(qs[8*ib32+4:])
			gidx := byte(aux0 >> uint(8*l))
			db := d * (0.5 + float32(aux1>>28)) * 0.25
			signs := ksignsIQ2XS[(aux1>>uint(7*l))&127]
			grid := iq2xxsGrid[gidx]
			xs := x[sb*256+lane*8:]
			var part float32
			for j := 0; j < 8; j++ {
				v := float32(byte(grid >> uint(8*j)))
				if signs&(1<<uint(j)) != 0 {
					v = -v
				}
				part = iq2xxsRefFMA(v, xs[j], part)
			}
			sum = iq2xxsRefFMA(db, part, sum)
		}
		lanes[lane] = sum
	}
}

// iq2xxsRefShflTree folds the lane sums with shfl_down(16,8,4,2,1); lane 0 holds the result.
func iq2xxsRefShflTree(lanes [32]float32) float32 {
	for delta := 16; delta > 0; delta >>= 1 {
		var next [32]float32
		for lane := 0; lane < 32; lane++ {
			other := lanes[lane]
			if lane+delta < 32 {
				other = lanes[lane+delta]
			}
			next[lane] = lanes[lane] + other
		}
		lanes = next
	}
	return lanes[0]
}

// iq2xxsReductionRefRow is the P=1 reference for one output row.
func iq2xxsReductionRefRow(raw []byte, x []float32, in int) float32 {
	var lanes [32]float32
	iq2xxsRefLaneSums(raw, x, in, &lanes)
	return iq2xxsRefShflTree(lanes)
}

// iq2xxsReductionRefMulti mirrors k_iq2xxs_gemv_multi: the weight row is walked once, and every
// activation row t accumulates against the same decoded group before the shuffle tree.
func iq2xxsReductionRefMulti(raw []byte, X [][]float32, in int) []float32 {
	P := len(X)
	nsb := in / 256
	lanes := make([][32]float32, P)
	for lane := 0; lane < 32; lane++ {
		ib32, l := lane>>2, lane&3
		sums := make([]float32, P)
		for sb := 0; sb < nsb; sb++ {
			blk := raw[sb*iq2xxsSuperBlock : (sb+1)*iq2xxsSuperBlock]
			d := math.Float32frombits(kquantbits.F16BitsToF32Bits(binary.LittleEndian.Uint16(blk[0:])))
			qs := blk[2:]
			aux0 := binary.LittleEndian.Uint32(qs[8*ib32:])
			aux1 := binary.LittleEndian.Uint32(qs[8*ib32+4:])
			db := d * (0.5 + float32(aux1>>28)) * 0.25
			signs := ksignsIQ2XS[(aux1>>uint(7*l))&127]
			grid := iq2xxsGrid[byte(aux0>>uint(8*l))]
			for t := 0; t < P; t++ {
				xs := X[t][sb*256+lane*8:]
				var part float32
				for j := 0; j < 8; j++ {
					v := float32(byte(grid >> uint(8*j)))
					if signs&(1<<uint(j)) != 0 {
						v = -v
					}
					part = iq2xxsRefFMA(v, xs[j], part)
				}
				sums[t] = iq2xxsRefFMA(db, part, sums[t])
			}
		}
		for t := 0; t < P; t++ {
			lanes[t][lane] = sums[t]
		}
	}
	out := make([]float32, P)
	for t := 0; t < P; t++ {
		out[t] = iq2xxsRefShflTree(lanes[t])
	}
	return out
}

func iq2xxsRefRandomRow(rng *rand.Rand, in int) []byte {
	raw := make([]byte, (in/256)*iq2xxsSuperBlock)
	for sb := 0; sb < in/256; sb++ {
		blk := raw[sb*iq2xxsSuperBlock:]
		binary.LittleEndian.PutUint16(blk, uint16(0x3C00+rng.Intn(0x0200))) // small positive f16 scale
		rng.Read(blk[2:iq2xxsSuperBlock])
	}
	return raw
}

func iq2xxsRefRandomX(rng *rand.Rand, in int) []float32 {
	x := make([]float32, in)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	return x
}

func TestIQ2XXSRefMultiRowOrderInvariance(t *testing.T) {
	rng := rand.New(rand.NewSource(20261130))
	const in = 512
	for trial := 0; trial < 8; trial++ {
		raw := iq2xxsRefRandomRow(rng, in)
		X := [][]float32{iq2xxsRefRandomX(rng, in), iq2xxsRefRandomX(rng, in), iq2xxsRefRandomX(rng, in)}
		multi := iq2xxsReductionRefMulti(raw, X, in)
		for tt := range X {
			single := iq2xxsReductionRefRow(raw, X[tt], in)
			if math.Float32bits(multi[tt]) != math.Float32bits(single) {
				t.Fatalf("trial %d row %d: P=3 reference %v != independent P=1 reference %v", trial, tt, multi[tt], single)
			}
		}
	}
}

func TestIQ2XXSRefMatchesRowDotWithinOrderTolerance(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	const in = 768
	raw := iq2xxsRefRandomRow(rng, in)
	x := iq2xxsRefRandomX(rng, in)
	ref := iq2xxsReductionRefRow(raw, x, in)
	scratch := make([]float32, 256)
	base := iq2xxsRowDot(raw, x, scratch)
	// Different summation order only: agreement is to a few ulps of the accumulated magnitude.
	var mag float64
	for _, v := range x {
		mag += math.Abs(float64(v))
	}
	if diff := math.Abs(float64(ref) - float64(base)); diff > 1e-4*mag+1e-6 {
		t.Fatalf("lane-order reference %v diverges from row dot %v by %g", ref, base, diff)
	}
}

func TestIQ2XXSRefSingleRowIsStableAcrossCalls(t *testing.T) {
	rng := rand.New(rand.NewSource(99))
	const in = 256
	raw := iq2xxsRefRandomRow(rng, in)
	x := iq2xxsRefRandomX(rng, in)
	a := iq2xxsReductionRefRow(raw, x, in)
	b := iq2xxsReductionRefRow(raw, x, in)
	if math.Float32bits(a) != math.Float32bits(b) {
		t.Fatalf("reference not deterministic: %v vs %v", a, b)
	}
}
