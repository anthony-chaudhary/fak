package model

import (
	"encoding/binary"
	"fmt"
	"math"
)

// The packed host GEMV computes graded spilled experts that would otherwise run on the device. The
// climb requires exact greedy parity with the device route, so for IQ2_XXS the host reproduces the
// device kernel's arithmetic, not just its rounding points. The f32 dequant-then-fdot order matched
// the host f32 triple, but on G4 it diverged from the device route on the France prompt.
//
// The device kernel is k_iq2xxs_gemv (internal/compute/cuda/iq_gemv.cuh), selected by the CUDA
// MatMul for an IQ2_XXS weight at P=1. It uses one warp per output row. Lane = 4*ib32 + l owns
// weights [lane*8, lane*8+8) of every 256-wide super-block. For each super-block, in order:
//
//	part = fmaf(v_j, x_j, part)  for j = 0..7, from part = 0
//	sum  = fmaf(db, part, sum)   with db = d*(0.5+aux1>>28)*0.25
//
// The lanes are then reduced with __shfl_down_sync at deltas 16, 8, 4, 2, 1, and lane 0 holds the
// row. The activation stays f32 (no q8_1). Every multiply-add is an explicit fmaf, so nvcc's
// --fmad setting cannot change it. fma32 below is a correctly rounded float32 fmaf, so
// iq2xxsDeviceOrderRowDot is bit-exact with that kernel.

// fma32 returns a*b+c rounded once to float32, as CUDA fmaf does. The product of two float32 values
// is exact in float64. The float64 sum is rounded to odd, which leaves enough guard bits
// (53 >= 24+2) for the final float32 conversion to round correctly. math.FMA rounds to float64
// first, so converting its result to float32 would double-round.
func fma32(a, b, c float32) float32 {
	p := float64(a) * float64(b)
	cc := float64(c)
	s := p + cc
	if math.IsInf(s, 0) || math.IsNaN(s) {
		return float32(s)
	}
	bb := s - p
	e := (p - (s - bb)) + (cc - bb) // TwoSum: p + cc == s + e exactly
	if e != 0 && math.Float64bits(s)&1 == 0 {
		s = math.Nextafter(s, math.Copysign(math.Inf(1), e))
	}
	return float32(s)
}

// iq2xxsDeviceOrderRowDot is one k_iq2xxs_gemv output: row is in/256 IQ2_XXS super-blocks of 66
// bytes and x is the f32 activation of length in.
func iq2xxsDeviceOrderRowDot(row []byte, x []float32) float32 {
	const sbBytes = 66
	nsb := len(row) / sbBytes
	if nsb*sbBytes != len(row) || len(x) != nsb*qkK {
		panic(fmt.Sprintf("model: IQ2_XXS device-order row: %d bytes for %d inputs", len(row), len(x)))
	}
	var lanes [32]float32
	for sb := 0; sb < nsb; sb++ {
		blk := row[sb*sbBytes : (sb+1)*sbBytes]
		d := iq12F16At(blk, 0)
		xs := x[sb*qkK : (sb+1)*qkK]
		for lane := 0; lane < 32; lane++ {
			ib32, l := lane>>2, lane&3
			gidx := blk[2+8*ib32+l]
			aux1 := binary.LittleEndian.Uint32(blk[2+8*ib32+4:])
			db := d * (0.5 + float32(aux1>>28)) * 0.25
			signs := ksignsIQ2XS[(aux1>>uint(7*l))&127]
			grid := iq2XXSGrid[gidx]
			xl := xs[lane*8 : lane*8+8]
			var part float32
			for j := 0; j < 8; j++ {
				v := float32(byte(grid >> uint(8*j)))
				if signs&(1<<uint(j)) != 0 {
					v = -v
				}
				part = fma32(v, xl[j], part)
			}
			lanes[lane] = fma32(db, part, lanes[lane])
		}
	}
	// __shfl_down_sync: lane i adds lane i+delta. Writes go to i < delta and reads come from
	// i+delta >= delta, so in-place order is safe; only lane 0 is consumed.
	for delta := 16; delta > 0; delta >>= 1 {
		for i := 0; i < delta; i++ {
			lanes[i] += lanes[i+delta]
		}
	}
	return lanes[0]
}

// hostPackedDeviceOrderKind reports whether the packed host GEMV reproduces the device kernel for
// kind bit for bit. Only IQ2_XXS does today; other kinds keep the f32 dequant-then-fdot order.
func hostPackedDeviceOrderKind(kind kQuantKind) bool { return kind == kindIQ2XXS }

// hostPackedDeviceOrderQuant is hostPackedDeviceOrderKind for a checkpoint-tier encoding.
func hostPackedDeviceOrderQuant(q ExpertCheckpointQuant) bool { return q == ExpertCheckpointIQ2XXS }

// deviceOrderHostExpert reports whether the routed-expert projection name, and every other
// projection the tier indexes for the same layer, can be host-computed bit-exactly with the device
// route. The whole layer must qualify, because a gate/up seam that declines sends the whole expert
// to the host triple, down included. A layer with any overlaid projection does not qualify,
// because the packed plan declines overlays and the f32 triple is not device-exact.
func (t *ExpertCheckpointTier) deviceOrderHostExpert(name string) bool {
	if t == nil {
		return false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	e, ok := t.index[name]
	if !ok || t.overlays[e.fused] != nil {
		return false
	}
	if t.deviceOrderLayers == nil || t.deviceOrderIndexed != len(t.index) || t.deviceOrderOverlays != len(t.overlays) {
		layers := make(map[int]bool)
		for _, x := range t.index {
			exact := hostPackedDeviceOrderQuant(x.quant) && t.overlays[x.fused] == nil
			if prev, seen := layers[x.layer]; seen {
				exact = exact && prev
			}
			layers[x.layer] = exact
		}
		t.deviceOrderLayers, t.deviceOrderIndexed, t.deviceOrderOverlays = layers, len(t.index), len(t.overlays)
	}
	return t.deviceOrderLayers[e.layer]
}
