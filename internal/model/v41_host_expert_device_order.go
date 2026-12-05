package model

import (
	"encoding/binary"
	"fmt"
	"math"
)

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
	for delta := 16; delta > 0; delta >>= 1 {
		for i := 0; i < delta; i++ {
			lanes[i] += lanes[i+delta]
		}
	}
	return lanes[0]
}

func hostPackedDeviceOrderKind(kind kQuantKind) bool { return kind == kindIQ2XXS }

// hostPackedDeviceOrderQuant is hostPackedDeviceOrderKind for a checkpoint-tier encoding.
func hostPackedDeviceOrderQuant(q ExpertCheckpointQuant) bool { return q == ExpertCheckpointIQ2XXS }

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
