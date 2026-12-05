package compute

import (
	"encoding/binary"
	"fmt"
	"math"
)

type CascadeSuffixFormat int

const (
	CascadeSuffixFP8E4M3 CascadeSuffixFormat = iota
	CascadeSuffixQ8_0
)

func (f CascadeSuffixFormat) String() string {
	switch f {
	case CascadeSuffixFP8E4M3:
		return "fp8_e4m3"
	case CascadeSuffixQ8_0:
		return "q8_0"
	default:
		return fmt.Sprintf("unknown(%d)", int(f))
	}
}

const (
	Cascade2DMinBM        = 16
	Cascade2DMaxBM        = 32
	Cascade2DQ8_0BlockLen = 32
	Cascade2DQ8_0BlockB   = 34
	cascadeFP8E4M3Max     = 448.0
)

type Cascade2DConfig struct {
	ConcurrentAgents   int
	PrefixTokens       int
	SuffixTokens       int
	NumHeads           int
	NumKVHeads         int
	HeadDim            int
	NumLayers          int
	QueryTileBM        int
	PrefixTileP        int
	PrefixSplits       int
	SuffixFormat       CascadeSuffixFormat
	PrefixBytesPerElem int
}

type Cascade2DTileSchedule struct {
	QueryTileBM              int
	PrefixTileP              int
	PrefixSplits             int
	NumQueryTiles            int
	UntiledPrefixHBMReads    int
	TiledPrefixHBMReads      int
	PrefixHBMReadsSavedRatio float64
	PerAgentSuffixBytes      int64
	TotalSuffixBytes         int64
	SharedPrefixBytes        int64
	ScratchBytes             int64
	EstimatedVRAMBytes       int64
}

func PlanCascade2D(cfg Cascade2DConfig) (Cascade2DTileSchedule, error) {
	if cfg.ConcurrentAgents < 1 {
		return Cascade2DTileSchedule{}, fmt.Errorf("cascade 2d: ConcurrentAgents=%d must be >= 1", cfg.ConcurrentAgents)
	}
	if cfg.PrefixTokens < 0 || cfg.SuffixTokens < 0 {
		return Cascade2DTileSchedule{}, fmt.Errorf("cascade 2d: negative token count prefix=%d suffix=%d", cfg.PrefixTokens, cfg.SuffixTokens)
	}
	if cfg.NumHeads < 1 || cfg.NumKVHeads < 1 || cfg.NumHeads%cfg.NumKVHeads != 0 {
		return Cascade2DTileSchedule{}, fmt.Errorf("cascade 2d: invalid head geometry heads=%d kvHeads=%d", cfg.NumHeads, cfg.NumKVHeads)
	}
	if cfg.HeadDim < 1 || cfg.HeadDim%Cascade2DQ8_0BlockLen != 0 {
		return Cascade2DTileSchedule{}, fmt.Errorf("cascade 2d: HeadDim=%d must be positive multiple of %d", cfg.HeadDim, Cascade2DQ8_0BlockLen)
	}
	layers := cfg.NumLayers
	if layers <= 0 {
		layers = 1
	}
	bm := cfg.QueryTileBM
	if bm == 0 {
		if cfg.ConcurrentAgents >= Cascade2DMaxBM {
			bm = Cascade2DMaxBM
		} else {
			bm = Cascade2DMinBM
		}
	}
	if bm < Cascade2DMinBM || bm > Cascade2DMaxBM {
		return Cascade2DTileSchedule{}, fmt.Errorf("cascade 2d: QueryTileBM=%d must be in [%d, %d]", bm, Cascade2DMinBM, Cascade2DMaxBM)
	}
	tileP := cfg.PrefixTileP
	if tileP <= 0 {
		tileP = 16
	}
	splits := cfg.PrefixSplits
	if splits <= 0 {
		splits = 16
	}
	prefBPE := cfg.PrefixBytesPerElem
	if prefBPE <= 0 {
		prefBPE = 2
	}

	numQTiles := (cfg.ConcurrentAgents + bm - 1) / bm
	untiledReads := cfg.ConcurrentAgents * cfg.NumKVHeads * layers
	tiledReads := numQTiles * cfg.NumKVHeads * layers
	ratio := 1.0
	if tiledReads > 0 {
		ratio = float64(untiledReads) / float64(tiledReads)
	}

	perTokenKVBytes := int64(0)
	switch cfg.SuffixFormat {
	case CascadeSuffixFP8E4M3:
		perTokenKVBytes = int64(2) * int64(cfg.NumKVHeads) * int64(cfg.HeadDim+4)
	case CascadeSuffixQ8_0:
		blocksPerHead := cfg.HeadDim / Cascade2DQ8_0BlockLen
		perTokenKVBytes = int64(2) * int64(cfg.NumKVHeads) * int64(blocksPerHead*Cascade2DQ8_0BlockB)
	default:
		return Cascade2DTileSchedule{}, fmt.Errorf("cascade 2d: unsupported suffix format %v", cfg.SuffixFormat)
	}

	perAgentSuffix := int64(layers) * int64(cfg.SuffixTokens) * perTokenKVBytes
	totalSuffix := int64(cfg.ConcurrentAgents) * perAgentSuffix
	sharedPrefix := int64(layers) * int64(cfg.PrefixTokens) * int64(2*cfg.NumKVHeads*cfg.HeadDim) * int64(prefBPE)
	scratch := int64(cfg.ConcurrentAgents) * int64(cfg.NumHeads) * int64(splits) * int64(cfg.HeadDim+2) * 4

	return Cascade2DTileSchedule{
		QueryTileBM:              bm,
		PrefixTileP:              tileP,
		PrefixSplits:             splits,
		NumQueryTiles:            numQTiles,
		UntiledPrefixHBMReads:    untiledReads,
		TiledPrefixHBMReads:      tiledReads,
		PrefixHBMReadsSavedRatio: ratio,
		PerAgentSuffixBytes:      perAgentSuffix,
		TotalSuffixBytes:         totalSuffix,
		SharedPrefixBytes:        sharedPrefix,
		ScratchBytes:             scratch,
		EstimatedVRAMBytes:       sharedPrefix + totalSuffix + scratch,
	}, nil
}

func EncodeFP8E4M3(x float32) uint8 {
	if math.IsNaN(float64(x)) {
		return 0x00
	}
	if x >= cascadeFP8E4M3Max {
		return 0x7E
	}
	if x <= -cascadeFP8E4M3Max {
		return 0xFE
	}
	bits := math.Float32bits(x)
	sign := uint8((bits >> 24) & 0x80)
	mag := bits & 0x7FFFFFFF
	if mag == 0 {
		return sign
	}
	exp := int((mag>>23)&0xFF) - 127
	if exp >= -6 {
		frac := mag & 0x7FFFFF
		m := frac >> 20
		rem := frac & 0xFFFFF
		if rem > 0x80000 || (rem == 0x80000 && (m&1) != 0) {
			m++
		}
		e := exp + 7
		if m == 8 {
			m = 0
			e++
		}
		if e > 15 || (e == 15 && m > 6) {
			return sign | 0x7E
		}
		return sign | uint8(e<<3) | uint8(m)
	}
	q := math.Float32frombits(mag) * 512.0
	m := uint32(q)
	r := q - float32(m)
	if r > 0.5 || (r == 0.5 && (m&1) != 0) {
		m++
	}
	if m >= 8 {
		return sign | 0x08
	}
	return sign | uint8(m)
}

func DecodeFP8E4M3(b uint8) float32 {
	sign := uint32(b&0x80) << 24
	e := uint32(b>>3) & 0xF
	m := uint32(b) & 0x7
	if e == 0 {
		v := float32(m) * (1.0 / 512.0)
		if sign != 0 {
			return -v
		}
		return v
	}
	if e == 15 && m == 7 {
		return float32(math.NaN())
	}
	return math.Float32frombits(sign | ((e + 120) << 23) | (m << 20))
}

func QuantizeFP8E4M3Row(src []float32, dst []uint8) float32 {
	var amax float32
	for _, v := range src {
		av := float32(math.Abs(float64(v)))
		if av > amax {
			amax = av
		}
	}
	if amax < 1e-30 {
		for i := range src {
			dst[i] = 0
		}
		return 0
	}
	scale := amax / cascadeFP8E4M3Max
	inv := 1.0 / scale
	for i, v := range src {
		dst[i] = EncodeFP8E4M3(v * inv)
	}
	return scale
}

func DequantizeFP8E4M3Row(src []uint8, scale float32, dst []float32) {
	for i, b := range src {
		dst[i] = DecodeFP8E4M3(b) * scale
	}
}

func cascade2DF32ToF16Bits(f float32) uint16 {
	if math.IsNaN(float64(f)) {
		return 0x7E00
	}
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xFF) - 127 + 15
	mant := bits & 0x7FFFFF
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		mant = (mant | 0x800000) >> uint(1-exp)
		return sign | uint16((mant+0x1000)>>13)
	}
	if exp >= 31 {
		return sign | 0x7C00
	}
	return sign | uint16(exp<<10) | uint16((mant+0x1000)>>13)
}

func cascade2DF16BitsToF32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32(h>>10) & 0x1F
	mant := uint32(h & 0x3FF)
	if exp == 0 {
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		v := float32(mant) * (1.0 / float32(1<<24))
		if sign != 0 {
			return -v
		}
		return v
	}
	if exp == 31 {
		return math.Float32frombits(sign | 0x7F800000 | (mant << 13))
	}
	return math.Float32frombits(sign | ((exp + 112) << 23) | (mant << 13))
}

func QuantizeQ8_0Row(src []float32, dst []byte) error {
	if len(src)%Cascade2DQ8_0BlockLen != 0 {
		return fmt.Errorf("q8_0 quantize: len=%d must be multiple of %d", len(src), Cascade2DQ8_0BlockLen)
	}
	nb := len(src) / Cascade2DQ8_0BlockLen
	if len(dst) < nb*Cascade2DQ8_0BlockB {
		return fmt.Errorf("q8_0 quantize: dst len=%d < %d", len(dst), nb*Cascade2DQ8_0BlockB)
	}
	for b := 0; b < nb; b++ {
		blk := src[b*Cascade2DQ8_0BlockLen : (b+1)*Cascade2DQ8_0BlockLen]
		out := dst[b*Cascade2DQ8_0BlockB : (b+1)*Cascade2DQ8_0BlockB]
		var amax float32
		for _, v := range blk {
			av := float32(math.Abs(float64(v)))
			if av > amax {
				amax = av
			}
		}
		d := amax / 127.0
		binary.LittleEndian.PutUint16(out[0:2], cascade2DF32ToF16Bits(d))
		var inv float32
		if d > 0 {
			inv = 1.0 / d
		}
		for i, v := range blk {
			q := int(math.Round(float64(v * inv)))
			if q > 127 {
				q = 127
			} else if q < -127 {
				q = -127
			}
			out[2+i] = byte(int8(q))
		}
	}
	return nil
}

func DequantizeQ8_0Row(src []byte, dst []float32) error {
	if len(dst)%Cascade2DQ8_0BlockLen != 0 {
		return fmt.Errorf("q8_0 dequantize: dst len=%d must be multiple of %d", len(dst), Cascade2DQ8_0BlockLen)
	}
	nb := len(dst) / Cascade2DQ8_0BlockLen
	if len(src) < nb*Cascade2DQ8_0BlockB {
		return fmt.Errorf("q8_0 dequantize: src len=%d < %d", len(src), nb*Cascade2DQ8_0BlockB)
	}
	for b := 0; b < nb; b++ {
		in := src[b*Cascade2DQ8_0BlockB : (b+1)*Cascade2DQ8_0BlockB]
		out := dst[b*Cascade2DQ8_0BlockLen : (b+1)*Cascade2DQ8_0BlockLen]
		d := cascade2DF16BitsToF32(binary.LittleEndian.Uint16(in[0:2]))
		for i := 0; i < Cascade2DQ8_0BlockLen; i++ {
			out[i] = float32(int8(in[2+i])) * d
		}
	}
	return nil
}

type Cascade2DQuantizedSuffix struct {
	Format  CascadeSuffixFormat
	Agents  int
	Suffix  int
	KVHeads int
	HeadDim int
	FP8K    []uint8
	FP8V    []uint8
	ScaleK  []float32
	ScaleV  []float32
	Q8K     []byte
	Q8V     []byte
}

func QuantizeCascadeSuffixKV(fmtKind CascadeSuffixFormat, agents, suffix, kvHeads, headDim int, k, v []float32) (*Cascade2DQuantizedSuffix, error) {
	if headDim%Cascade2DQ8_0BlockLen != 0 {
		return nil, fmt.Errorf("cascade suffix quant: headDim=%d must be multiple of %d", headDim, Cascade2DQ8_0BlockLen)
	}
	rows := agents * suffix * kvHeads
	out := &Cascade2DQuantizedSuffix{
		Format:  fmtKind,
		Agents:  agents,
		Suffix:  suffix,
		KVHeads: kvHeads,
		HeadDim: headDim,
	}
	switch fmtKind {
	case CascadeSuffixFP8E4M3:
		out.FP8K = make([]uint8, rows*headDim)
		out.FP8V = make([]uint8, rows*headDim)
		out.ScaleK = make([]float32, rows)
		out.ScaleV = make([]float32, rows)
		for r := 0; r < rows; r++ {
			off := r * headDim
			out.ScaleK[r] = QuantizeFP8E4M3Row(k[off:off+headDim], out.FP8K[off:off+headDim])
			out.ScaleV[r] = QuantizeFP8E4M3Row(v[off:off+headDim], out.FP8V[off:off+headDim])
		}
	case CascadeSuffixQ8_0:
		rowBytes := (headDim / Cascade2DQ8_0BlockLen) * Cascade2DQ8_0BlockB
		out.Q8K = make([]byte, rows*rowBytes)
		out.Q8V = make([]byte, rows*rowBytes)
		for r := 0; r < rows; r++ {
			fOff := r * headDim
			bOff := r * rowBytes
			if err := QuantizeQ8_0Row(k[fOff:fOff+headDim], out.Q8K[bOff:bOff+rowBytes]); err != nil {
				return nil, err
			}
			if err := QuantizeQ8_0Row(v[fOff:fOff+headDim], out.Q8V[bOff:bOff+rowBytes]); err != nil {
				return nil, err
			}
		}
	default:
		return nil, fmt.Errorf("cascade suffix quant: unsupported format %v", fmtKind)
	}
	return out, nil
}

func Cascade2DAttendCPU(
	q []float32,
	prefK, prefV []float32,
	suf *Cascade2DQuantizedSuffix,
	agents, prefLen, sufLen, heads, kvHeads, headDim, bm int,
	scale float32,
) ([]float32, error) {
	if bm < Cascade2DMinBM || bm > Cascade2DMaxBM {
		return nil, fmt.Errorf("cascade 2d cpu: bm=%d out of [%d,%d]", bm, Cascade2DMinBM, Cascade2DMaxBM)
	}
	if heads <= 0 || kvHeads <= 0 || headDim <= 0 || agents < 0 || prefLen < 0 || sufLen < 0 {
		return nil, fmt.Errorf("cascade 2d cpu: invalid geometry agents=%d prefLen=%d sufLen=%d heads=%d kvHeads=%d headDim=%d",
			agents, prefLen, sufLen, heads, kvHeads, headDim)
	}
	if heads%kvHeads != 0 {
		return nil, fmt.Errorf("cascade 2d cpu: heads=%d not divisible by kvHeads=%d", heads, kvHeads)
	}
	grp := heads / kvHeads
	out := make([]float32, agents*heads*headDim)
	m := make([]float64, bm)
	l := make([]float64, bm)
	acc := make([]float64, bm*headDim)
	kScratch := make([]float32, headDim)
	vScratch := make([]float32, headDim)

	for h := 0; h < heads; h++ {
		kvh := h / grp
		for qBase := 0; qBase < agents; qBase += bm {
			qCnt := bm
			if qBase+qCnt > agents {
				qCnt = agents - qBase
			}
			for qi := 0; qi < qCnt; qi++ {
				m[qi] = -1e30
				l[qi] = 0
				row := acc[qi*headDim : (qi+1)*headDim]
				for d := 0; d < headDim; d++ {
					row[d] = 0
				}
			}
			for p := 0; p < prefLen; p++ {
				pOff := (p*kvHeads + kvh) * headDim
				pk := prefK[pOff : pOff+headDim]
				pv := prefV[pOff : pOff+headDim]
				for qi := 0; qi < qCnt; qi++ {
					qOff := ((qBase+qi)*heads + h) * headDim
					qr := q[qOff : qOff+headDim]
					var dot float32
					for d := 0; d < headDim; d++ {
						dot += qr[d] * pk[d]
					}
					s := float64(dot * scale)
					mn := m[qi]
					if s > mn {
						mn = s
					}
					a := math.Exp(m[qi] - mn)
					b := math.Exp(s - mn)
					l[qi] = l[qi]*a + b
					m[qi] = mn
					row := acc[qi*headDim : (qi+1)*headDim]
					for d := 0; d < headDim; d++ {
						row[d] = row[d]*a + b*float64(pv[d])
					}
				}
			}
			if suf != nil && sufLen > 0 {
				q8RowBytes := (headDim / Cascade2DQ8_0BlockLen) * Cascade2DQ8_0BlockB
				for qi := 0; qi < qCnt; qi++ {
					agent := qBase + qi
					qOff := (agent*heads + h) * headDim
					qr := q[qOff : qOff+headDim]
					row := acc[qi*headDim : (qi+1)*headDim]
					for sIdx := 0; sIdx < sufLen; sIdx++ {
						rIdx := (agent*sufLen+sIdx)*kvHeads + kvh
						switch suf.Format {
						case CascadeSuffixFP8E4M3:
							DequantizeFP8E4M3Row(suf.FP8K[rIdx*headDim:(rIdx+1)*headDim], suf.ScaleK[rIdx], kScratch)
							DequantizeFP8E4M3Row(suf.FP8V[rIdx*headDim:(rIdx+1)*headDim], suf.ScaleV[rIdx], vScratch)
						case CascadeSuffixQ8_0:
							if err := DequantizeQ8_0Row(suf.Q8K[rIdx*q8RowBytes:(rIdx+1)*q8RowBytes], kScratch); err != nil {
								return nil, err
							}
							if err := DequantizeQ8_0Row(suf.Q8V[rIdx*q8RowBytes:(rIdx+1)*q8RowBytes], vScratch); err != nil {
								return nil, err
							}
						}
						var dot float32
						for d := 0; d < headDim; d++ {
							dot += qr[d] * kScratch[d]
						}
						sc := float64(dot * scale)
						mn := m[qi]
						if sc > mn {
							mn = sc
						}
						a := math.Exp(m[qi] - mn)
						b := math.Exp(sc - mn)
						l[qi] = l[qi]*a + b
						m[qi] = mn
						for d := 0; d < headDim; d++ {
							row[d] = row[d]*a + b*float64(vScratch[d])
						}
					}
				}
			}
			for qi := 0; qi < qCnt; qi++ {
				oOff := ((qBase+qi)*heads + h) * headDim
				if l[qi] == 0 {
					for d := 0; d < headDim; d++ {
						out[oOff+d] = 0
					}
					continue
				}
				invL := 1.0 / l[qi]
				row := acc[qi*headDim : (qi+1)*headDim]
				for d := 0; d < headDim; d++ {
					out[oOff+d] = float32(row[d] * invL)
				}
			}
		}
	}
	return out, nil
}
