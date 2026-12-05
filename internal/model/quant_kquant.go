package model

import (
	"encoding/binary"
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// QuantWeightBand identifies a retained GGUF weight encoding before loading it.
type QuantWeightBand struct {
	Name        string `json:"name"`
	QuantType   string `json:"quant_type"`
	CPUOnly     bool   `json:"cpu_only,omitempty"`
	UnknownRole bool   `json:"unknown_role,omitempty"`
}

type QuantBandDispatch struct {
	Name      string `json:"name"`
	QuantType string `json:"quant_type"`
	Backend   string `json:"backend"`
	Refused   bool   `json:"refused,omitempty"`
}

type QuantCapabilityRefusal struct {
	Backend     string
	Unsupported []string
}

func (e *QuantCapabilityRefusal) Error() string {
	return fmt.Sprintf("quant capability refusal before model load: active backend %s has no qualified native serving kernel for unsupported quant types [%s]; select an artifact with supported quants or explicitly select CPU serving", e.Backend, strings.Join(e.Unsupported, ", "))
}

func QuantCapabilityCensus(backend string, bands []QuantWeightBand) ([]QuantBandDispatch, error) {
	backend = strings.ToLower(strings.TrimSpace(backend))
	if backend != "metal" && backend != "cpu" {
		return nil, fmt.Errorf("quant capability refusal: unknown active backend %q", backend)
	}
	routes := make([]QuantBandDispatch, 0, len(bands))
	unsupported := make(map[string]bool)
	for _, band := range bands {
		route := "cpu"
		refused := false
		if backend == "metal" {
			if band.UnknownRole {
				route = "unselected"
			}
			switch band.QuantType {
			case "Q8_0", "Q4_K", "Q2_K", "Q6_K":
				if !band.CPUOnly && !band.UnknownRole {
					route = "metal"
				}
			case "Q5_K", "F32", "F16", "BF16":
				// Preserve the qualified legacy native CPU bands.
			default:
				if !band.CPUOnly || band.UnknownRole {
					unsupported[band.QuantType] = true
					refused = true
					route = "unselected"
				}
			}
		}
		routes = append(routes, QuantBandDispatch{Name: band.Name, QuantType: band.QuantType, Backend: route, Refused: refused})
	}
	if len(unsupported) != 0 {
		names := make([]string, 0, len(unsupported))
		for name := range unsupported {
			names = append(names, name)
		}
		sort.Strings(names)
		return routes, &QuantCapabilityRefusal{Backend: backend, Unsupported: names}
	}
	return routes, nil
}

type kQuantKind uint8

const (
	kindQ5K kQuantKind = iota
	kindQ6K
	kindIQ3XXS
	kindIQ4XS
	kindIQ2XXS
	kindIQ2XS
	kindIQ1S
	kindIQ2S
	kindIQ1M
	kindQ8_0
	kindQ4_0
	kindQ2K
	kindQ3K
	kindIQ3S
	kindIQ4NL
)

const (
	q5kBlockBytes    = 2 + 2 + 12 + qkK/8 + qkK/2
	q6kBlockBytes    = qkK/2 + qkK/4 + qkK/16 + 2
	iq3xxsBlockBytes = 2 + 3*qkK/8
	iq4xsBlockBytes  = 2 + 2 + qkK/64 + qkK/2
	iq2xxsBlockBytes = 2 + qkK/8*2
	iq2xsBlockBytes  = 2 + qkK/8*2 + qkK/32
	iq1sBlockBytes   = 2 + qkK/8 + qkK/16
	iq2sBlockBytes   = 2 + qkK/4 + qkK/32 + qkK/32
	iq1mBlockBytes   = qkK/8 + qkK/16 + qkK/32
	q8_0BlockWeights = 32
	q8_0BlockBytes   = 2 + q8_0BlockWeights
	q4_0BlockWeights = 32
	q4_0BlockBytes   = 2 + q4_0BlockWeights/2
	q3kBlockBytes    = 110
	iq3sBlockBytes   = 110
	q2kBlockBytes    = qkK/16 + qkK/4 + 2 + 2
	// IQ4_NL = d(f16,2) + qs(16 nibble bytes indexing kvaluesIQ4NL) = 18 (per 32 weights)
	iq4nlBlockWeights = 32
	iq4nlBlockBytes   = 2 + iq4nlBlockWeights/2
)

func (k kQuantKind) blockBytes() int {
	switch k {
	case kindQ3K:
		return q3kBlockBytes
	case kindIQ3S:
		return iq3sBlockBytes
	case kindQ6K:
		return q6kBlockBytes
	case kindIQ3XXS:
		return iq3xxsBlockBytes
	case kindIQ4XS:
		return iq4xsBlockBytes
	case kindIQ2XXS:
		return iq2xxsBlockBytes
	case kindIQ2XS:
		return iq2xsBlockBytes
	case kindIQ1S:
		return iq1sBlockBytes
	case kindIQ2S:
		return iq2sBlockBytes
	case kindIQ1M:
		return iq1mBlockBytes
	case kindQ8_0:
		return q8_0BlockBytes
	case kindQ4_0:
		return q4_0BlockBytes
	case kindQ2K:
		return q2kBlockBytes
	case kindIQ4NL:
		return iq4nlBlockBytes
	default:
		return q5kBlockBytes
	}
}

func (k kQuantKind) blockWeights() int {
	switch k {
	case kindQ8_0:
		return q8_0BlockWeights
	case kindQ4_0:
		return q4_0BlockWeights
	case kindIQ4NL:
		return iq4nlBlockWeights
	}
	return qkK
}

func (k kQuantKind) String() string {
	switch k {
	case kindQ3K:
		return "Q3_K"
	case kindIQ3S:
		return "IQ3_S"
	case kindQ6K:
		return "Q6_K"
	case kindIQ3XXS:
		return "IQ3_XXS"
	case kindIQ4XS:
		return "IQ4_XS"
	case kindIQ2XXS:
		return "IQ2_XXS"
	case kindIQ2XS:
		return "IQ2_XS"
	case kindIQ1S:
		return "IQ1_S"
	case kindIQ2S:
		return "IQ2_S"
	case kindIQ1M:
		return "IQ1_M"
	case kindQ8_0:
		return "Q8_0"
	case kindQ4_0:
		return "Q4_0"
	case kindQ2K:
		return "Q2_K"
	case kindIQ4NL:
		return "IQ4_NL"
	default:
		return "Q5_K"
	}
}

// kQuantTensor is a resident raw expert-quant weight matrix [out, in]. raw holds the GGUF
// block bytes verbatim (no f32), row-major: row o occupies raw[o*rowBytes:], where rowBytes =
// nblk*blockBytes. This is the exact byte stream the GGUF stores, so the loader copies a tensor's
// payload in with no transform.
type kQuantTensor struct {
	out, in, nblk int
	kind          kQuantKind
	w3MLP         bool
	raw           []byte
	lazy          *LazyQ4KRange
	replicas      *compute.NUMAReplicaSet
	numaPool      *compute.NUMADecodePool

	denseBound *denseResidentLedger
}

func (qt *kQuantTensor) rawForNode(nodeID int) []byte {
	if qt != nil && qt.replicas != nil {
		if r := qt.replicas.For(nodeID); len(r) > 0 {
			return r
		}
	}
	if qt != nil {
		return qt.raw
	}
	return nil
}

func (qt *kQuantTensor) rowBytes() int { return qt.nblk * qt.kind.blockBytes() }

func q5kDequantSuperBlock(dst []float32, blk []byte) {
	d := math.Float32frombits(F16BitsToF32Bits(binary.LittleEndian.Uint16(blk[0:])))
	min := math.Float32frombits(F16BitsToF32Bits(binary.LittleEndian.Uint16(blk[2:])))
	scales := blk[4 : 4+12]
	qh := blk[4+12 : 4+12+qkK/8]
	ql := blk[4+12+qkK/8 : q5kBlockBytes]
	qi := 0
	is := 0
	u1, u2 := byte(1), byte(2)
	for j := 0; j < qkK; j += 64 {
		sc, m := GetScaleMinK4(is, scales)
		d1, m1 := d*float32(sc), min*float32(m)
		sc, m = GetScaleMinK4(is+1, scales)
		d2, m2 := d*float32(sc), min*float32(m)
		for l := 0; l < 32; l++ {
			hi := byte(0)
			if qh[l]&u1 != 0 {
				hi = 16
			}
			dst[j+l] = d1*float32((ql[qi+l]&0x0f)+hi) - m1
		}
		for l := 0; l < 32; l++ {
			hi := byte(0)
			if qh[l]&u2 != 0 {
				hi = 16
			}
			dst[j+32+l] = d2*float32((ql[qi+l]>>4)+hi) - m2
		}
		qi += 32
		is += 2
		u1 <<= 2
		u2 <<= 2
	}
}

func q6kDequantSuperBlock(dst []float32, blk []byte) {
	ql := blk[0 : qkK/2]
	qh := blk[qkK/2 : qkK/2+qkK/4]
	scales := blk[qkK/2+qkK/4 : qkK/2+qkK/4+qkK/16]
	d := math.Float32frombits(F16BitsToF32Bits(binary.LittleEndian.Uint16(blk[q6kBlockBytes-2:])))
	qlOff, qhOff, scOff := 0, 0, 0
	for n := 0; n < qkK; n += 128 {
		for l := 0; l < 32; l++ {
			is := l / 16
			q1 := int8((ql[qlOff+l+0]&0x0f)|(((qh[qhOff+l]>>0)&3)<<4)) - 32
			q2 := int8((ql[qlOff+l+32]&0x0f)|(((qh[qhOff+l]>>2)&3)<<4)) - 32
			q3 := int8((ql[qlOff+l+0]>>4)|(((qh[qhOff+l]>>4)&3)<<4)) - 32
			q4 := int8((ql[qlOff+l+32]>>4)|(((qh[qhOff+l]>>6)&3)<<4)) - 32
			dst[n+l+0] = d * float32(int8(scales[scOff+is+0])) * float32(q1)
			dst[n+l+32] = d * float32(int8(scales[scOff+is+2])) * float32(q2)
			dst[n+l+64] = d * float32(int8(scales[scOff+is+4])) * float32(q3)
			dst[n+l+96] = d * float32(int8(scales[scOff+is+6])) * float32(q4)
		}
		qlOff += 64
		qhOff += 32
		scOff += 8
	}
}

func q2kDequantSuperBlock(dst []float32, blk []byte) {
	if !q2kDequantSuperBlockArch(dst, blk) {
		q2kDequantSuperBlockScalar(dst, blk)
	}
}

func q2kDequantSuperBlockScalar(dst []float32, blk []byte) {
	scales := blk[:qkK/16]
	q := blk[qkK/16 : qkK/16+qkK/4]
	dm := qkK/16 + qkK/4
	d := math.Float32frombits(F16BitsToF32Bits(binary.LittleEndian.Uint16(blk[dm:])))
	min := math.Float32frombits(F16BitsToF32Bits(binary.LittleEndian.Uint16(blk[dm+2:])))
	qi := 0
	is := 0
	for n := 0; n < qkK; n += 128 {
		shift := uint(0)
		for j := 0; j < 4; j++ {
			sc := scales[is]
			is++
			dl, ml := d*float32(sc&0x0f), min*float32(sc>>4)
			table := [4]float32{
				0 - ml,
				dl - ml,
				dl*2 - ml,
				dl*3 - ml,
			}
			for l := 0; l < 16; l++ {
				dst[n+j*32+l] = table[(q[qi+l]>>shift)&3]
			}

			sc = scales[is]
			is++
			dl, ml = d*float32(sc&0x0f), min*float32(sc>>4)
			table = [4]float32{
				0 - ml,
				dl - ml,
				dl*2 - ml,
				dl*3 - ml,
			}
			for l := 0; l < 16; l++ {
				dst[n+j*32+16+l] = table[(q[qi+16+l]>>shift)&3]
			}
			shift += 2
		}
		qi += 32
	}
}

var iq2DequantSuperBlockArch func(dst []float32, blk []byte, kind kQuantKind) bool

var q5kDequantSuperBlockArch, q6kDequantSuperBlockArch func(dst []float32, blk []byte) bool

func kQuantDequantSuperBlock(dst []float32, blk []byte, kind kQuantKind) {
	switch kind {
	case kindQ3K:
		q3kDequantSuperBlock(dst, blk)
	case kindIQ3S:
		iq3sDequantSuperBlock(dst, blk)
	case kindQ6K:
		if q6kDequantSuperBlockArch == nil || !q6kDequantSuperBlockArch(dst, blk) {
			q6kDequantSuperBlock(dst, blk)
		}
	case kindIQ3XXS:
		if !iq3xxsDequantSuperBlockArch(dst, blk) {
			iq3xxsDequantSuperBlock(dst, blk)
		}
	case kindIQ4XS:
		iq4xsDequantSuperBlock(dst, blk)
	case kindIQ4NL:
		iq4nlDequantBlock(dst, blk)
	case kindIQ2XXS:
		if iq2DequantSuperBlockArch == nil || !iq2DequantSuperBlockArch(dst, blk, kind) {
			dequantIQ2XXSScalar(dst, blk)
		}
	case kindIQ2XS:
		if iq2DequantSuperBlockArch == nil || !iq2DequantSuperBlockArch(dst, blk, kind) {
			dequantIQ2XSScalar(dst, blk)
		}
	case kindIQ1S:
		dequantIQ1SScalar(dst, blk)
	case kindIQ2S:
		if iq2DequantSuperBlockArch == nil || !iq2DequantSuperBlockArch(dst, blk, kind) {
			dequantIQ2SScalar(dst, blk)
		}
	case kindIQ1M:
		dequantIQ1MScalar(dst, blk)
	case kindQ8_0:
		q8_0DequantBlock(dst, blk)
	case kindQ4_0:
		q4_0DequantBlock(dst, blk)
	case kindQ2K:
		q2kDequantSuperBlock(dst, blk)
	default:
		if q5kDequantSuperBlockArch == nil || !q5kDequantSuperBlockArch(dst, blk) {
			q5kDequantSuperBlock(dst, blk)
		}
	}
}

func kQuantMatRows(qt *kQuantTensor, x []float32) []float32 {
	y := make([]float32, qt.out)
	kQuantMatRowsInto(qt, x, y)
	return y
}

func kQuantMatRowsInto(qt *kQuantTensor, x, y []float32) {
	kQuantMatRowsIntoWorkers(qt, x, y, kQuantDecodeWorkers())
}

func kQuantMatRowsIntoWorkers(qt *kQuantTensor, x, y []float32, workers int) {
	qt.ensureRawCPU("GEMV")
	y = y[:qt.out]
	if qt.numaPool != nil && qt.numaPool.Schedule().Eligible {
		if qt.w3MLP {
			qv := quantizeVecQ8(x)
			_ = qt.numaPool.Dispatch(qt.out, func(nodeID, lo, hi int) {
				raw := qt.rawForNode(nodeID)
				iq3xxsMatRowsRangeInt8Raw(raw, qt, qv, y, lo, hi)
			})
			return
		}
		if kQuantSDOTEnabled(qt.kind) {
			qv := quantizeVecQ8(x)
			_ = qt.numaPool.Dispatch(qt.out, func(nodeID, lo, hi int) {
				raw := qt.rawForNode(nodeID)
				var ranger func([]byte, *kQuantTensor, q8Vec, []float32, int, int)
				switch qt.kind {
				case kindQ6K:
					ranger = q6kMatRowsRangeInt8Raw
				case kindQ2K:
					ranger = q2kMatRowsRangeInt8Raw
				case kindQ8_0, kindQ4_0:
					ranger = ciqMatRowsRangeInt8Raw
				default: // kindQ5K
					ranger = q5kMatRowsRangeInt8Raw
				}
				ranger(raw, qt, qv, y, lo, hi)
			})
			return
		}
		_ = qt.numaPool.Dispatch(qt.out, func(nodeID, lo, hi int) {
			raw := qt.rawForNode(nodeID)
			kQuantMatRowsRangeRaw(raw, qt, x, y, lo, hi)
		})
		return
	}
	if qt.w3MLP {
		qv := quantizeVecQ8(x)
		parForRangeWorkers(qt.out, qt.out*qt.in, q4kDecodeWorkers(), func(lo, hi int) {
			iq3xxsMatRowsRangeInt8(qt, qv, y, lo, hi)
		})
		return
	}
	if kQuantSDOTEnabled(qt.kind) {
		qv := quantizeVecQ8(x)
		var ranger func(*kQuantTensor, q8Vec, []float32, int, int)
		switch qt.kind {
		case kindQ6K:
			ranger = q6kMatRowsRangeInt8
		case kindQ2K:
			ranger = q2kMatRowsRangeInt8
		case kindQ8_0, kindQ4_0:
			ranger = ciqMatRowsRangeInt8
		default: // kindQ5K
			ranger = q5kMatRowsRangeInt8
		}
		parForRangeWorkers(qt.out, qt.out*qt.in, workers, func(lo, hi int) { ranger(qt, qv, y, lo, hi) })
		return
	}
	parForRangeWorkers(qt.out, qt.out*qt.in, workers, func(lo, hi int) { kQuantMatRowsRange(qt, x, y, lo, hi) })
}

func kQuantMatRowsRange(qt *kQuantTensor, x, y []float32, lo, hi int) {
	kQuantMatRowsRangeRaw(qt.raw, qt, x, y, lo, hi)
}

func kQuantMatRowsRangeRaw(raw []byte, qt *kQuantTensor, x, y []float32, lo, hi int) {
	if len(raw) == 0 {
		raw = qt.raw
	}
	qt.requireRawCPU("GEMV")
	blockWeights := qt.kind.blockWeights()
	buf := make([]float32, blockWeights) // reused per block; L1/L2-resident
	rowBytes := qt.rowBytes()
	bb := qt.kind.blockBytes()
	for o := lo; o < hi; o++ {
		row := raw[o*rowBytes:]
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
}

type kQuantF32BlockPair func(weights, x0, x1, dst *float32)

var kQuantF32BlockPairArch func() kQuantF32BlockPair

func kQuantMatRowsIntoBatch(qt *kQuantTensor, X []float32, P int, Y []float32) {
	qt.ensureRawCPU("prefill GEMM")
	dispatchWorkers := currentWorkerCount()
	if kQuantSDOTEnabled(qt.kind) {
		if kQuantMatRowsIntoBatchInt8(qt, X, P, Y, dispatchWorkers) {
			return
		}
		in, out := qt.in, qt.out
		for t := 0; t < P; t++ {
			kQuantMatRowsIntoWorkers(qt, X[t*in:(t+1)*in], Y[t*out:(t+1)*out], dispatchWorkers)
		}
		return
	}
	in, out := qt.in, qt.out
	blockWeights := qt.kind.blockWeights()
	rowBytes := qt.rowBytes()
	bb := qt.kind.blockBytes()
	var pairDot kQuantF32BlockPair
	if kQuantF32BlockPairArch != nil && blockWeights == qkK && P > 1 && in > 0 && out > 0 &&
		in%qkK == 0 && qt.nblk == in/qkK && P <= len(X)/in && P <= len(Y)/out {
		pairDot = kQuantF32BlockPairArch()
	}
	parForRange(out, out*in*P, func(lo, hi int) {
		buf := make([]float32, blockWeights) // reused per (row,block); L1/L2-resident
		acc := make([]float32, P)            // one accumulator per token column
		var pair [2]float32
		for o := lo; o < hi; o++ {
			row := qt.raw[o*rowBytes:]
			for t := 0; t < P; t++ {
				acc[t] = 0
			}
			for b := 0; b < qt.nblk; b++ {
				// Dequant this super-block ONCE, then dot it against every token column.
				kQuantDequantSuperBlock(buf, row[b*bb:(b+1)*bb], qt.kind)
				t := 0
				if pairDot != nil {
					for ; t+1 < P; t += 2 {
						x0, x1 := t*in+b*blockWeights, (t+1)*in+b*blockWeights
						pairDot(&buf[0], &X[x0], &X[x1], &pair[0])
						acc[t] += pair[0]
						acc[t+1] += pair[1]
					}
				}
				// Odd token, 32-wide format or unsupported ISA keeps the old dot.
				for ; t < P; t++ {
					xs := X[t*in+b*blockWeights:]
					var s0, s1, s2, s3 float32
					for i := 0; i < blockWeights; i += 4 {
						s0 += buf[i] * xs[i]
						s1 += buf[i+1] * xs[i+1]
						s2 += buf[i+2] * xs[i+2]
						s3 += buf[i+3] * xs[i+3]
					}
					acc[t] += (s0 + s1) + (s2 + s3)
				}
			}
			for t := 0; t < P; t++ {
				Y[t*out+o] = acc[t]
			}
		}
	})
}

func quantizeKQuantFromRaw(raw []byte, out, in int, kind kQuantKind) *kQuantTensor {
	blockWeights := kind.blockWeights()
	if in%blockWeights != 0 {
		panic("model: resident expert quant reduction dim not a multiple of block size")
	}
	nblk := in / blockWeights
	want := out * nblk * kind.blockBytes()
	if len(raw) != want {
		panic("model: resident expert quant payload size mismatch")
	}
	if kind == kindQ6K {
		owned := makePageAlignedResidentBytes(len(raw))
		copy(owned, raw)
		raw = owned
	}
	return &kQuantTensor{out: out, in: in, nblk: nblk, kind: kind, raw: raw}
}

// hasKQuant reports whether a resident raw expert-quant copy is available for a name.
func (m *Model) hasKQuant(name string) bool { return m.kqw != nil && m.kqw[name] != nil }

func (m *Model) HasKQuant(name string) bool { return m.hasKQuant(name) }

// KQuantCount returns how many tensors hold a resident raw expert-quant copy (loader diagnostic).
func (m *Model) KQuantCount() int { return len(m.kqw) }

func (m *Model) KQuantRaw(name string) ([]byte, bool) {
	if m.kqw == nil {
		return nil, false
	}
	qt := m.kqw[name]
	if qt == nil {
		return nil, false
	}
	return qt.residentRawSnapshot(), true
}

func ResidentKQuantEligible(cfg Config, canon string) bool {
	return ResidentQ4KEligible(cfg, canon)
}

func (b *QuantBuilder) AddResidentQ6K(canon string, shape []int, raw []byte) error {
	return b.addResidentKQuant(canon, shape, raw, kindQ6K)
}

func (b *QuantBuilder) AddResidentQ5K(canon string, shape []int, raw []byte) error {
	return b.addResidentKQuant(canon, shape, raw, kindQ5K)
}

func (b *QuantBuilder) AddResidentIQ3XXS(canon string, shape []int, raw []byte) error {
	return b.addResidentKQuant(canon, shape, raw, kindIQ3XXS)
}

func (b *QuantBuilder) AddResidentW3MLPIQ3XXS(canon string, shape []int, raw []byte) error {
	return b.addResidentKQuantTagged(canon, shape, raw, kindIQ3XXS, true)
}

func (b *QuantBuilder) AddResidentIQ4XS(canon string, shape []int, raw []byte) error {
	return b.addResidentKQuant(canon, shape, raw, kindIQ4XS)
}

func (b *QuantBuilder) AddResidentIQ4NL(canon string, shape []int, raw []byte) error {
	return b.addResidentKQuant(canon, shape, raw, kindIQ4NL)
}

func (b *QuantBuilder) AddResidentIQ2XXS(canon string, shape []int, raw []byte) error {
	return b.addResidentKQuant(canon, shape, raw, kindIQ2XXS)
}

func (b *QuantBuilder) AddResidentIQ2XS(canon string, shape []int, raw []byte) error {
	return b.addResidentKQuant(canon, shape, raw, kindIQ2XS)
}

func (b *QuantBuilder) AddResidentIQ1S(canon string, shape []int, raw []byte) error {
	return b.addResidentKQuant(canon, shape, raw, kindIQ1S)
}

func (b *QuantBuilder) AddResidentIQ2S(canon string, shape []int, raw []byte) error {
	return b.addResidentKQuant(canon, shape, raw, kindIQ2S)
}

func (b *QuantBuilder) AddResidentIQ1M(canon string, shape []int, raw []byte) error {
	return b.addResidentKQuant(canon, shape, raw, kindIQ1M)
}

func (b *QuantBuilder) AddResidentQ8_0(canon string, shape []int, raw []byte) error {
	return b.addResidentKQuant(canon, shape, raw, kindQ8_0)
}

func (b *QuantBuilder) AddResidentQ4_0(canon string, shape []int, raw []byte) error {
	return b.addResidentKQuant(canon, shape, raw, kindQ4_0)
}

func (b *QuantBuilder) AddResidentQ2K(canon string, shape []int, raw []byte) error {
	return b.addResidentKQuant(canon, shape, raw, kindQ2K)
}

func (b *QuantBuilder) addResidentKQuant(canon string, shape []int, raw []byte, kind kQuantKind) error {
	return b.addResidentKQuantTagged(canon, shape, raw, kind, false)
}

func (b *QuantBuilder) addResidentKQuantTagged(canon string, shape []int, raw []byte, kind kQuantKind, w3MLP bool) error {
	name, ok, err := b.residentQuantTarget(canon, shape)
	if !ok || err != nil {
		return err
	}
	if b.m.kqw == nil {
		b.m.kqw = map[string]*kQuantTensor{}
	}
	qt := quantizeKQuantFromRaw(raw, shape[0], shape[1], kind)
	qt.w3MLP = w3MLP
	b.m.kqw[name] = qt
	return nil
}

// AddResidentQ3K retains eligible Q3_K matrix bytes without requantization.
func (b *QuantBuilder) AddResidentQ3K(canon string, shape []int, raw []byte) error {
	return b.addResidentKQuant(canon, shape, raw, kindQ3K)
}

// AddResidentIQ3S retains eligible IQ3_S matrix bytes without requantization.
func (b *QuantBuilder) AddResidentIQ3S(canon string, shape []int, raw []byte) error {
	return b.addResidentKQuant(canon, shape, raw, kindIQ3S)
}
