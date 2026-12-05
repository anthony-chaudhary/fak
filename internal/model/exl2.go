package model

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
)

type exl2Group struct {
	bits int // 2,3,4,5,6,8 — the per-group bpw, the mixed-precision knob
	off  int // first storage input column of this group
	size int // number of input columns in this group
}

type exl2Tensor struct {
	out, in  int
	groups   []exl2Group
	colGroup []int32 // [in] storage column -> group index (precomputed dispatch)
	invPerm  []int32 // [in] storage column -> logical input channel, or nil for identity
	rowWords int     // uint32 words per output row in codes
	codes    []uint32
	scales   []float32 // [out*len(groups)]
}

// nGroups is the number of input-axis groups (the mixed-precision partition).
func (qt *exl2Tensor) nGroups() int { return len(qt.groups) }

func exl2RowBits(groups []exl2Group) (bits, words int) {
	for _, g := range groups {
		bits += g.size * g.bits
	}
	words = (bits + 31) / 32
	return bits, words
}

func exl2WriteBits(words []uint32, bitpos, bits, code int) {
	w := bitpos >> 5
	off := bitpos & 31
	words[w] |= uint32(code) << off
	if off+bits > 32 {
		words[w+1] |= uint32(code) >> (32 - off)
	}
}

func exl2ReadBits(words []uint32, bitpos, bits int) int {
	w := bitpos >> 5
	off := bitpos & 31
	mask := uint32((1 << uint(bits)) - 1)
	v := words[w] >> off
	if off+bits > 32 {
		v |= words[w+1] << (32 - off)
	}
	return int(v & mask)
}

func exl2Center(bits int) int { return 1 << uint(bits-1) }

func exl2DequantRow(dst []float32, qt *exl2Tensor, o int) {
	row := qt.codes[o*qt.rowWords : (o+1)*qt.rowWords]
	sc := qt.scales[o*qt.nGroups() : (o+1)*qt.nGroups()]
	bitpos := 0
	for i := 0; i < qt.in; i++ {
		g := int(qt.colGroup[i])
		bits := qt.groups[g].bits
		code := exl2ReadBits(row, bitpos, bits)
		bitpos += bits
		v := sc[g] * float32(code-exl2Center(bits))
		if qt.invPerm != nil {
			dst[qt.invPerm[i]] = v
		} else {
			dst[i] = v
		}
	}
}

func exl2MatRows(qt *exl2Tensor, x []float32) []float32 {
	y := make([]float32, qt.out)
	exl2MatRowsInto(qt, x, y)
	return y
}

// exl2MatRowsInto computes y = W·x into a caller-provided buffer.
func exl2MatRowsInto(qt *exl2Tensor, x, y []float32) {
	y = y[:qt.out]
	parForRange(qt.out, qt.out*qt.in, func(lo, hi int) { exl2MatRange(qt, x, y, lo, hi) })
}

// exl2MatRange computes y[lo:hi] by dequantizing each row and dotting with x.
func exl2MatRange(qt *exl2Tensor, x, y []float32, lo, hi int) {
	buf := make([]float32, qt.in)
	for o := lo; o < hi; o++ {
		exl2DequantRow(buf, qt, o)
		var acc float32
		for i := 0; i < qt.in; i++ {
			acc += buf[i] * x[i]
		}
		y[o] = acc
	}
}

func exl2Gemm(qt *exl2Tensor, X []float32, P int) []float32 {
	Y := make([]float32, P*qt.out)
	exl2GemmInto(qt, X, P, Y)
	return Y
}

// exl2GemmInto is exl2Gemm writing into a caller-provided Y buffer.
func exl2GemmInto(qt *exl2Tensor, X []float32, P int, Y []float32) {
	Y = Y[:P*qt.out]
	parForRange(qt.out, qt.out*qt.in*P, func(lo, hi int) { exl2GemmRange(qt, X, P, Y, lo, hi) })
}

// exl2GemmRange computes Y[t*out+o] for o in [lo,hi), all t in [0,P).
func exl2GemmRange(qt *exl2Tensor, X []float32, P int, Y []float32, lo, hi int) {
	buf := make([]float32, qt.in)
	for o := lo; o < hi; o++ {
		exl2DequantRow(buf, qt, o)
		for t := 0; t < P; t++ {
			xs := X[t*qt.in : t*qt.in+qt.in]
			var acc float32
			for i := 0; i < qt.in; i++ {
				acc += buf[i] * xs[i]
			}
			Y[t*qt.out+o] = acc
		}
	}
}

func exl2BuildColGroup(groups []exl2Group, in int) ([]int32, error) {
	colGroup := make([]int32, in)
	next := 0
	for gi, g := range groups {
		if g.off != next {
			return nil, fmt.Errorf("exl2: group %d offset %d, expected %d (non-contiguous)", gi, g.off, next)
		}
		if g.size <= 0 {
			return nil, fmt.Errorf("exl2: group %d has non-positive size %d", gi, g.size)
		}
		switch g.bits {
		case 2, 3, 4, 5, 6, 8:
		default:
			return nil, fmt.Errorf("exl2: group %d has unsupported bit width %d", gi, g.bits)
		}
		if next+g.size > in {
			return nil, fmt.Errorf("exl2: group %d overruns input axis (%d+%d > %d)", gi, next, g.size, in)
		}
		for c := g.off; c < g.off+g.size; c++ {
			colGroup[c] = int32(gi)
		}
		next += g.size
	}
	if next != in {
		return nil, fmt.Errorf("exl2: groups cover %d columns, want in=%d", next, in)
	}
	return colGroup, nil
}

func newEXL2Tensor(out, in int, groups []exl2Group, invPerm []int32, codes []uint32, scales []float32) (*exl2Tensor, error) {
	colGroup, err := exl2BuildColGroup(groups, in)
	if err != nil {
		return nil, err
	}
	_, rowWords := exl2RowBits(groups)
	if len(codes) != out*rowWords {
		return nil, fmt.Errorf("exl2: codes len %d != out*rowWords %d", len(codes), out*rowWords)
	}
	if len(scales) != out*len(groups) {
		return nil, fmt.Errorf("exl2: scales len %d != out*nGroups %d", len(scales), out*len(groups))
	}
	if invPerm != nil {
		if len(invPerm) != in {
			return nil, fmt.Errorf("exl2: invPerm len %d != in %d", len(invPerm), in)
		}
		seen := make([]bool, in)
		for _, p := range invPerm {
			if p < 0 || int(p) >= in || seen[p] {
				return nil, fmt.Errorf("exl2: invPerm is not a permutation of [0,%d)", in)
			}
			seen[p] = true
		}
	}
	return &exl2Tensor{
		out: out, in: in, groups: groups, colGroup: colGroup,
		invPerm: invPerm, rowWords: rowWords, codes: codes, scales: scales,
	}, nil
}

func exl2Quantize(w []float32, out, in int, groupBits, groupSizes []int, perm []int32) (*exl2Tensor, error) {
	if len(groupBits) != len(groupSizes) {
		return nil, fmt.Errorf("exl2: groupBits len %d != groupSizes len %d", len(groupBits), len(groupSizes))
	}
	groups := make([]exl2Group, len(groupBits))
	off := 0
	for g := range groupBits {
		groups[g] = exl2Group{bits: groupBits[g], off: off, size: groupSizes[g]}
		off += groupSizes[g]
	}
	colGroup, err := exl2BuildColGroup(groups, in)
	if err != nil {
		return nil, err
	}
	if len(w) != out*in {
		return nil, fmt.Errorf("exl2: weight len %d != out*in %d", len(w), out*in)
	}
	fwd := make([]int, in)
	if perm != nil {
		if len(perm) != in {
			return nil, fmt.Errorf("exl2: perm len %d != in %d", len(perm), in)
		}
		for storageCol, logical := range perm {
			fwd[logical] = storageCol
		}
	} else {
		for i := range fwd {
			fwd[i] = i
		}
	}
	// storageCol -> logical channel (== perm, or identity).
	storageToLogical := make([]int, in)
	for logical, storageCol := range fwd {
		storageToLogical[storageCol] = logical
	}

	_, rowWords := exl2RowBits(groups)
	codes := make([]uint32, out*rowWords)
	scales := make([]float32, out*len(groups))

	for o := 0; o < out; o++ {
		// Per-group symmetric scale from the group's max magnitude.
		for gi, g := range groups {
			maxAbs := float32(0)
			for c := g.off; c < g.off+g.size; c++ {
				v := w[o*in+storageToLogical[c]]
				if a := float32(math.Abs(float64(v))); a > maxAbs {
					maxAbs = a
				}
			}
			denom := float32(exl2Center(g.bits) - 1)
			if denom < 1 {
				denom = 1
			}
			scale := maxAbs / denom
			if scale <= 0 {
				scale = 1e-8
			}
			scales[o*len(groups)+gi] = scale
		}
		// Pack the row's codes LSB-first.
		rowWordsSlice := codes[o*rowWords : (o+1)*rowWords]
		bitpos := 0
		for c := 0; c < in; c++ {
			gi := int(colGroup[c])
			g := groups[gi]
			scale := scales[o*len(groups)+gi]
			center := exl2Center(g.bits)
			v := w[o*in+storageToLogical[c]]
			code := int(math.Round(float64(v/scale))) + center
			if code < 0 {
				code = 0
			}
			if max := (1 << uint(g.bits)) - 1; code > max {
				code = max
			}
			exl2WriteBits(rowWordsSlice, bitpos, g.bits, code)
			bitpos += g.bits
		}
	}
	return newEXL2Tensor(out, in, groups, perm, codes, scales)
}

type EXL2Model struct {
	Cfg Config
	w   map[string]*exl2Tensor
}

// Count returns how many linears hold an EXL2 tensor.
func (m *EXL2Model) Count() int { return len(m.w) }

// Has reports whether an EXL2 tensor exists for a name.
func (m *EXL2Model) Has(name string) bool {
	_, ok := m.w[name]
	return ok
}

// Shape returns the (out, in, nGroups) of an EXL2 tensor, or zeros if absent.
func (m *EXL2Model) Shape(name string) (out, in, nGroups int) {
	if qt := m.w[name]; qt != nil {
		return qt.out, qt.in, qt.nGroups()
	}
	return 0, 0, 0
}

func (m *EXL2Model) tensor(name string) *exl2Tensor {
	qt, ok := m.w[name]
	if !ok {
		panic("model: EXL2 tensor not found: " + name)
	}
	return qt
}

func (m *EXL2Model) MatRows(name string, x []float32) []float32 {
	return exl2MatRows(m.tensor(name), x)
}

// Gemm is the EXL2 prefill GEMM for a named linear over P activation rows.
func (m *EXL2Model) Gemm(name string, X []float32, P int) []float32 {
	return exl2Gemm(m.tensor(name), X, P)
}

func IsEXL2Dir(dir string) bool {
	sf, err := openSafetensorsFile(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		return false
	}
	defer sf.Close()
	for name := range sf.hdr {
		if strings.HasSuffix(name, ".q_weight") {
			return true
		}
	}
	return false
}

func LoadEXL2(dir string) (*EXL2Model, error) {
	cfgPath := filepath.Join(dir, "config.json")
	var cfg Config
	if err := readJSON(cfgPath, &cfg); err != nil {
		return nil, fmt.Errorf("exl2 load config: %w", err)
	}
	if err := refuseDeepSeekV41Native(cfg); err != nil {
		return nil, err
	}
	stPath := filepath.Join(dir, "model.safetensors")
	if _, err := os.Stat(stPath); err != nil {
		return nil, fmt.Errorf("exl2 load: no model.safetensors in %s", dir)
	}
	sf, err := openSafetensorsFile(stPath)
	if err != nil {
		return nil, err
	}
	defer sf.Close()
	return loadEXL2Safetensors(sf, cfg)
}

func loadEXL2Safetensors(sf *safetensorsFile, cfg Config) (*EXL2Model, error) {
	if err := refuseDeepSeekV41Native(cfg); err != nil {
		return nil, err
	}
	exl2w := make(map[string]*exl2Tensor)
	for name := range sf.hdr {
		if name == "__metadata__" || !strings.HasSuffix(name, ".q_weight") {
			continue
		}
		base := strings.TrimSuffix(name, ".q_weight")
		qt, err := loadEXL2Tensor(sf, base)
		if err != nil {
			return nil, fmt.Errorf("exl2 tensor %s: %w", base, err)
		}
		exl2w[base] = qt
	}
	if len(exl2w) == 0 {
		return nil, fmt.Errorf("exl2 load: no .q_weight tensors found")
	}
	return &EXL2Model{Cfg: cfg, w: exl2w}, nil
}

func loadEXL2Tensor(sf *safetensorsFile, base string) (*exl2Tensor, error) {
	groups, in, err := exl2ReadGroups(sf, base+".q_groups")
	if err != nil {
		return nil, err
	}
	invPerm, err := exl2ReadInvPerm(sf, base+".q_invperm", in)
	if err != nil {
		return nil, err
	}
	scaleMax, err := exl2ReadF16Vec(sf, base+".q_scale_max")
	if err != nil {
		return nil, err
	}
	if len(scaleMax) != len(groups) {
		return nil, fmt.Errorf("q_scale_max len %d != nGroups %d", len(scaleMax), len(groups))
	}
	scaleMul, err := exl2ReadF16Vec(sf, base+".q_scale")
	if err != nil {
		return nil, err
	}
	if len(scaleMul)%len(groups) != 0 {
		return nil, fmt.Errorf("q_scale len %d not a multiple of nGroups %d", len(scaleMul), len(groups))
	}
	out := len(scaleMul) / len(groups)
	if out <= 0 {
		return nil, fmt.Errorf("q_scale implies out=%d", out)
	}
	// Effective per-(out,group) scale = q_scale[o,g] * q_scale_max[g] (two-level).
	scales := make([]float32, out*len(groups))
	for o := 0; o < out; o++ {
		for g := range groups {
			scales[o*len(groups)+g] = scaleMul[o*len(groups)+g] * scaleMax[g]
		}
	}
	_, rowWords := exl2RowBits(groups)
	codes, err := exl2ReadCodes(sf, base+".q_weight", out, rowWords)
	if err != nil {
		return nil, err
	}
	return newEXL2Tensor(out, in, groups, invPerm, codes, scales)
}

func exl2ReadGroups(sf *safetensorsFile, name string) ([]exl2Group, int, error) {
	raw, e, err := exl2TensorRaw(sf, name)
	if err != nil {
		return nil, 0, err
	}
	if e.Dtype != "I16" && e.Dtype != "U16" {
		return nil, 0, fmt.Errorf("%s dtype %q, want I16/U16", name, e.Dtype)
	}
	if len(raw)%2 != 0 {
		return nil, 0, fmt.Errorf("%s odd byte length %d", name, len(raw))
	}
	n := len(raw) / 2
	if n == 0 || n%2 != 0 {
		return nil, 0, fmt.Errorf("%s holds %d int16, want 2*G", name, n)
	}
	g := n / 2
	groups := make([]exl2Group, g)
	off := 0
	for i := 0; i < g; i++ {
		bits := int(int16(binary.LittleEndian.Uint16(raw[(2*i)*2:])))
		size := int(int16(binary.LittleEndian.Uint16(raw[(2*i+1)*2:])))
		if size <= 0 {
			return nil, 0, fmt.Errorf("%s group %d non-positive size %d", name, i, size)
		}
		groups[i] = exl2Group{bits: bits, off: off, size: size}
		off += size
	}
	return groups, off, nil
}

func exl2ReadU32Words(sf *safetensorsFile, name string) ([]uint32, error) {
	raw, e, err := exl2TensorRaw(sf, name)
	if err != nil {
		return nil, err
	}
	if e.Dtype != "I32" && e.Dtype != "U32" {
		return nil, fmt.Errorf("%s dtype %q, want I32/U32", name, e.Dtype)
	}
	if len(raw)%4 != 0 {
		return nil, fmt.Errorf("%s byte length %d not /4", name, len(raw))
	}
	n := len(raw) / 4
	words := make([]uint32, n)
	for i := 0; i < n; i++ {
		words[i] = binary.LittleEndian.Uint32(raw[i*4:])
	}
	return words, nil
}

func exl2ReadInvPerm(sf *safetensorsFile, name string, in int) ([]int32, error) {
	words, err := exl2ReadU32Words(sf, name)
	if err != nil {
		return nil, err
	}
	if len(words) != in {
		return nil, fmt.Errorf("%s len %d != group-derived in %d", name, len(words), in)
	}
	perm := make([]int32, len(words))
	for i, w := range words {
		perm[i] = int32(w)
	}
	return perm, nil
}

// exl2ReadF16Vec reads an f16/f32 1-D tensor into a float32 vector.
func exl2ReadF16Vec(sf *safetensorsFile, name string) ([]float32, error) {
	raw, e, err := exl2TensorRaw(sf, name)
	if err != nil {
		return nil, err
	}
	f32, err := decodeSafetensorF32(name, e, raw)
	if err != nil {
		return nil, err
	}
	out := make([]float32, len(f32)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(f32[i*4:]))
	}
	return out, nil
}

// exl2ReadCodes reads q_weight (int32 bit-stream) into out*rowWords uint32 words.
func exl2ReadCodes(sf *safetensorsFile, name string, out, rowWords int) ([]uint32, error) {
	codes, err := exl2ReadU32Words(sf, name)
	if err != nil {
		return nil, err
	}
	if len(codes) != out*rowWords {
		return nil, fmt.Errorf("%s holds %d words, want out*rowWords %d", name, len(codes), out*rowWords)
	}
	return codes, nil
}

// exl2TensorRaw fetches a tensor's raw bytes + entry from the safetensors header.
func exl2TensorRaw(sf *safetensorsFile, name string) ([]byte, stEntry, error) {
	rawHdr, ok := sf.hdr[name]
	if !ok {
		return nil, stEntry{}, fmt.Errorf("missing tensor %s", name)
	}
	var e stEntry
	if err := json.Unmarshal(rawHdr, &e); err != nil {
		return nil, stEntry{}, fmt.Errorf("entry %s: %w", name, err)
	}
	b, err := sf.tensorBytes(e)
	if err != nil {
		return nil, stEntry{}, fmt.Errorf("read %s: %w", name, err)
	}
	return b, e, nil
}
