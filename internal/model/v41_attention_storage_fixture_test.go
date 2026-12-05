package model

import (
	"encoding/binary"
	"math"
	"testing"
)

func v41StorageConfig(t *testing.T) Config {
	t.Helper()
	_, cfg := readDeepSeekV41Config(t)
	cfg.NumLayers = 1
	cfg.HiddenSize = 256
	cfg.NumHeads = 2
	cfg.HeadDim = 128
	cfg.QKNopeHeadDim = 64
	cfg.QKRopeHeadDim = 64
	cfg.QLoraRank = 256
	cfg.OLoraRank = 128
	cfg.OGroups = 2
	cfg.MoEIntermediateSize = 256
	cfg.VocabSize = 8
	if !cfg.IsDeepSeekV41() || cfg.DeepSeekV41 == nil {
		t.Fatalf("storage config lost V4.1 identity")
	}
	return cfg
}

type v41StorageLeaf struct {
	leaf    string
	out, in int
	grouped bool
}

func v41StorageLeaves(cfg Config) []v41StorageLeaf {
	qHeadDim := cfg.NumHeads * cfg.HeadDim
	oDim := cfg.OGroups * cfg.OLoraRank
	return []v41StorageLeaf{
		{leaf: "attn.wq_a.weight", out: cfg.QLoraRank, in: cfg.HiddenSize},
		{leaf: "attn.wq_b.weight", out: qHeadDim, in: cfg.QLoraRank},
		{leaf: "attn.wkv.weight", out: v41KVLoraRankReduced(cfg), in: cfg.HiddenSize},
		{leaf: "attn.wo_a.weight", out: cfg.OLoraRank, in: qHeadDim, grouped: true},
		{leaf: "attn.wo_b.weight", out: cfg.HiddenSize, in: oDim},
	}
}

func v41StorageBuildModel(cfg Config) *Model {
	H := cfg.HiddenSize
	qHeadDim := cfg.NumHeads * cfg.HeadDim
	oDim := cfg.OGroups * cfg.OLoraRank
	tensors := []synthTensor{
		{layerName(0, "attn.wq_a.weight"), []int{cfg.QLoraRank, H}},
		{layerName(0, "attn.wq_b.weight"), []int{qHeadDim, cfg.QLoraRank}},
		{layerName(0, "attn.wkv.weight"), []int{v41KVLoraRankReduced(cfg), H}},
		{layerName(0, "attn.wo_a.weight"), []int{cfg.OLoraRank, qHeadDim}},
		{layerName(0, "attn.wo_b.weight"), []int{H, oDim}},
	}
	man, raw := synthBuildRaw(tensors, synthMatmulFill)
	return &Model{Cfg: cfg, manifest: man, raw: raw}
}

func v41StorageAnalyticBlock(d, minVal float32, scNibbles [8]byte, codeBytes [64]byte) ([]byte, []float32) {
	blk := make([]byte, q2kBlockBytes)
	for g := 0; g < 8; g++ {
		blk[g] = scNibbles[g]
	}
	copy(blk[16:16+64], codeBytes[:])
	putF16LE(blk[80:], d)
	putF16LE(blk[82:], minVal)
	want := v41StorageScalarExpect(blk)
	return blk, want
}

func v41StorageScalarExpect(blk []byte) []float32 {
	scales := blk[:16]
	q := blk[16:80]
	d := f16ToF32(binary.LittleEndian.Uint16(blk[80:]))
	min := f16ToF32(binary.LittleEndian.Uint16(blk[82:]))
	out := make([]float32, 256)
	qi, is := 0, 0
	for n := 0; n < 256; n += 128 {
		shift := uint(0)
		for j := 0; j < 4; j++ {
			sc := scales[is]
			is++
			dl, ml := d*float32(sc&0x0f), min*float32(sc>>4)
			tab := [4]float32{0 - ml, dl - ml, dl*2 - ml, dl*3 - ml}
			for l := 0; l < 16; l++ {
				out[n+j*32+l] = tab[(q[qi+l]>>shift)&3]
			}
			sc = scales[is]
			is++
			dl, ml = d*float32(sc&0x0f), min*float32(sc>>4)
			tab = [4]float32{0 - ml, dl - ml, dl*2 - ml, dl*3 - ml}
			for l := 0; l < 16; l++ {
				out[n+j*32+16+l] = tab[(q[qi+16+l]>>shift)&3]
			}
			shift += 2
		}
		qi += 32
	}
	return out
}

func v41StorageQ2KRaw(out, in int) ([]byte, []float32) {
	nblk := in / 256
	var scNibbles [8]byte
	var codeBytes [64]byte
	for g := 0; g < 8; g++ {
		scNibbles[g] = byte((g%3)+1) | byte((g%2)<<4) // low: d-nibble 1..3, high: min-nibble 0/1
	}
	for i := range codeBytes {
		codeBytes[i] = byte((i*37 + 11) % 256)
	}
	blk, wantBlock := v41StorageAnalyticBlock(0.5, 0.25, scNibbles, codeBytes)

	raw := make([]byte, out*nblk*len(blk))
	want := make([]float32, out*in)
	for o := 0; o < out; o++ {
		for b := 0; b < nblk; b++ {
			copy(raw[(o*nblk+b)*len(blk):], blk)
			copy(want[o*in+b*256:], wantBlock)
		}
	}
	return raw, want
}

func v41StorageInstallQ2K(m *Model, l int, leaf string, out, in int) []float32 {
	name := layerName(l, leaf)
	delete(m.manifest, name)
	if m.kqw == nil {
		m.kqw = map[string]*kQuantTensor{}
	}
	raw, want := v41StorageQ2KRaw(out, in)
	m.kqw[name] = quantizeKQuantFromRaw(raw, out, in, kindQ2K)
	return want
}

func putF16LE(dst []byte, v float32) {
	binary.LittleEndian.PutUint16(dst, f32ToF16Exact(v))
}

func f32ToF16Exact(v float32) uint16 {
	bits := math.Float32bits(v)
	sign := uint16(bits>>16) & 0x8000
	exp := int((bits >> 23) & 0xff)
	mant := bits & 0x7fffff
	if v == 0 {
		return sign
	}
	newexp := exp - 127 + 15
	if newexp <= 0 || newexp >= 31 || mant&0x1fff != 0 {
		panic("f32ToF16Exact: value not exactly representable in f16")
	}
	return sign | uint16(newexp<<10) | uint16(mant>>13)
}

func f16ToF32(h uint16) float32 {
	return math.Float32frombits(F16BitsToF32Bits(h))
}
