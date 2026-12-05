package model

import (
	"math"
	"os"
)

type DeviceWorkspaceSpec struct {
	NumLayers      int
	MaxSeq         int
	BlockSize      int
	HeadDim        int
	NumHeads       int
	ValueDim       int
	IndexHeadDim   int
	CompressFactor int
	PDLEnvVar      string
}

type DevicePlacementPlan struct {
	NumLayers         int
	MaxSeq            int
	MaxBlocks         int
	BlockSize         int
	SharedKVBytes     int64
	IndexKeyBytes     int64
	CompIndexKeyBytes int64
	ScratchBytes      int64
	WorkspaceBytes    int64
	PDLEnabled        bool
	ZeroSync          bool
}

type M4DevicePlan = DevicePlacementPlan

func NewDevicePlacementPlan(spec DeviceWorkspaceSpec) DevicePlacementPlan {
	maxSeq := spec.MaxSeq
	if maxSeq < 0 {
		maxSeq = 0
	}
	blockSize := spec.BlockSize
	if blockSize <= 0 {
		blockSize = 64
	}
	maxBlocks := (maxSeq + blockSize - 1) / blockSize
	compress := spec.CompressFactor
	if compress <= 0 {
		compress = 1
	}
	maxWin := (maxSeq + compress - 1) / compress
	layers := spec.NumLayers
	if layers < 0 {
		layers = 0
	}
	vDim := spec.ValueDim
	if vDim <= 0 {
		vDim = spec.HeadDim
	}
	sharedKVBytes := int64(layers) * int64(maxSeq) * int64(spec.HeadDim) * 4
	indexKeyBytes := int64(layers) * int64(maxSeq) * int64(spec.IndexHeadDim) * 4
	compIndexKeyBytes := int64(layers) * int64(maxWin) * int64(spec.IndexHeadDim) * 4
	qBytes := int64(spec.NumHeads) * int64(spec.HeadDim) * 4
	outBytes := int64(spec.NumHeads) * int64(vDim) * 4
	admBytes := int64(maxSeq) * 4
	packBytes := int64(maxBlocks) * 4
	scratchBytes := qBytes + outBytes + admBytes + packBytes
	workspaceBytes := sharedKVBytes + indexKeyBytes + compIndexKeyBytes + scratchBytes
	pdlEnabled := false
	if spec.PDLEnvVar != "" {
		pdlEnabled = os.Getenv(spec.PDLEnvVar) == "1"
	}
	return DevicePlacementPlan{
		NumLayers:         layers,
		MaxSeq:            maxSeq,
		MaxBlocks:         maxBlocks,
		BlockSize:         blockSize,
		SharedKVBytes:     sharedKVBytes,
		IndexKeyBytes:     indexKeyBytes,
		CompIndexKeyBytes: compIndexKeyBytes,
		ScratchBytes:      scratchBytes,
		WorkspaceBytes:    workspaceBytes,
		PDLEnabled:        pdlEnabled,
		ZeroSync:          true,
	}
}

func NewM4DevicePlan(cfg Config, maxSeq int) M4DevicePlan {
	return NewDevicePlacementPlan(DeviceWorkspaceSpec{
		NumLayers:      cfg.NumLayers,
		MaxSeq:         maxSeq,
		BlockSize:      cfg.IndexBlockSize,
		HeadDim:        cfg.HeadDim,
		NumHeads:       cfg.NumHeads,
		ValueDim:       cfg.msa2ValueDim(),
		IndexHeadDim:   cfg.IndexHeadDim,
		CompressFactor: cfg.msa2CompressFactor(),
		PDLEnvVar:      "FAK_M4_PDL",
	})
}

func PackMSA2ScoreID(score float32, blockID uint16) uint32 {
	h := float32ToFP16Bits(score)
	var ord uint16
	if (h & 0x8000) != 0 {
		ord = ^h
	} else {
		ord = h ^ 0x8000
	}
	return (uint32(ord) << 16) | uint32(blockID)
}

func UnpackMSA2ScoreID(packed uint32) (float32, uint16) {
	ord := uint16(packed >> 16)
	blockID := uint16(packed & 0xFFFF)
	var h uint16
	if (ord & 0x8000) != 0 {
		h = ord ^ 0x8000
	} else {
		h = ^ord
	}
	return fp16BitsToFloat32(h), blockID
}

func SpeculativeOnlineSoftmax(scores []float32, blockSize int) ([]float32, int) {
	if len(scores) == 0 {
		return nil, 0
	}
	if blockSize <= 0 {
		blockSize = 64
	}
	probs := make([]float32, len(scores))
	fallbacks := 0

	b0End := blockSize
	if b0End > len(scores) {
		b0End = len(scores)
	}
	m := scores[0]
	for i := 1; i < b0End; i++ {
		if scores[i] > m {
			m = scores[i]
		}
	}
	var sum float32
	for i := 0; i < b0End; i++ {
		e := float32(math.Exp(float64(scores[i] - m)))
		probs[i] = e
		sum += e
	}

	for b0 := b0End; b0 < len(scores); b0 += blockSize {
		bEnd := b0 + blockSize
		if bEnd > len(scores) {
			bEnd = len(scores)
		}
		mb := scores[b0]
		for i := b0 + 1; i < bEnd; i++ {
			if scores[i] > mb {
				mb = scores[i]
			}
		}
		if mb > m {
			fallbacks++
			alpha := float32(math.Exp(float64(m - mb)))
			for i := 0; i < b0; i++ {
				probs[i] *= alpha
			}
			sum *= alpha
			m = mb
		}
		for i := b0; i < bEnd; i++ {
			e := float32(math.Exp(float64(scores[i] - m)))
			probs[i] = e
			sum += e
		}
	}

	if sum > 0 {
		inv := 1.0 / sum
		for i := range probs {
			probs[i] *= inv
		}
	}
	return probs, fallbacks
}

func float32ToFP16Bits(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16((b >> 16) & 0x8000)
	exp := int((b >> 23) & 0xFF)
	mant := b & 0x7FFFFF
	if exp == 0xFF {
		if mant != 0 {
			return sign | 0x7E00
		}
		return sign | 0x7C00
	}
	exp = exp - 127 + 15
	if exp >= 31 {
		return sign | 0x7C00
	}
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		mant = (mant | 0x800000) >> uint(1-exp)
		return sign | uint16((mant+0x1000)>>13)
	}
	half := sign | uint16(exp<<10) | uint16(mant>>13)
	if (mant&0x1FFF) > 0x1000 || ((mant&0x1FFF) == 0x1000 && (half&1) != 0) {
		half++
	}
	return half
}

func fp16BitsToFloat32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32((h >> 10) & 0x1F)
	mant := uint32(h & 0x03FF)
	if exp == 0 {
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		for (mant & 0x0400) == 0 {
			mant <<= 1
			exp--
		}
		exp++
		mant &= ^uint32(0x0400)
	} else if exp == 31 {
		if mant == 0 {
			return math.Float32frombits(sign | 0x7F800000)
		}
		return math.Float32frombits(sign | 0x7FC00000 | (mant << 13))
	}
	exp = exp + (127 - 15)
	return math.Float32frombits(sign | (exp << 23) | (mant << 13))
}
