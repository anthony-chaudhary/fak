package metalgemm

import (
	"fmt"
	"math"
)

// RotatedInputKey identifies a distinct input activation buffer and its epoch
// so sibling projections (e.g. Q/K/V, Q/K/V/Z, Gate/Up) reuse one rotation.
type RotatedInputKey struct {
	InputID   uint64
	Epoch     uint64
	BlockSize int
}

// RotatedInputCache caches Hadamard-rotated activations keyed by RotatedInputKey
// so each distinct input is rotated at most once across sibling projections.
type RotatedInputCache struct {
	entries   map[RotatedInputKey][]float32
	Rotations int
	CacheHits int
}

// NewRotatedInputCache constructs an empty rotated-activation cache.
func NewRotatedInputCache() *RotatedInputCache {
	return &RotatedInputCache{
		entries: make(map[RotatedInputKey][]float32),
	}
}

// Invalidate removes all cached rotated activations for a new forward step.
func (c *RotatedInputCache) Invalidate() {
	clear(c.entries)
}

// GetOrRotate returns the signed block-diagonal WHT of x for key, computing
// and caching it on first access and reusing the cached slice on subsequent
// sibling lookups with the same key.
func (c *RotatedInputCache) GetOrRotate(key RotatedInputKey, x []float32, signs []float32) ([]float32, error) {
	if key.BlockSize <= 0 || key.BlockSize&(key.BlockSize-1) != 0 {
		return nil, fmt.Errorf("metalgemm: rotated input block size must be positive power of two, got %d", key.BlockSize)
	}
	if len(x) == 0 || len(x)%key.BlockSize != 0 {
		return nil, fmt.Errorf("metalgemm: rotated input length %d must be non-zero multiple of %d", len(x), key.BlockSize)
	}
	if len(signs) != 0 && len(signs) != len(x) {
		return nil, fmt.Errorf("metalgemm: signs length %d != input length %d", len(signs), len(x))
	}

	if cached, ok := c.entries[key]; ok {
		c.CacheHits++
		return cached, nil
	}

	rot := make([]float32, len(x))
	if len(signs) == len(x) {
		for i := range x {
			rot[i] = x[i] * signs[i]
		}
	} else {
		copy(rot, x)
	}

	scale := float32(1.0 / math.Sqrt(float64(key.BlockSize)))
	for base := 0; base < len(rot); base += key.BlockSize {
		chunk := rot[base : base+key.BlockSize]
		for span := 1; span < len(chunk); span *= 2 {
			for b := 0; b < len(chunk); b += span * 2 {
				for j := b; j < b+span; j++ {
					u := chunk[j]
					v := chunk[j+span]
					chunk[j] = u + v
					chunk[j+span] = u - v
				}
			}
		}
		for j := range chunk {
			chunk[j] *= scale
		}
	}

	c.entries[key] = rot
	c.Rotations++
	return rot, nil
}

// Q2SiblingMatrix describes one ternary Q2_0 matrix (4 codes per byte, 32
// weights per scale block) participating in a stacked sibling GEMV.
type Q2SiblingMatrix struct {
	Name   string
	Out    int
	In     int
	Codes  []byte    // [Out * (In/32) * 8]
	Scales []float32 // [Out * (In/32)]
}

// StackedQ2GemvDescriptor packs multiple sibling 2-bit weight matrices that
// share one input vector into a single stacked GEMV launch descriptor.
type StackedQ2GemvDescriptor struct {
	In            int
	TotalOut      int
	OutputOffsets []int
	Siblings      []Q2SiblingMatrix
	LaunchesSaved int
}

// BuildStackedQ2GemvDescriptor validates and packs sibling Q2_0 matrices into
// one stacked descriptor.
func BuildStackedQ2GemvDescriptor(siblings []Q2SiblingMatrix) (StackedQ2GemvDescriptor, error) {
	var desc StackedQ2GemvDescriptor
	if len(siblings) == 0 {
		return desc, fmt.Errorf("metalgemm: stacked q2 descriptor requires at least one sibling")
	}
	inDim := siblings[0].In
	if inDim <= 0 || inDim%32 != 0 {
		return desc, fmt.Errorf("metalgemm: q2 input dim %d must be positive multiple of 32", inDim)
	}
	nblk := inDim / 32

	offsets := make([]int, len(siblings))
	copied := make([]Q2SiblingMatrix, len(siblings))
	totalOut := 0
	for i, s := range siblings {
		if s.In != inDim {
			return desc, fmt.Errorf("metalgemm: sibling %d (%s) In=%d != %d", i, s.Name, s.In, inDim)
		}
		if s.Out <= 0 {
			return desc, fmt.Errorf("metalgemm: sibling %d (%s) Out=%d must be positive", i, s.Name, s.Out)
		}
		if len(s.Codes) != s.Out*nblk*8 {
			return desc, fmt.Errorf("metalgemm: sibling %d (%s) codes len %d != %d", i, s.Name, len(s.Codes), s.Out*nblk*8)
		}
		if len(s.Scales) != s.Out*nblk {
			return desc, fmt.Errorf("metalgemm: sibling %d (%s) scales len %d != %d", i, s.Name, len(s.Scales), s.Out*nblk)
		}
		offsets[i] = totalOut
		totalOut += s.Out
		copied[i] = s
	}

	desc = StackedQ2GemvDescriptor{
		In:            inDim,
		TotalOut:      totalOut,
		OutputOffsets: offsets,
		Siblings:      copied,
		LaunchesSaved: len(siblings) - 1,
	}
	return desc, nil
}

// ExecuteStackedQ2Gemv evaluates the stacked 2-bit GEMV over x into out
// (length TotalOut), decoding each ternary code c as d*(c-2).
func ExecuteStackedQ2Gemv(desc StackedQ2GemvDescriptor, x []float32, out []float32) error {
	if len(x) != desc.In {
		return fmt.Errorf("metalgemm: stacked q2 input len %d != %d", len(x), desc.In)
	}
	if len(out) != desc.TotalOut {
		return fmt.Errorf("metalgemm: stacked q2 output len %d != %d", len(out), desc.TotalOut)
	}
	nblk := desc.In / 32
	for sIdx, sib := range desc.Siblings {
		off := desc.OutputOffsets[sIdx]
		for r := 0; r < sib.Out; r++ {
			var acc float32
			for b := 0; b < nblk; b++ {
				blkIdx := r*nblk + b
				d := sib.Scales[blkIdx]
				codeBase := blkIdx * 8
				xBase := b * 32
				var blkAcc float32
				for byteIdx := 0; byteIdx < 8; byteIdx++ {
					packed := sib.Codes[codeBase+byteIdx]
					for k := 0; k < 4; k++ {
						c := int((packed >> (2 * k)) & 0x3)
						w := float32(c - 2)
						blkAcc += w * x[xBase+byteIdx*4+k]
					}
				}
				acc += d * blkAcc
			}
			out[off+r] = acc
		}
	}
	return nil
}
