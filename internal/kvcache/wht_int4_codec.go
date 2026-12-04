package kvcache

import (
	"fmt"
	"math"
)

const (
	WHTInt4ScaleFloor float32 = 1e-7
	WHTInt4SignSeed   uint64  = 2026
	whtInt4BlockSize          = 64
)

// IsSupportedWHTInt4HeadDim reports whether headDim is supported by WHT-INT4.
func IsSupportedWHTInt4HeadDim(headDim int) bool {
	switch headDim {
	case 64, 128, 192, 256, 320, 512:
		return true
	default:
		return false
	}
}

// WHTInt4Signs returns deterministic Rademacher {-1, +1} signs for headDim.
func WHTInt4Signs(headDim int) ([]float32, error) {
	if !IsSupportedWHTInt4HeadDim(headDim) {
		return nil, fmt.Errorf("%w: unsupported wht_int4 head_dim=%d", ErrInvalidLayout, headDim)
	}
	signs := make([]float32, headDim)
	state := WHTInt4SignSeed
	for i := range signs {
		state += 0x9e3779b97f4a7c15
		z := state
		z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
		z = (z ^ (z >> 27)) * 0x94d049bb133111eb
		z ^= z >> 31
		if z&1 == 0 {
			signs[i] = -1
		} else {
			signs[i] = 1
		}
	}
	return signs, nil
}

func whtPow2Inplace(v []float32) {
	n := len(v)
	for h := 1; h < n; h <<= 1 {
		step := h << 1
		for i := 0; i < n; i += step {
			for j := 0; j < h; j++ {
				a := v[i+j]
				b := v[i+j+h]
				v[i+j] = a + b
				v[i+j+h] = a - b
			}
		}
	}
	invSqrt := float32(1.0 / math.Sqrt(float64(n)))
	for i := range v {
		v[i] *= invSqrt
	}
}

func whtInplace(v []float32) error {
	d := len(v)
	if !IsSupportedWHTInt4HeadDim(d) {
		return fmt.Errorf("%w: unsupported wht_int4 head_dim=%d", ErrInvalidLayout, d)
	}
	if d&(d-1) == 0 {
		whtPow2Inplace(v)
		return nil
	}
	for off := 0; off < d; off += whtInt4BlockSize {
		whtPow2Inplace(v[off : off+whtInt4BlockSize])
	}
	return nil
}

// QuantizeWHTInt4 applies RWHT and symmetric INT4 nibble packing to [tokens][kvHeads][headDim].
func QuantizeWHTInt4(src []float32, kvHeads, headDim, tokens int) (packed []byte, scales []float32, err error) {
	if tokens < 0 || kvHeads <= 0 || !IsSupportedWHTInt4HeadDim(headDim) {
		return nil, nil, fmt.Errorf("%w: invalid shape tokens=%d kvHeads=%d headDim=%d", ErrInvalidLayout, tokens, kvHeads, headDim)
	}
	wantElems := tokens * kvHeads * headDim
	if len(src) != wantElems {
		return nil, nil, fmt.Errorf("%w: got %d float32 elements, want %d", ErrInvalidLayout, len(src), wantElems)
	}
	signs, err := WHTInt4Signs(headDim)
	if err != nil {
		return nil, nil, err
	}
	numVecs := tokens * kvHeads
	halfDim := headDim / 2
	packed = make([]byte, numVecs*halfDim)
	scales = make([]float32, numVecs)
	work := make([]float32, headDim)

	for v := 0; v < numVecs; v++ {
		base := v * headDim
		for i := 0; i < headDim; i++ {
			val := src[base+i]
			if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
				return nil, nil, fmt.Errorf("%w: non-finite input at vector %d index %d", ErrInvalidLayout, v, i)
			}
			work[i] = val * signs[i]
		}
		if err := whtInplace(work); err != nil {
			return nil, nil, err
		}
		var amax float32
		for i := 0; i < headDim; i++ {
			av := float32(math.Abs(float64(work[i])))
			if av > amax {
				amax = av
			}
		}
		scale := amax / 7.0
		if scale < WHTInt4ScaleFloor {
			scale = WHTInt4ScaleFloor
		}
		scales[v] = scale
		invScale := 1.0 / scale
		packBase := v * halfDim
		for i := 0; i < halfDim; i++ {
			q0 := clampWHTInt4(int(math.Round(float64(work[2*i] * invScale))))
			q1 := clampWHTInt4(int(math.Round(float64(work[2*i+1] * invScale))))
			packed[packBase+i] = byte((q0 + 8) | ((q1 + 8) << 4))
		}
	}
	return packed, scales, nil
}

// DequantizeWHTInt4 unpacks INT4 nibbles and applies inverse RWHT to [tokens][kvHeads][headDim].
func DequantizeWHTInt4(packed []byte, scales []float32, kvHeads, headDim, tokens int) ([]float32, error) {
	if tokens < 0 || kvHeads <= 0 || !IsSupportedWHTInt4HeadDim(headDim) {
		return nil, fmt.Errorf("%w: invalid shape tokens=%d kvHeads=%d headDim=%d", ErrInvalidLayout, tokens, kvHeads, headDim)
	}
	numVecs := tokens * kvHeads
	halfDim := headDim / 2
	wantPacked := numVecs * halfDim
	if len(packed) != wantPacked || len(scales) != numVecs {
		return nil, fmt.Errorf("%w: got packed=%d scales=%d, want packed=%d scales=%d", ErrInvalidLayout, len(packed), len(scales), wantPacked, numVecs)
	}
	signs, err := WHTInt4Signs(headDim)
	if err != nil {
		return nil, err
	}
	out := make([]float32, numVecs*headDim)
	for v := 0; v < numVecs; v++ {
		scale := scales[v]
		if math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) || scale < 0 {
			return nil, fmt.Errorf("%w: invalid scale %v at vector %d", ErrInvalidLayout, scale, v)
		}
		base := v * headDim
		packBase := v * halfDim
		for i := 0; i < halfDim; i++ {
			b := packed[packBase+i]
			q0 := int(b&0x0F) - 8
			q1 := int((b>>4)&0x0F) - 8
			out[base+2*i] = float32(q0) * scale
			out[base+2*i+1] = float32(q1) * scale
		}
		if err := whtInplace(out[base : base+headDim]); err != nil {
			return nil, err
		}
		for i := 0; i < headDim; i++ {
			out[base+i] *= signs[i]
		}
	}
	return out, nil
}

func clampWHTInt4(q int) int {
	if q < -7 {
		return -7
	}
	if q > 7 {
		return 7
	}
	return q
}
