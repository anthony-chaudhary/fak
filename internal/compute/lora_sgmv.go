package compute

import (
	"errors"
	"fmt"
	"math"
)

var (
	// ErrLoRASGMVInvalidArgs is the closed refusal for malformed SGMV geometry or segments.
	ErrLoRASGMVInvalidArgs = errors.New("compute: lora sgmv invalid arguments")
)

// SGMVSegment describes a contiguous token slice in a batch sharing one LoRA adapter.
type SGMVSegment struct {
	Start int
	Len   int
	A     Tensor
	B     Tensor
	Scale float32
}

// LoRASGMVBackend is an optional extension for backends that apply multi-LoRA
// deltas directly on device via segmented gather matrix-vector (SGMV) without
// reading y back to the host.
type LoRASGMVBackend interface {
	ApplyLoRASGMV(y, x Tensor, segments []SGMVSegment, totalTokens, in, out int) error
}

// ValidateSGMVSegments validates batch dimensions and non-overlapping segment bounds.
func ValidateSGMVSegments(segments []SGMVSegment, totalTokens, in, out int) error {
	if totalTokens < 0 || in <= 0 || out <= 0 {
		return fmt.Errorf("%w: totalTokens=%d in=%d out=%d", ErrLoRASGMVInvalidArgs, totalTokens, in, out)
	}
	if len(segments) == 0 || totalTokens == 0 {
		return nil
	}
	prevEnd := 0
	for i, seg := range segments {
		if seg.Start < 0 || seg.Len < 0 || seg.Start+seg.Len > totalTokens {
			return fmt.Errorf("%w: segment[%d] [%d,%d) out of [0,%d)", ErrLoRASGMVInvalidArgs, i, seg.Start, seg.Start+seg.Len, totalTokens)
		}
		if seg.Start < prevEnd {
			return fmt.Errorf("%w: segment[%d] start=%d overlaps previous end=%d", ErrLoRASGMVInvalidArgs, i, seg.Start, prevEnd)
		}
		prevEnd = seg.Start + seg.Len
		if seg.Len == 0 {
			continue
		}
		if math.IsNaN(float64(seg.Scale)) || math.IsInf(float64(seg.Scale), 0) {
			return fmt.Errorf("%w: segment[%d] non-finite scale=%v", ErrLoRASGMVInvalidArgs, i, seg.Scale)
		}
		if seg.A.buf == nil || seg.B.buf == nil {
			return fmt.Errorf("%w: segment[%d] nil factor tensor", ErrLoRASGMVInvalidArgs, i)
		}
		aShape := seg.A.Shape
		bShape := seg.B.Shape
		if len(aShape) != 2 || len(bShape) != 2 {
			return fmt.Errorf("%w: segment[%d] factors must be 2D (A=%v B=%v)", ErrLoRASGMVInvalidArgs, i, aShape, bShape)
		}
		rank := aShape[0]
		if rank <= 0 || aShape[1] != in || bShape[0] != out || bShape[1] != rank {
			return fmt.Errorf("%w: segment[%d] shape mismatch A=%v B=%v want [%d,%d]/[%d,%d]", ErrLoRASGMVInvalidArgs, i, aShape, bShape, rank, in, out, rank)
		}
	}
	return nil
}

// ApplyLoRASGMV applies segmented LoRA deltas y[row] += scale * B * (A * x[row])
// directly on CPU-resident slices without extra host allocations per token.
func (c *cpuBackend) ApplyLoRASGMV(y, x Tensor, segments []SGMVSegment, totalTokens, in, out int) error {
	if y.buf == nil || x.buf == nil {
		return fmt.Errorf("%w: nil y or x tensor", ErrLoRASGMVInvalidArgs)
	}
	if err := ValidateSGMVSegments(segments, totalTokens, in, out); err != nil {
		return err
	}
	if len(segments) == 0 || totalTokens == 0 {
		return nil
	}
	yd, okY := c.Host(y)
	xd, okX := c.Host(x)
	if !okY || !okX {
		return fmt.Errorf("%w: y and x must be host-resident f32 tensors", ErrLoRASGMVInvalidArgs)
	}
	if len(yd) < totalTokens*out || len(xd) < totalTokens*in {
		return fmt.Errorf("%w: tensor length mismatch y=%d (want >=%d) x=%d (want >=%d)",
			ErrLoRASGMVInvalidArgs, len(yd), totalTokens*out, len(xd), totalTokens*in)
	}
	var scratch []float32
	for _, seg := range segments {
		if seg.Len == 0 || seg.Scale == 0 {
			continue
		}
		aData, okA := c.Host(seg.A)
		bData, okB := c.Host(seg.B)
		if !okA || !okB {
			return fmt.Errorf("%w: factor tensors must be host-resident f32", ErrLoRASGMVInvalidArgs)
		}
		rank := seg.A.Shape[0]
		if cap(scratch) < rank {
			scratch = make([]float32, rank)
		}
		tmp := scratch[:rank]
		for row := seg.Start; row < seg.Start+seg.Len; row++ {
			xRow := xd[row*in : (row+1)*in]
			yRow := yd[row*out : (row+1)*out]
			for r := 0; r < rank; r++ {
				aRow := aData[r*in : (r+1)*in]
				var dot float32
				for i := 0; i < in; i++ {
					dot += aRow[i] * xRow[i]
				}
				tmp[r] = dot * seg.Scale
			}
			for o := 0; o < out; o++ {
				bRow := bData[o*rank : (o+1)*rank]
				var acc float32
				for r := 0; r < rank; r++ {
					acc += bRow[r] * tmp[r]
				}
				yRow[o] += acc
			}
		}
	}
	return nil
}
