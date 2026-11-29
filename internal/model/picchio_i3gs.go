// SPDX-License-Identifier: Apache-2.0

package model

import (
	"errors"
	"fmt"
	"math"
)

const (
	// PicchioI3GroupSize is the number of weights per INT3 gs64 group.
	PicchioI3GroupSize = 64
	// PicchioI3GroupBytes is 16 bytes low 2-bit plane + 8 bytes high 1-bit plane.
	PicchioI3GroupBytes = 24
	picchioI3ScaleFloor = 1e-8
)

// QuantizeI3GS64 quantizes a row-major float32 matrix [rows, cols] into INT3 gs64
// bit-planes (24 bytes/group) and per-group float32 scales. cols must be a multiple of 64.
func QuantizeI3GS64(src []float32, rows, cols int) (planes []byte, scales []float32, err error) {
	if rows <= 0 || cols <= 0 || cols%PicchioI3GroupSize != 0 {
		return nil, nil, fmt.Errorf("model: invalid i3gs64 shape [%d,%d]", rows, cols)
	}
	if len(src) != rows*cols {
		return nil, nil, fmt.Errorf("model: i3gs64 input len %d != %d", len(src), rows*cols)
	}
	ng := cols / PicchioI3GroupSize
	planes = make([]byte, rows*ng*PicchioI3GroupBytes)
	scales = make([]float32, rows*ng)

	for r := 0; r < rows; r++ {
		for g := 0; g < ng; g++ {
			base := r*cols + g*PicchioI3GroupSize
			var amax float32
			for i := 0; i < PicchioI3GroupSize; i++ {
				v := float32(math.Abs(float64(src[base+i])))
				if v > amax {
					amax = v
				}
			}
			sc := amax / 3.5
			if sc < picchioI3ScaleFloor {
				sc = picchioI3ScaleFloor
			}
			scales[r*ng+g] = sc
			inv := 1.0 / sc

			pBase := (r*ng + g) * PicchioI3GroupBytes
			low := planes[pBase : pBase+16]
			high := planes[pBase+16 : pBase+24]
			for i := 0; i < PicchioI3GroupSize; i++ {
				q := int(math.Round(float64(src[base+i] * inv)))
				if q < -4 {
					q = -4
				} else if q > 3 {
					q = 3
				}
				code := byte(q + 4)
				low[i>>2] |= (code & 0x03) << (uint(i&3) * 2)
				if (code & 0x04) != 0 {
					high[i>>3] |= 1 << uint(i&7)
				}
			}
		}
	}
	return planes, scales, nil
}

// DequantizeI3GS64 reconstructs float32 values from INT3 gs64 bit-planes and scales.
func DequantizeI3GS64(planes []byte, scales []float32, rows, cols int) ([]float32, error) {
	if rows <= 0 || cols <= 0 || cols%PicchioI3GroupSize != 0 {
		return nil, fmt.Errorf("model: invalid i3gs64 shape [%d,%d]", rows, cols)
	}
	ng := cols / PicchioI3GroupSize
	if len(planes) != rows*ng*PicchioI3GroupBytes {
		return nil, fmt.Errorf("model: i3gs64 planes len %d != %d", len(planes), rows*ng*PicchioI3GroupBytes)
	}
	if len(scales) != rows*ng {
		return nil, fmt.Errorf("model: i3gs64 scales len %d != %d", len(scales), rows*ng)
	}
	out := make([]float32, rows*cols)
	for r := 0; r < rows; r++ {
		for g := 0; g < ng; g++ {
			sc := scales[r*ng+g]
			pBase := (r*ng + g) * PicchioI3GroupBytes
			low := planes[pBase : pBase+16]
			high := planes[pBase+16 : pBase+24]
			outBase := r*cols + g*PicchioI3GroupSize
			for i := 0; i < PicchioI3GroupSize; i++ {
				cLow := (low[i>>2] >> (uint(i&3) * 2)) & 0x03
				cHigh := (high[i>>3] >> uint(i&7)) & 0x01
				code := int(cLow | (cHigh << 2))
				out[outBase+i] = float32(code-4) * sc
			}
		}
	}
	return out, nil
}

// MatMulI3GS64 computes y = W * x where W is quantized [rows, cols] and x is [cols].
func MatMulI3GS64(planes []byte, scales []float32, x []float32, rows, cols int) ([]float32, error) {
	if len(x) != cols {
		return nil, errors.New("model: i3gs64 vector length mismatch")
	}
	w, err := DequantizeI3GS64(planes, scales, rows, cols)
	if err != nil {
		return nil, err
	}
	y := make([]float32, rows)
	for r := 0; r < rows; r++ {
		var sum float32
		rowOff := r * cols
		for c := 0; c < cols; c++ {
			sum += w[rowOff+c] * x[c]
		}
		y[r] = sum
	}
	return y, nil
}
