package metalgemm

import (
	"fmt"
	"math"
)

// BoundaryStoreDtype selects the output storage dtype of the fused boundary kernel.
type BoundaryStoreDtype string

const (
	BoundaryStoreF32  BoundaryStoreDtype = "f32"
	BoundaryStoreF16  BoundaryStoreDtype = "f16"
	BoundaryStoreBF16 BoundaryStoreDtype = "bf16"
)

// FusedBoundaryConfig configures the producer-fused boundary kernel:
// residual add + RMSNorm + pre-rotation signs + block-diagonal FWHT + dtype store.
type FusedBoundaryConfig struct {
	Rows       int
	Width      int
	BlockSize  int
	Eps        float32
	StoreDtype BoundaryStoreDtype
}

// FusedBoundaryReceipt records the operational summary of one fused boundary pass.
type FusedBoundaryReceipt struct {
	Rows                int
	Width               int
	BlockSize           int
	NumBlocks           int
	StoreDtype          BoundaryStoreDtype
	SavedLaunches       int
	EliminatedDRAMBytes int64
}

// FusedBoundaryOutput holds the materialized output buffer in the requested
// StoreDtype (exactly one of F32, F16, or BF16 is populated).
type FusedBoundaryOutput struct {
	F32  []float32
	F16  []uint16
	BF16 []uint16
}

// FusedBoundaryRMSNormFWHT executes the producer-fused boundary kernel:
//  1. residualOut = x + residualIn (if residualOut != nil)
//  2. normed = RMSNorm(x + residualIn, weight, eps)
//  3. signed = normed * signs
//  4. rotated = BlockDiagonalWHT(signed, blockSize)
//  5. store into cfg.StoreDtype
func FusedBoundaryRMSNormFWHT(
	cfg FusedBoundaryConfig,
	x, residualIn, weight, signs []float32,
	residualOut []float32,
) (FusedBoundaryOutput, FusedBoundaryReceipt, error) {
	var out FusedBoundaryOutput
	var receipt FusedBoundaryReceipt

	if cfg.Rows <= 0 || cfg.Width <= 0 {
		return out, receipt, fmt.Errorf("metalgemm: boundary rows and width must be positive: rows=%d width=%d", cfg.Rows, cfg.Width)
	}
	if cfg.BlockSize <= 0 || cfg.BlockSize&(cfg.BlockSize-1) != 0 {
		return out, receipt, fmt.Errorf("metalgemm: boundary block size must be positive power of two, got %d", cfg.BlockSize)
	}
	if cfg.Width%cfg.BlockSize != 0 {
		return out, receipt, fmt.Errorf("metalgemm: boundary width %d must be divisible by block size %d", cfg.Width, cfg.BlockSize)
	}
	if cfg.Eps <= 0 || math.IsNaN(float64(cfg.Eps)) || math.IsInf(float64(cfg.Eps), 0) {
		return out, receipt, fmt.Errorf("metalgemm: boundary invalid epsilon %v", cfg.Eps)
	}
	switch cfg.StoreDtype {
	case BoundaryStoreF32, BoundaryStoreF16, BoundaryStoreBF16:
	default:
		return out, receipt, fmt.Errorf("metalgemm: unsupported boundary store dtype %q", cfg.StoreDtype)
	}

	total := cfg.Rows * cfg.Width
	if len(x) != total || len(residualIn) != total {
		return out, receipt, fmt.Errorf("metalgemm: boundary x/residualIn len mismatch: want %d", total)
	}
	if len(weight) != cfg.Width || len(signs) != cfg.Width {
		return out, receipt, fmt.Errorf("metalgemm: boundary weight/signs len mismatch: want %d", cfg.Width)
	}
	if residualOut != nil && len(residualOut) != total {
		return out, receipt, fmt.Errorf("metalgemm: boundary residualOut len %d != %d", len(residualOut), total)
	}

	switch cfg.StoreDtype {
	case BoundaryStoreF32:
		out.F32 = make([]float32, total)
	case BoundaryStoreF16:
		out.F16 = make([]uint16, total)
	case BoundaryStoreBF16:
		out.BF16 = make([]uint16, total)
	}

	rowBuf := make([]float32, cfg.Width)
	scale := float32(1.0 / math.Sqrt(float64(cfg.BlockSize)))
	numBlocks := cfg.Width / cfg.BlockSize

	for r := 0; r < cfg.Rows; r++ {
		base := r * cfg.Width
		var sumSq float64
		for i := 0; i < cfg.Width; i++ {
			xi := x[base+i]
			ri := residualIn[base+i]
			if math.IsNaN(float64(xi)) || math.IsInf(float64(xi), 0) ||
				math.IsNaN(float64(ri)) || math.IsInf(float64(ri), 0) {
				return FusedBoundaryOutput{}, receipt, fmt.Errorf("metalgemm: non-finite input at index %d", base+i)
			}
			res := xi + ri
			if residualOut != nil {
				residualOut[base+i] = res
			}
			rowBuf[i] = res
			sumSq += float64(res) * float64(res)
		}

		invRMS := float32(1.0 / math.Sqrt(sumSq/float64(cfg.Width)+float64(cfg.Eps)))
		for i := 0; i < cfg.Width; i++ {
			rowBuf[i] = rowBuf[i] * invRMS * weight[i] * signs[i]
		}

		for b := 0; b < numBlocks; b++ {
			chunk := rowBuf[b*cfg.BlockSize : (b+1)*cfg.BlockSize]
			for span := 1; span < cfg.BlockSize; span *= 2 {
				for pos := 0; pos < cfg.BlockSize; pos += span * 2 {
					for j := pos; j < pos+span; j++ {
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

		switch cfg.StoreDtype {
		case BoundaryStoreF32:
			copy(out.F32[base:base+cfg.Width], rowBuf)
		case BoundaryStoreF16:
			for i := 0; i < cfg.Width; i++ {
				out.F16[base+i] = float32ToF16Bits(rowBuf[i])
			}
		case BoundaryStoreBF16:
			for i := 0; i < cfg.Width; i++ {
				out.BF16[base+i] = float32ToBF16Bits(rowBuf[i])
			}
		}
	}

	// Producer fusion eliminates 3 intermediate DRAM round-trips (residual, norm, signed/rotated f32).
	receipt = FusedBoundaryReceipt{
		Rows:                cfg.Rows,
		Width:               cfg.Width,
		BlockSize:           cfg.BlockSize,
		NumBlocks:           numBlocks,
		StoreDtype:          cfg.StoreDtype,
		SavedLaunches:       3,
		EliminatedDRAMBytes: int64(total) * 4 * 2 * 3,
	}
	return out, receipt, nil
}

func float32ToBF16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	if math.IsNaN(float64(f)) {
		return uint16(bits>>16) | 0x0040
	}
	// Round-to-nearest-even.
	lsb := (bits >> 16) & 1
	bits += 0x7FFF + lsb
	return uint16(bits >> 16)
}

func bf16BitsToFloat32(b uint16) float32 {
	return math.Float32frombits(uint32(b) << 16)
}

func float32ToF16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xFF)
	mant := bits & 0x007FFFFF

	if exp == 0xFF {
		if mant != 0 {
			return sign | 0x7E00
		}
		return sign | 0x7C00
	}

	exp16 := exp - 127 + 15
	if exp16 >= 31 {
		return sign | 0x7C00
	}
	if exp16 <= 0 {
		if exp16 < -10 {
			return sign
		}
		mant |= 0x00800000
		shift := uint(14 - exp16)
		halfMant := uint16(mant >> shift)
		roundBit := uint32(1) << (shift - 1)
		if (mant&roundBit) != 0 && ((mant&(roundBit-1)) != 0 || (halfMant&1) != 0) {
			halfMant++
		}
		return sign | halfMant
	}

	halfMant := uint16(mant >> 13)
	if (mant&0x1000) != 0 && ((mant&0x0FFF) != 0 || (halfMant&1) != 0) {
		halfMant++
		if halfMant == 0x0400 {
			halfMant = 0
			exp16++
			if exp16 >= 31 {
				return sign | 0x7C00
			}
		}
	}
	return sign | uint16(exp16<<10) | halfMant
}

func f16BitsToFloat32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32((h >> 10) & 0x1F)
	mant := uint32(h & 0x03FF)
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		for (mant & 0x0400) == 0 {
			mant <<= 1
			exp--
		}
		exp++
		mant &= 0x03FF
		return math.Float32frombits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
	case 31:
		return math.Float32frombits(sign | 0x7F800000 | (mant << 13))
	default:
		return math.Float32frombits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
	}
}
