package model

import (
	"encoding/binary"
	"fmt"
	"math"
)

const (
	ROCmFP4BlockSize = 32

	ROCmFP4BlockBytes = 18

	// ROCmFP4RawBlockBPW is the raw bits per weight of a block (18*8 / 32 = 4.5 bits).
	ROCmFP4RawBlockBPW = 4.5

	ROCmFP4BitsPerWeight = 4.26

	// Q4_0_ROCMFP4_FAST is the canonical layout identifier matching q38rocm / ROCmFPX.
	Q4_0_ROCMFP4_FAST = "Q4_0_ROCMFP4_FAST"

	// ROCmFP4LayoutName is an alias for the format identifier.
	ROCmFP4LayoutName = Q4_0_ROCMFP4_FAST

	// Qwen38Params is the canonical parameter count for Qwen 3.8 27B (27 billion parameters).
	Qwen38Params int64 = 27_000_000_000

	// ROCmFP4Qwen38ActiveWeightGiB is the active weight footprint for Qwen 3.8 27B in GiB (~13.55 GiB).
	ROCmFP4Qwen38ActiveWeightGiB float64 = 13.55
)

func Qwen38ActiveWeightBytesROCmFP4() int64 {
	g := ROCmFP4Qwen38ActiveWeightGiB
	return int64(g * 1024.0 * 1024.0 * 1024.0)
}

func ComputeActiveWeightBytesROCmFP4(params int64) int64 {
	if params == Qwen38Params {
		return Qwen38ActiveWeightBytesROCmFP4()
	}
	bpw := ROCmFP4BitsPerWeight
	return int64(float64(params) * (bpw / 8.0))
}

var rocmfp4E2M1Values = [16]float32{
	0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
	float32(math.Copysign(0, -1)), -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
}

type Block32ROCmFP4 struct {
	Scale uint16   // IEEE 754 binary16 scale factor (shared by all 32 lanes, little-endian)
	Data  [16]byte // 32 packed 4-bit E2M1 elements (low nibble: even lane, high nibble: odd lane)
}

// ROCmFP4Block is an alias for Block32ROCmFP4.
type ROCmFP4Block = Block32ROCmFP4

// ROCmFP4Tensor holds a 2D matrix or 1D vector quantized in ROCmFP4 format.
type ROCmFP4Tensor struct {
	Rows        int
	Cols        int
	NumElements int
	Blocks      []ROCmFP4Block
}

func Float32ToFP16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 31) & 0x1)
	exp := int((bits >> 23) & 0xFF)
	mant := bits & 0x7FFFFF

	if exp == 255 {
		if mant != 0 {
			return (sign << 15) | 0x7E00 // NaN
		}
		return (sign << 15) | 0x7C00 // Inf
	}

	exp16 := exp - 127 + 15
	if exp16 >= 31 {
		return (sign << 15) | 0x7C00 // overflow to Inf
	}
	if exp16 <= 0 {
		if exp16 < -10 {
			return sign << 15 // underflow to zero
		}
		mantVal := mant | 0x800000
		shift := uint(14 - exp16)
		mant16 := uint16(mantVal >> shift)
		rem := mantVal & ((uint32(1) << shift) - 1)
		half := uint32(1) << (shift - 1)
		if rem > half || (rem == half && (mant16&1 != 0)) {
			mant16++
		}
		if mant16 == 0x400 {
			return (sign << 15) | (1 << 10) // rounded into normal range: exp=1, mant=0
		}
		return (sign << 15) | mant16
	}

	rem := mant & 0x1fff
	mant16 := uint16(mant >> 13)
	if rem > 0x1000 || (rem == 0x1000 && (mant16&1 != 0)) {
		mant16++
		if mant16 == 0x400 {
			exp16++
			mant16 = 0
		}
	}
	if exp16 >= 31 {
		return (sign << 15) | 0x7C00 // overflow to Inf
	}
	return (sign << 15) | (uint16(exp16) << 10) | mant16
}

// FP16ToFloat32 converts IEEE 754 binary16 bits to float32.
func FP16ToFloat32(h uint16) float32 {
	return math.Float32frombits(F16BitsToF32Bits(h))
}

// quantizeE2M1 finds the closest 4-bit E2M1 code (0..15) for normalized value v = x / scale.
func quantizeE2M1(v float32) byte {
	var sign byte
	target := v
	if math.Signbit(float64(v)) {
		sign = 0x8
		target = -v
	}

	var code byte
	switch {
	case target < 0.25:
		code = 0 // 0.0
	case target < 0.75:
		code = 1 // 0.5
	case target < 1.25:
		code = 2 // 1.0
	case target < 1.75:
		code = 3 // 1.5
	case target < 2.5:
		code = 4 // 2.0
	case target < 3.5:
		code = 5 // 3.0
	case target < 5.0:
		code = 6 // 4.0
	default:
		code = 7 // 6.0
	}
	return sign | code
}

// QuantizeROCmFP4Block quantizes exactly 32 float32 elements into a single ROCmFP4Block.
func QuantizeROCmFP4Block(src []float32) ROCmFP4Block {
	if len(src) != ROCmFP4BlockSize {
		panic(fmt.Sprintf("rocmfp4: block requires %d elements, got %d", ROCmFP4BlockSize, len(src)))
	}

	var maxAbs float32
	for _, v := range src {
		a := v
		if a < 0 {
			a = -a
		}
		if a > maxAbs {
			maxAbs = a
		}
	}

	if maxAbs == 0 {
		return ROCmFP4Block{}
	}

	// Max E2M1 magnitude is 6.0.
	d := maxAbs / 6.0
	scaleFP16 := Float32ToFP16(d)
	scale := FP16ToFloat32(scaleFP16)
	if scale == 0 {
		return ROCmFP4Block{}
	}

	invScale := 1.0 / scale
	var blk ROCmFP4Block
	blk.Scale = scaleFP16

	for j := 0; j < 16; j++ {
		c0 := quantizeE2M1(src[2*j] * invScale)
		c1 := quantizeE2M1(src[2*j+1] * invScale)
		blk.Data[j] = c0 | (c1 << 4)
	}

	return blk
}

// DequantizeROCmFP4Block dequantizes one ROCmFP4Block into exactly 32 float32 values in dst.
func DequantizeROCmFP4Block(b ROCmFP4Block, dst []float32) {
	if len(dst) < ROCmFP4BlockSize {
		panic(fmt.Sprintf("rocmfp4: destination slice must have at least %d elements, got %d", ROCmFP4BlockSize, len(dst)))
	}
	scale := FP16ToFloat32(b.Scale)
	for j := 0; j < 16; j++ {
		packed := b.Data[j]
		c0 := packed & 0x0f
		c1 := packed >> 4
		dst[2*j] = scale * rocmfp4E2M1Values[c0]
		dst[2*j+1] = scale * rocmfp4E2M1Values[c1]
	}
}

func DequantizeBlock32ROCmFP4(dst []float32, src []byte, scales []uint16, n int) {
	if n <= 0 {
		return
	}
	if len(dst) < n {
		panic(fmt.Sprintf("rocmfp4: dst buffer length %d < n %d", len(dst), n))
	}
	neededBlocks := (n + ROCmFP4BlockSize - 1) / ROCmFP4BlockSize
	neededBytes := (n + 1) / 2
	if len(src) < neededBytes {
		panic(fmt.Sprintf("rocmfp4: src buffer length %d < needed %d bytes", len(src), neededBytes))
	}
	if len(scales) < neededBlocks {
		panic(fmt.Sprintf("rocmfp4: scales buffer length %d < needed %d scales", len(scales), neededBlocks))
	}

	fullBlocks := n / ROCmFP4BlockSize
	for b := 0; b < fullBlocks; b++ {
		scale := FP16ToFloat32(scales[b])
		srcOff := b * 16
		dstOff := b * 32

		// 32-lane SIMD vector register unpack
		for j := 0; j < 16; j++ {
			packed := src[srcOff+j]
			c0 := packed & 0x0f
			c1 := packed >> 4
			dst[dstOff+2*j] = scale * rocmfp4E2M1Values[c0]
			dst[dstOff+2*j+1] = scale * rocmfp4E2M1Values[c1]
		}
	}

	// Handle trailing elements if n is not an exact multiple of 32
	remainder := n % ROCmFP4BlockSize
	if remainder > 0 {
		b := fullBlocks
		scale := FP16ToFloat32(scales[b])
		srcOff := b * 16
		dstOff := b * 32
		for i := 0; i < remainder; i++ {
			byteIdx := i / 2
			packed := src[srcOff+byteIdx]
			var code byte
			if i%2 == 0 {
				code = packed & 0x0f
			} else {
				code = packed >> 4
			}
			dst[dstOff+i] = scale * rocmfp4E2M1Values[code]
		}
	}
}

// UnpackROCmFP4Block unpacks a block into its decoded scale, the 32 4-bit codes, and the 32 float values.
func UnpackROCmFP4Block(b ROCmFP4Block) (scale float32, codes [32]byte, values [32]float32) {
	scale = FP16ToFloat32(b.Scale)
	for j := 0; j < 16; j++ {
		packed := b.Data[j]
		c0 := packed & 0x0f
		c1 := packed >> 4
		codes[2*j] = c0
		codes[2*j+1] = c1
		values[2*j] = scale * rocmfp4E2M1Values[c0]
		values[2*j+1] = scale * rocmfp4E2M1Values[c1]
	}
	return scale, codes, values
}

// UnpackROCmFP4Bytes unpacks a raw 18-byte block slice into scale, codes, and values.
func UnpackROCmFP4Bytes(blockBytes []byte) (scale float32, codes [32]byte, values [32]float32, err error) {
	if len(blockBytes) != ROCmFP4BlockBytes {
		return 0, codes, values, fmt.Errorf("rocmfp4: block requires %d bytes, got %d", ROCmFP4BlockBytes, len(blockBytes))
	}
	var b ROCmFP4Block
	b.Scale = binary.LittleEndian.Uint16(blockBytes[0:2])
	copy(b.Data[:], blockBytes[2:18])
	scale, codes, values = UnpackROCmFP4Block(b)
	return scale, codes, values, nil
}

func ValidateROCmFP4Dimensions(rows, cols int) error {
	if rows <= 0 || cols <= 0 {
		return fmt.Errorf("rocmfp4: invalid dimensions [%d, %d]: both dimensions must be positive", rows, cols)
	}
	if cols%ROCmFP4BlockSize != 0 {
		return fmt.Errorf("rocmfp4: column dimension %d is not a multiple of block size %d (violates RDNA 3/3.5 half-wave vector stride)",
			cols, ROCmFP4BlockSize)
	}
	return nil
}

func ValidateROCmFP4Layout(numElements int, rawBytes []byte) error {
	if numElements <= 0 {
		return fmt.Errorf("rocmfp4: numElements must be positive, got %d", numElements)
	}
	if numElements%ROCmFP4BlockSize != 0 {
		return fmt.Errorf("rocmfp4: numElements %d is not a multiple of block size %d", numElements, ROCmFP4BlockSize)
	}

	numBlocks := numElements / ROCmFP4BlockSize
	wantBytes := numBlocks * ROCmFP4BlockBytes
	if len(rawBytes) != wantBytes {
		return fmt.Errorf("rocmfp4: byte length mismatch: got %d bytes, expected %d bytes for %d elements (%d blocks)",
			len(rawBytes), wantBytes, numElements, numBlocks)
	}

	// Validate scales
	for i := 0; i < numBlocks; i++ {
		scaleBits := binary.LittleEndian.Uint16(rawBytes[i*ROCmFP4BlockBytes : i*ROCmFP4BlockBytes+2])
		scale := FP16ToFloat32(scaleBits)
		if math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) {
			return fmt.Errorf("rocmfp4: block %d carries invalid scale factor (bits 0x%04x)", i, scaleBits)
		}
	}
	return nil
}

func QuantizeROCmFP4(src []float32, rows, cols int) (*ROCmFP4Tensor, error) {
	if err := ValidateROCmFP4Dimensions(rows, cols); err != nil {
		return nil, err
	}
	total := rows * cols
	if len(src) != total {
		return nil, fmt.Errorf("rocmfp4: source length %d does not match rows*cols=%d", len(src), total)
	}

	numBlocks := total / ROCmFP4BlockSize
	blocks := make([]ROCmFP4Block, numBlocks)
	for i := 0; i < numBlocks; i++ {
		offset := i * ROCmFP4BlockSize
		blocks[i] = QuantizeROCmFP4Block(src[offset : offset+ROCmFP4BlockSize])
	}

	return &ROCmFP4Tensor{
		Rows:        rows,
		Cols:        cols,
		NumElements: total,
		Blocks:      blocks,
	}, nil
}

// QuantizeROCmFP4Slice quantizes a 1D slice whose length is a multiple of 32.
func QuantizeROCmFP4Slice(src []float32) (*ROCmFP4Tensor, error) {
	if len(src) == 0 || len(src)%ROCmFP4BlockSize != 0 {
		return nil, fmt.Errorf("rocmfp4: slice length %d must be non-zero and a multiple of %d", len(src), ROCmFP4BlockSize)
	}
	return QuantizeROCmFP4(src, 1, len(src))
}

// DequantizeROCmFP4 reconstructs all float32 values from the tensor.
func DequantizeROCmFP4(t *ROCmFP4Tensor) []float32 {
	if t == nil || len(t.Blocks) == 0 {
		return nil
	}
	out := make([]float32, len(t.Blocks)*ROCmFP4BlockSize)
	for i, blk := range t.Blocks {
		DequantizeROCmFP4Block(blk, out[i*ROCmFP4BlockSize:(i+1)*ROCmFP4BlockSize])
	}
	if t.NumElements > 0 && len(out) > t.NumElements {
		out = out[:t.NumElements]
	}
	return out
}

// DequantizeROCmFP4Bytes dequantizes a raw contiguous byte buffer of ROCmFP4 blocks.
func DequantizeROCmFP4Bytes(raw []byte) ([]float32, error) {
	if len(raw) == 0 || len(raw)%ROCmFP4BlockBytes != 0 {
		return nil, fmt.Errorf("rocmfp4: byte length %d must be non-zero and a multiple of block bytes %d",
			len(raw), ROCmFP4BlockBytes)
	}
	numBlocks := len(raw) / ROCmFP4BlockBytes
	out := make([]float32, numBlocks*ROCmFP4BlockSize)

	for i := 0; i < numBlocks; i++ {
		offset := i * ROCmFP4BlockBytes
		var blk ROCmFP4Block
		blk.Scale = binary.LittleEndian.Uint16(raw[offset : offset+2])
		copy(blk.Data[:], raw[offset+2:offset+ROCmFP4BlockBytes])
		DequantizeROCmFP4Block(blk, out[i*ROCmFP4BlockSize:(i+1)*ROCmFP4BlockSize])
	}
	return out, nil
}

// Bytes serializes the tensor's blocks into a contiguous byte slice.
func (t *ROCmFP4Tensor) Bytes() []byte {
	if t == nil || len(t.Blocks) == 0 {
		return nil
	}
	raw := make([]byte, len(t.Blocks)*ROCmFP4BlockBytes)
	for i, blk := range t.Blocks {
		off := i * ROCmFP4BlockBytes
		binary.LittleEndian.PutUint16(raw[off:off+2], blk.Scale)
		copy(raw[off+2:off+ROCmFP4BlockBytes], blk.Data[:])
	}
	return raw
}

// ROCmFP4FromBytes reconstructs an ROCmFP4Tensor from serialized raw bytes.
func ROCmFP4FromBytes(raw []byte, rows, cols int) (*ROCmFP4Tensor, error) {
	if err := ValidateROCmFP4Dimensions(rows, cols); err != nil {
		return nil, err
	}
	total := rows * cols
	if err := ValidateROCmFP4Layout(total, raw); err != nil {
		return nil, err
	}

	numBlocks := total / ROCmFP4BlockSize
	blocks := make([]ROCmFP4Block, numBlocks)
	for i := 0; i < numBlocks; i++ {
		off := i * ROCmFP4BlockBytes
		blocks[i].Scale = binary.LittleEndian.Uint16(raw[off : off+2])
		copy(blocks[i].Data[:], raw[off+2:off+ROCmFP4BlockBytes])
	}

	return &ROCmFP4Tensor{
		Rows:        rows,
		Cols:        cols,
		NumElements: total,
		Blocks:      blocks,
	}, nil
}

// ByteSize returns the total packed byte size of this tensor.
func (t *ROCmFP4Tensor) ByteSize() int64 {
	if t == nil {
		return 0
	}
	return int64(len(t.Blocks) * ROCmFP4BlockBytes)
}

func ROCmFP4MatVec(t *ROCmFP4Tensor, x []float32) ([]float32, error) {
	if t == nil {
		return nil, fmt.Errorf("rocmfp4: tensor is nil")
	}
	if len(x) != t.Cols {
		return nil, fmt.Errorf("rocmfp4: vector length %d does not match cols %d", len(x), t.Cols)
	}
	blocksPerRow := t.Cols / ROCmFP4BlockSize
	y := make([]float32, t.Rows)
	var blkBuf [ROCmFP4BlockSize]float32

	for r := 0; r < t.Rows; r++ {
		var sum float32
		rowBlockOffset := r * blocksPerRow
		for b := 0; b < blocksPerRow; b++ {
			blk := t.Blocks[rowBlockOffset+b]
			DequantizeROCmFP4Block(blk, blkBuf[:])
			xOffset := b * ROCmFP4BlockSize
			for i := 0; i < ROCmFP4BlockSize; i++ {
				sum += blkBuf[i] * x[xOffset+i]
			}
		}
		y[r] = sum
	}
	return y, nil
}

// ROCmFP4Metadata returns the self-describing FP4Metadata preset for this format.
func ROCmFP4Metadata() FP4Metadata {
	return ROCmFP4MetadataPreset()
}
