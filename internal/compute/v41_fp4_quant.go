package compute

import (
	"errors"
	"fmt"
	"math"
)

// ErrV41FP4Unavailable reports that the loaded CUDA image has no native
// block-scaled FP4 MMA (sm_120a/sm_120f), so the DS4.1 FP4 GEMM refuses to run.
var ErrV41FP4Unavailable = errors.New("compute: V41 FP4 dense GEMM needs a native sm_120a/sm_120f image")

// v41FP4KTile is the K extent of one block-scaled MMA. K is padded to a multiple of it.
const v41FP4KTile = 64

// v41FP4MaxScaleCode is the largest UE4M3 code (448.0); larger codes are NaN in the MMA.
const v41FP4MaxScaleCode = 0x7e

// Operand layout for NVFP4 dense weights and activations (defined once here; the
// CUDA kernels in cuda/v41_fp4_dense_gemm.cuh read exactly this):
//
//   kPad = K rounded up to a multiple of 64.
//   packed: rows * kPad/2 bytes. Row r starts at r*kPad/2. Byte j holds K=2j in
//     the low nibble and K=2j+1 in the high nibble. A nibble is an E2M1 code:
//     bit 3 sign, bits 2..1 exponent, bit 0 mantissa.
//   scales: rows * kPad/16 bytes. Byte b of row r is the UE4M3 code of the block
//     covering K in [16b, 16b+16). Codes are 0..0x7e.
//   Padded K columns [K, kPad) hold nibble 0 and scale code 0.
//   Weights: value ~= e2m1(nibble) * ue4m3(scale) * tensorScale (one FP32 per tensor).
//   Activations: the same packed/scales layout per row, with a per-row FP32 scale
//     RS = amax/(6*448) in place of tensorScale.

// V41FP4PaddedK returns K rounded up to the 64-wide MMA tile.
func V41FP4PaddedK(k int) int {
	return (k + v41FP4KTile - 1) / v41FP4KTile * v41FP4KTile
}

// v41FP4DecodeUE4M3 decodes a UE4M3 code exactly (bias 7, subnormal at exponent 0).
func v41FP4DecodeUE4M3(code byte) float32 {
	e := (uint32(code) >> 3) & 15
	m := uint32(code) & 7
	if e == 0 {
		return float32(m) * float32(math.Ldexp(1, -9))
	}
	return float32(math.Ldexp(1+float64(m)/8, int(e)-7))
}

// v41FP4BlockErr is the squared reconstruction error of one 16-value block under
// block scale sc. It mirrors block16_err in the CUDA quantizer.
func v41FP4BlockErr(v *[NVFP4BlockSize]float32, sc float32) float32 {
	var inv float32
	if sc > 0 {
		inv = 1 / sc
	}
	var err float32
	for k := 0; k < NVFP4BlockSize; k++ {
		q := nvfp4EncodeE2M1RNE(float64(v[k] * inv))
		e := float32(math.Abs(float64(v[k]))) - float32(math.Abs(float64(mxE2M1Values[q&7])))*sc
		err += e * e
	}
	return err
}

// v41FP4QuantizeBlock picks the UE4M3 block scale and E2M1 nibbles for one block.
// invGlobal is 1/rowScale (or 1/tensorScale); x holds the raw values.
func v41FP4QuantizeBlock(x []float32, invGlobal float32) (byte, [NVFP4BlockSize]byte) {
	var nib [NVFP4BlockSize]byte
	if invGlobal == 0 {
		return 0, nib
	}
	var v [NVFP4BlockSize]float32
	var amax float32
	for i := 0; i < NVFP4BlockSize; i++ {
		v[i] = x[i] * invGlobal
		if a := float32(math.Abs(float64(v[i]))); a > amax {
			amax = a
		}
	}
	first := 0
	if a6 := amax / 6; a6 > 0 {
		first = int(EncodeE4M3(a6))
	}
	if first > v41FP4MaxScaleCode {
		first = v41FP4MaxScaleCode
	}
	code := first
	sc := v41FP4DecodeUE4M3(byte(first))
	best := v41FP4BlockErr(&v, sc)
	for i := 1; i < 5; i++ {
		// Neighbour order matches the device: -1, +1, -2, +2.
		tc := first + i/2
		if i&1 == 1 {
			tc = first - (i+1)/2
		}
		if tc < 0 || tc > v41FP4MaxScaleCode {
			continue
		}
		tsc := v41FP4DecodeUE4M3(byte(tc))
		if cur := v41FP4BlockErr(&v, tsc); cur < best {
			best, code, sc = cur, tc, tsc
		}
	}
	var s float32
	if sc > 0 {
		s = invGlobal * (1 / sc)
	}
	for k := 0; k < NVFP4BlockSize; k++ {
		nib[k] = nvfp4EncodeE2M1RNE(float64(x[k]*s)) & 0x0f
	}
	return byte(code), nib
}

// v41FP4QuantizeRow quantizes one row of k values into packed (kPad/2 bytes) and
// scales (kPad/16 bytes). Both slices must be zeroed by the caller.
func v41FP4QuantizeRow(src []float32, invGlobal float32, packed, scales []byte) {
	k := len(src)
	for b := 0; b < k/NVFP4BlockSize; b++ {
		code, nib := v41FP4QuantizeBlock(src[b*NVFP4BlockSize:(b+1)*NVFP4BlockSize], invGlobal)
		scales[b] = code
		base := b * NVFP4BlockSize / 2
		for j := 0; j < NVFP4BlockSize/2; j++ {
			packed[base+j] = nib[2*j] | nib[2*j+1]<<4
		}
	}
}

// QuantizeNVFP4Rows quantizes row-major W[n][k] into the layout above with one
// FP32 tensor scale (amax/(6*448), or 1 for an all-zero tensor). It panics when
// len(w) != n*k, n or k is not positive, or k is not a multiple of 16; the
// caller owns shape validation.
func QuantizeNVFP4Rows(w []float32, n, k int) (packed, scales []byte, tensorScale float32) {
	if n <= 0 || k <= 0 || k%NVFP4BlockSize != 0 || len(w) != n*k {
		panic(fmt.Sprintf("compute: QuantizeNVFP4Rows shape n=%d k=%d len=%d invalid", n, k, len(w)))
	}
	var amax float32
	for _, v := range w {
		if a := float32(math.Abs(float64(v))); a > amax {
			amax = a
		}
	}
	tensorScale = 1
	if amax > 0 {
		tensorScale = amax / (6 * 448)
	}
	kPad := V41FP4PaddedK(k)
	packed = make([]byte, n*kPad/2)
	scales = make([]byte, n*kPad/NVFP4BlockSize)
	invGlobal := 1 / tensorScale
	for r := 0; r < n; r++ {
		v41FP4QuantizeRow(w[r*k:(r+1)*k], invGlobal,
			packed[r*kPad/2:(r+1)*kPad/2], scales[r*kPad/NVFP4BlockSize:(r+1)*kPad/NVFP4BlockSize])
	}
	return packed, scales, tensorScale
}

// DequantizeNVFP4 expands the layout back to n*k float32 values (padding dropped).
func DequantizeNVFP4(packed, scales []byte, tensorScale float32, n, k int) ([]float32, error) {
	if n <= 0 || k <= 0 || k%NVFP4BlockSize != 0 {
		return nil, fmt.Errorf("%w: dequantize shape n=%d k=%d", ErrNVFP4Shape, n, k)
	}
	kPad := V41FP4PaddedK(k)
	if len(packed) != n*kPad/2 || len(scales) != n*kPad/NVFP4BlockSize {
		return nil, fmt.Errorf("%w: NVFP4 payload has %d/%d bytes, want %d/%d",
			ErrNVFP4Input, len(packed), len(scales), n*kPad/2, n*kPad/NVFP4BlockSize)
	}
	out := make([]float32, n*k)
	for r := 0; r < n; r++ {
		for c := 0; c < k; c++ {
			nib := packed[r*kPad/2+c/2]
			if c&1 == 1 {
				nib >>= 4
			}
			sc := v41FP4DecodeUE4M3(scales[r*kPad/NVFP4BlockSize+c/NVFP4BlockSize])
			out[r*k+c] = mxE2M1Values[nib&0x0f] * sc * tensorScale
		}
	}
	return out, nil
}

// quantizeV41FP4Activations quantizes row-major X[m][k] per row, as the device
// does: RS = amax/(6*448), with a zero row mapping to all-zero codes.
func quantizeV41FP4Activations(x []float32, m, k int) (packed, scales []byte, rowScales []float32) {
	kPad := V41FP4PaddedK(k)
	packed = make([]byte, m*kPad/2)
	scales = make([]byte, m*kPad/NVFP4BlockSize)
	rowScales = make([]float32, m)
	for r := 0; r < m; r++ {
		row := x[r*k : (r+1)*k]
		var amax float32
		for _, v := range row {
			if a := float32(math.Abs(float64(v))); a > amax {
				amax = a
			}
		}
		rs := amax / (6 * 448)
		rowScales[r] = rs
		var inv float32
		if rs > 0 {
			inv = 1 / rs
		}
		v41FP4QuantizeRow(row, inv,
			packed[r*kPad/2:(r+1)*kPad/2], scales[r*kPad/NVFP4BlockSize:(r+1)*kPad/NVFP4BlockSize])
	}
	return packed, scales, rowScales
}

// ReferenceV41FP4GEMM is the host oracle for the DS4.1 FP4 dense GEMM:
// Y[m][n] = sum_k Wq[n][k] * Xq[m][k], where Wq is the dequantized weight layout
// and Xq is the activation quantized per row exactly as the device does. The
// result is accumulated in float64 and returned row-major [m][n].
func ReferenceV41FP4GEMM(packedW, scalesW []byte, tensorScale float32, n, k int, x []float32, m int) ([]float32, error) {
	if m <= 0 || len(x) != m*k {
		return nil, fmt.Errorf("%w: activations have %d elements, want %d", ErrNVFP4Input, len(x), m*k)
	}
	for i, v := range x {
		if !nvfp4Finite(v) {
			return nil, fmt.Errorf("%w: activation element %d is non-finite", ErrNVFP4Input, i)
		}
	}
	w, err := DequantizeNVFP4(packedW, scalesW, tensorScale, n, k)
	if err != nil {
		return nil, err
	}
	aPacked, aScales, aRS := quantizeV41FP4Activations(x, m, k)
	xq, err := DequantizeNVFP4(aPacked, aScales, 1, m, k)
	if err != nil {
		return nil, err
	}
	for r := 0; r < m; r++ {
		for c := 0; c < k; c++ {
			xq[r*k+c] *= aRS[r]
		}
	}
	y := make([]float32, m*n)
	for r := 0; r < m; r++ {
		xr := xq[r*k : (r+1)*k]
		for c := 0; c < n; c++ {
			wr := w[c*k : (c+1)*k]
			var acc float64
			for i := range xr {
				acc += float64(wr[i]) * float64(xr[i])
			}
			y[r*n+c] = float32(acc)
		}
	}
	return y, nil
}
