//go:build amd64

package model

import "unsafe"

//go:noescape
func awqDequantRowAsmAVX2(dst *float32, scale float32, src *byte, nbytes int)

//go:noescape
func awqDequantRowAsmAVX512(dst *float32, scale float32, src *byte, nbytes int)

//go:noescape
func awqDotProductAsmAVX2(src *byte, scale float32, x *float32, nbytes int) float32

//go:noescape
func awqDotProductAsmAVX512(src *byte, scale float32, x *float32, nbytes int) float32

// AWQ SIMD block widths, in packed source bytes (2 weights per byte).
const (
	awqBlockBytesAVX2   = 4 // 4 bytes = 8 weights per AVX2 block
	awqBlockBytesAVX512 = 8 // 8 bytes = 16 weights per AVX-512 block
)

func awqDequantRowSIMD(dst []float32, scale float32, src *byte, n, blockBytes int) {
	nb := n / 2                    // packed bytes (2 weights per byte)
	full := nb &^ (blockBytes - 1) // whole SIMD blocks
	if full > 0 {
		if blockBytes == awqBlockBytesAVX512 {
			awqDequantRowAsmAVX512(&dst[0], scale, src, full)
		} else {
			awqDequantRowAsmAVX2(&dst[0], scale, src, full)
		}
	}
	if full < nb {
		srcSlice := unsafe.Slice(src, nb)
		awqDequantRowScalar(dst[full*2:], scale, &srcSlice[full], (nb-full)*2)
	}
}

func awqDotProductSIMD(src *byte, scale float32, x *float32, n, blockBytes int) float32 {
	nb := n / 2
	full := nb &^ (blockBytes - 1)
	var acc float32
	if full > 0 {
		if blockBytes == awqBlockBytesAVX512 {
			acc = awqDotProductAsmAVX512(src, scale, x, full)
		} else {
			acc = awqDotProductAsmAVX2(src, scale, x, full)
		}
	}
	if full < nb {
		srcSlice := unsafe.Slice(src, nb)
		xSlice := unsafe.Slice(x, n)
		acc += awqDotProductScalar(&srcSlice[full], scale, &xSlice[full*2], (nb-full)*2)
	}
	return acc
}

func awqDequantRowAVX2(dst []float32, scale float32, src *byte, n int) {
	awqDequantRowSIMD(dst, scale, src, n, awqBlockBytesAVX2)
}

func awqDequantRowAVX512(dst []float32, scale float32, src *byte, n int) {
	awqDequantRowSIMD(dst, scale, src, n, awqBlockBytesAVX512)
}

func awqDotProductAVX2(src *byte, scale float32, x *float32, n int) float32 {
	return awqDotProductSIMD(src, scale, x, n, awqBlockBytesAVX2)
}

func awqDotProductAVX512(src *byte, scale float32, x *float32, n int) float32 {
	return awqDotProductSIMD(src, scale, x, n, awqBlockBytesAVX512)
}
