package compute

import (
	"math"
)

// The host oracle separates binary32 multiplication from integer BF16 RNE.
// Faulted output bytes are never claimed as published NaN payloads.
func v41IndexScaleBF16Oracle(input, scale float32) (uint32, bool) {
	product := float32(input * scale)
	bits := math.Float32bits(product)
	rounded := (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
	return rounded, bits&0x7f800000 == 0x7f800000 || rounded&0x7f800000 == 0x7f800000
}
