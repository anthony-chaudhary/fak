// SPDX-License-Identifier: Apache-2.0
package compute

import (
	"errors"
	"fmt"
	"math"
	"math/bits"
)

// V41ExactRoutedBatchBackend is the optional batched, bit-exact V4.1 routed
// SwiGLU seam (ds41-g4-device-moe-sync-batch-20261130). It replaces the
// per-pick host round trip of the gate/up seam (read gate, read up, host
// SwiGLU, upload the down operand) with one resident activation per pick and
// one gathered end-of-layer readback, so a decode layer's K picks cost one
// activation upload and one readback instead of about five syncs per pick.
//
// Bit-exactness against the host route is by construction, not tolerance:
//   - the SiLU is a lookup of V41ExactSiLULUT, built on the host by the same
//     float32(math.Exp(float64(-z))) formula the host route evaluates, indexed
//     by the BF16-published gate (every gate the host activates is BF16, so
//     65536 entries plus one for the clamp limit cover the whole domain);
//   - the two products (silu*up, then *route weight) use V41ExactMulF32Bits,
//     an integer-only IEEE binary32 round-to-nearest-even multiply, so device
//     flush-to-zero, fast-math or FMA contraction flags cannot change a bit;
//   - BF16 rounding, the clamp comparisons and the finite checks are integer.
//
// Any lane the host route would refuse (a non-finite projection, product or
// published operand) sets a fault bit instead of a value; the caller then
// declines the whole layer so the per-pick route raises its own typed error.
type V41ExactRoutedBatchBackend interface {
	// V41ExactRoutedBatchAvailable reports live readiness of the seam.
	V41ExactRoutedBatchAvailable() bool
	// V41ExactRoutedSwiGLUBatch publishes one down operand per pick:
	// acts[p][i] = V41ExactRoutedLane(gates[p][i], ups[p][i], limit, weights[p]).
	// status is a resident V41ExactRoutedStatusWords record; nothing is read back.
	V41ExactRoutedSwiGLUBatch(gates, ups []Tensor, weights []float32, limit float32) (acts []Tensor, status Tensor, err error)
	// V41ExactRoutedGather concatenates rows (each width wide) and then the
	// status record into one resident F32 tensor of len(rows)*width +
	// V41ExactRoutedStatusWords values, so one Read returns the whole layer.
	V41ExactRoutedGather(rows []Tensor, width int, status Tensor) (Tensor, error)
}

const (
	// V41ExactRoutedMaxPicks bounds one batch; the kernels take per-pick
	// pointers by value.
	V41ExactRoutedMaxPicks = 8
	// V41ExactSiLULUTLen is 65536 BF16 gate patterns plus the clamp limit.
	V41ExactSiLULUTLen = 65537
	// V41ExactRoutedStatusWords is the 16-byte status record.
	V41ExactRoutedStatusWords = 4
)

// ErrV41ExactRoutedDeclined marks a non-numeric admission refusal (stream
// capture, fault latch, an operand that is not a plain resident device buffer,
// or an allocation miss): the caller declines the layer to the per-pick route
// rather than treating it as a backend failure.
var ErrV41ExactRoutedDeclined = errors.New("compute: v41 exact routed batch declined")

// Fault bits, in host-route order.
const (
	V41ExactFaultProjection   uint32 = 1 << 0 // non-finite gate/up projection
	V41ExactFaultPublished    uint32 = 1 << 1 // BF16 gate/up publication overflowed
	V41ExactFaultActivation   uint32 = 1 << 2 // silu(gate)*up not finite
	V41ExactFaultWeighted     uint32 = 1 << 3 // activation*route weight not finite
	V41ExactFaultDownOperand  uint32 = 1 << 4 // BF16 down operand overflowed
	v41ExactFaultKnownMask           = V41ExactFaultProjection | V41ExactFaultPublished | V41ExactFaultActivation | V41ExactFaultWeighted | V41ExactFaultDownOperand
	v41ExactF32ExponentMask   uint32 = 0x7f800000
	v41ExactF32SignMask       uint32 = 0x80000000
	v41ExactF32MantissaMask   uint32 = 0x007fffff
	v41ExactF32ImplicitBit    uint64 = 1 << 23
	v41ExactLUTLimitIndex            = V41ExactSiLULUTLen - 1
	v41ExactF32ExponentBias          = 127
	v41ExactF32MantissaBits          = 23
	v41ExactF32MaxBiasedExp          = 255
	v41ExactF32SubnormalScale        = 149 // 2^-149 is the binary32 subnormal unit
	v41ExactF32ProductExpBias        = 2 * (v41ExactF32ExponentBias + v41ExactF32MantissaBits)
)

// V41ExactSiLU is the host route's SiLU, z / (1 + float32(exp(-z))), kept
// expression-identical to internal/model's silu so the LUT reproduces it.
func V41ExactSiLU(z float32) float32 { return z / (1 + float32(math.Exp(float64(-z)))) }

// V41ExactSiLULUT returns V41ExactSiLU of every BF16 bit pattern (index =
// high 16 bits of the float32) followed by V41ExactSiLU(limit). Entries for
// non-finite patterns are never read: such gates fault before the lookup.
func V41ExactSiLULUT(limit float32) []float32 {
	lut := make([]float32, V41ExactSiLULUTLen)
	for b := 0; b < 1<<16; b++ {
		z := math.Float32frombits(uint32(b) << 16)
		if v41ExactNonFinite(uint32(b) << 16) {
			continue
		}
		lut[b] = V41ExactSiLU(z)
	}
	lut[v41ExactLUTLimitIndex] = V41ExactSiLU(limit)
	return lut
}

func v41ExactNonFinite(b uint32) bool { return b&v41ExactF32ExponentMask == v41ExactF32ExponentMask }

// V41ExactRoundBF16Bits is round-to-nearest-even BF16 publication on raw bits,
// identical to the host v41RoundBF16 and the device publication.
func V41ExactRoundBF16Bits(b uint32) uint32 { return (b + 0x7fff + ((b >> 16) & 1)) & 0xffff0000 }

// V41ExactMulF32Bits is IEEE binary32 a*b with round-to-nearest-even and
// gradual underflow, computed with integers only. Inputs must be finite; an
// overflow returns the signed infinity, exactly as the hardware product would.
func V41ExactMulF32Bits(a, b uint32) uint32 {
	sign := (a ^ b) & v41ExactF32SignMask
	ea, ma := int((a>>v41ExactF32MantissaBits)&0xff), uint64(a&v41ExactF32MantissaMask)
	eb, mb := int((b>>v41ExactF32MantissaBits)&0xff), uint64(b&v41ExactF32MantissaMask)
	if ea == 0 {
		ea = 1
	} else {
		ma |= v41ExactF32ImplicitBit
	}
	if eb == 0 {
		eb = 1
	} else {
		mb |= v41ExactF32ImplicitBit
	}
	if ma == 0 || mb == 0 {
		return sign
	}
	p := ma * mb // exact: < 2^48
	e := ea + eb - v41ExactF32ProductExpBias
	n := bits.Len64(p) - 1
	biased := n + e + v41ExactF32ExponentBias
	if biased >= 1 {
		m := v41ExactShiftRNE(p, n-v41ExactF32MantissaBits)
		if m >= 1<<24 {
			m >>= 1
			biased++
		}
		if biased >= v41ExactF32MaxBiasedExp {
			return sign | v41ExactF32ExponentMask
		}
		return sign | uint32(biased)<<v41ExactF32MantissaBits | uint32(m)&v41ExactF32MantissaMask
	}
	// Subnormal (or rounds up to the smallest normal, whose encoding is the
	// same integer 2^23): units of 2^-149.
	return sign | uint32(v41ExactShiftRNE(p, -(e+v41ExactF32SubnormalScale)))
}

// v41ExactShiftRNE returns p * 2^-s rounded to nearest even (s may be <= 0).
func v41ExactShiftRNE(p uint64, s int) uint64 {
	if s <= 0 {
		return p << uint(-s)
	}
	if s > 60 {
		return 0 // p < 2^48 is below half an ulp
	}
	q := p >> uint(s)
	rem := p & (1<<uint(s) - 1)
	half := uint64(1) << uint(s-1)
	if rem > half || (rem == half && q&1 == 1) {
		q++
	}
	return q
}

// v41ExactOrdered maps finite binary32 bits to an integer with the same order
// (-0 and +0 compare equal), so clamps never touch a flushing FP compare.
func v41ExactOrdered(b uint32) int64 {
	if b&v41ExactF32SignMask != 0 {
		return -int64(b &^ v41ExactF32SignMask)
	}
	return int64(b)
}

// V41ExactRoutedLane is the scalar oracle for one lane of the batch. It is the
// host route BF16(gate), BF16(up) -> clamp -> silu(gate)*up -> *weight ->
// BF16, returning the published bits and the fault bits (0 when published).
// The CUDA kernel is a line-for-line port of this function.
func V41ExactRoutedLane(gate, up uint32, limit, weight float32, lut []float32) (uint32, uint32) {
	var fault uint32
	if v41ExactNonFinite(gate) || v41ExactNonFinite(up) {
		fault |= V41ExactFaultProjection
	}
	gr, ur := V41ExactRoundBF16Bits(gate), V41ExactRoundBF16Bits(up)
	if v41ExactNonFinite(gr) || v41ExactNonFinite(ur) {
		fault |= V41ExactFaultPublished
	}
	if fault != 0 {
		return 0, fault
	}
	s := math.Float32bits(lut[gr>>16])
	if limit > 0 {
		lb := math.Float32bits(limit)
		if v41ExactOrdered(gr) > v41ExactOrdered(lb) {
			s = math.Float32bits(lut[v41ExactLUTLimitIndex])
		}
		if v41ExactOrdered(ur) > v41ExactOrdered(lb) {
			ur = lb
		} else if nb := lb | v41ExactF32SignMask; v41ExactOrdered(ur) < v41ExactOrdered(nb) {
			ur = nb
		}
	}
	f := V41ExactMulF32Bits(s, ur)
	if v41ExactNonFinite(f) {
		return 0, V41ExactFaultActivation
	}
	w := V41ExactMulF32Bits(f, math.Float32bits(weight))
	if v41ExactNonFinite(w) {
		return 0, V41ExactFaultWeighted
	}
	out := V41ExactRoundBF16Bits(w)
	if v41ExactNonFinite(out) {
		return 0, V41ExactFaultDownOperand
	}
	return out, 0
}

// V41ExactRoutedStatus decodes the gathered status tail. A non-zero fault is a
// numeric verdict (decline to the per-pick route); an unknown bit or a bad
// record is an error.
func V41ExactRoutedStatus(tail []float32) (uint32, error) {
	if len(tail) != V41ExactRoutedStatusWords {
		return 0, fmt.Errorf("compute: v41 exact routed status has %d words, want %d", len(tail), V41ExactRoutedStatusWords)
	}
	fault := math.Float32bits(tail[0])
	for _, w := range tail[1:] {
		if math.Float32bits(w) != 0 {
			return 0, fmt.Errorf("compute: v41 exact routed status reserved word set")
		}
	}
	if fault&^v41ExactFaultKnownMask != 0 {
		return 0, fmt.Errorf("compute: v41 exact routed status unknown fault bits %#x", fault)
	}
	return fault, nil
}

// ValidateV41ExactRoutedBatch checks the shared batch shape contract.
func ValidateV41ExactRoutedBatch(gates, ups []Tensor, weights []float32, limit float32) (int, error) {
	k := len(gates)
	if k == 0 || k > V41ExactRoutedMaxPicks || len(ups) != k || len(weights) != k {
		return 0, fmt.Errorf("compute: v41 exact routed batch wants 1..%d matched picks, got gates=%d ups=%d weights=%d", V41ExactRoutedMaxPicks, k, len(ups), len(weights))
	}
	if v41ExactNonFinite(math.Float32bits(limit)) {
		return 0, fmt.Errorf("compute: v41 exact routed batch limit not finite")
	}
	n := -1
	for p := 0; p < k; p++ {
		if v41ExactNonFinite(math.Float32bits(weights[p])) {
			return 0, fmt.Errorf("compute: v41 exact routed batch weight %d not finite", p)
		}
		for _, t := range []Tensor{gates[p], ups[p]} {
			if t.Dtype != F32 || t.Numel() <= 0 {
				return 0, fmt.Errorf("compute: v41 exact routed batch wants non-empty F32 projections")
			}
			if n < 0 {
				n = t.Numel()
			} else if t.Numel() != n {
				return 0, fmt.Errorf("compute: v41 exact routed batch projection width %d, want %d", t.Numel(), n)
			}
		}
	}
	return n, nil
}
