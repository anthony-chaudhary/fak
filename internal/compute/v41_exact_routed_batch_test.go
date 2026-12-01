// SPDX-License-Identifier: Apache-2.0
package compute

import (
	"math"
	"math/rand"
	"testing"
)

// v41RoutedExactFinite reports whether binary32 bits are finite.
func v41RoutedExactFinite(b uint32) bool { return b&0x7f800000 != 0x7f800000 }

// v41RoutedExactRefBF16 is the host BF16 publication: round to nearest even on
// the raw bits, the same rule as internal/model v41RoundBF16, written against
// float32 values so the reference is independent of the integer oracle.
func v41RoutedExactRefBF16(x float32) float32 {
	b := math.Float32bits(x)
	return math.Float32frombits((b + 0x7fff + ((b >> 16) & 1)) & 0xffff0000)
}

// v41RoutedExactRefLane is the host route for one lane in plain float32 math:
// BF16(gate), BF16(up), clamp, fused silu(gate)*up, *weight, BF16 publish.
// It returns the published bits and the fault mask in the oracle's bit order.
func v41RoutedExactRefLane(gate, up, limit, weight float32) (uint32, uint32) {
	if !v41RoutedExactFinite(math.Float32bits(gate)) || !v41RoutedExactFinite(math.Float32bits(up)) {
		return 0, V41ExactFaultProjection
	}
	g := v41RoutedExactRefBF16(gate)
	u := v41RoutedExactRefBF16(up)
	if !v41RoutedExactFinite(math.Float32bits(g)) || !v41RoutedExactFinite(math.Float32bits(u)) {
		return 0, V41ExactFaultPublished
	}
	if limit > 0 {
		if g > limit {
			g = limit
		}
		if u > limit {
			u = limit
		} else if u < -limit {
			u = -limit
		}
	}
	silu := g / (1 + float32(math.Exp(float64(-g))))
	f := silu * u
	if !v41RoutedExactFinite(math.Float32bits(f)) {
		return 0, V41ExactFaultActivation
	}
	w := f * weight
	if !v41RoutedExactFinite(math.Float32bits(w)) {
		return 0, V41ExactFaultWeighted
	}
	out := v41RoutedExactRefBF16(w)
	if !v41RoutedExactFinite(math.Float32bits(out)) {
		return 0, V41ExactFaultDownOperand
	}
	return math.Float32bits(out), 0
}

// v41RoutedExactMulSample draws a finite binary32 operand from one of four
// distributions: uniform bits, exponents clustered at the subnormal boundary,
// exponents near overflow, and BF16-valued operands.
func v41RoutedExactMulSample(r *rand.Rand, dist int) uint32 {
	sign := r.Uint32() & 0x80000000
	switch dist {
	case 0:
		for {
			if b := r.Uint32(); v41RoutedExactFinite(b) {
				return b
			}
		}
	case 1:
		return sign | uint32(r.Intn(12))<<23 | r.Uint32()&0x007fffff
	case 2:
		return sign | uint32(240+r.Intn(15))<<23 | r.Uint32()&0x007fffff
	default:
		for {
			if b := r.Uint32() & 0xffff0000; v41RoutedExactFinite(b) {
				return b
			}
		}
	}
}

// v41RoutedExactMulEdges returns the edge operands: signed zeros, subnormal
// boundary values, small subnormal integers (so products land exactly on
// subnormal ties), one-ulp neighbours of 1.0, overflow neighbours, and every
// power of two from 2^-149 to 2^127.
func v41RoutedExactMulEdges() []uint32 {
	base := []uint32{
		0x00000000, 0x00000001, 0x00000002, 0x00000003, 0x00400000, 0x00200000,
		0x007fffff, 0x00800000, 0x00800001, 0x01000000, 0x00000100, 0x00010000,
		0x00c00000, 0x00800002, 0x33800000, 0x34000000,
		0x1f800000, 0x5f800000, 0x7e800000, 0x7f7fffff, 0x7f000000, 0x7f7ffffe,
		0x3f800000, 0x3f800001, 0x3f7fffff, 0x3f000000, 0x40000000, 0x3fc00000,
	}
	for m := uint32(1); m < 32; m += 2 {
		base = append(base, m)
	}
	for e := uint32(1); e <= 254; e++ {
		base = append(base, e<<23)
	}
	for s := uint32(0); s < 23; s++ {
		base = append(base, 1<<s)
	}
	edges := make([]uint32, 0, 2*len(base))
	for _, b := range base {
		edges = append(edges, b, b|0x80000000)
	}
	return edges
}

func TestV41RoutedExactMulF32Bits(t *testing.T) {
	check := func(a, b uint32) {
		t.Helper()
		want := math.Float32bits(math.Float32frombits(a) * math.Float32frombits(b))
		if got := V41ExactMulF32Bits(a, b); got != want {
			t.Fatalf("V41ExactMulF32Bits(%#08x, %#08x) = %#08x, want %#08x", a, b, got, want)
		}
	}

	// Explicit overflow, underflow and tie cases with known results.
	explicit := []struct{ a, b, want uint32 }{
		{0x7f7fffff, 0x40000000, 0x7f800000}, // max * 2 -> +Inf
		{0xff7fffff, 0x40000000, 0xff800000}, // -max * 2 -> -Inf
		{0x7f7fffff, 0xc0000000, 0xff800000}, // max * -2 -> -Inf
		{0x5f800000, 0x5f800000, 0x7f800000}, // 2^64 * 2^64 -> +Inf
		{0x7f000000, 0x7f000000, 0x7f800000}, // 2^127 * 2^127 -> +Inf
		{0x00000001, 0x3f000000, 0x00000000}, // 2^-150 is an exact tie, rounds to even 0
		{0x00000003, 0x3f000000, 0x00000002}, // 1.5 units tie, rounds to even 2
		{0x80000001, 0x3f000000, 0x80000000}, // tie to -0
		{0x80000000, 0x3f800000, 0x80000000}, // -0 * 1 = -0
		{0x00000000, 0xbf800000, 0x80000000}, // +0 * -1 = -0
		{0x007fffff, 0x3f800000, 0x007fffff}, // largest subnormal * 1
		{0x00800000, 0x3f000000, 0x00400000}, // 2^-126 * 0.5 -> subnormal 2^-127
		{0x1f800000, 0x1f800000, 0x00200000}, // 2^-64 * 2^-64 = 2^-128 = 2^21 units of 2^-149
	}
	for _, c := range explicit {
		if got := V41ExactMulF32Bits(c.a, c.b); got != c.want {
			t.Fatalf("V41ExactMulF32Bits(%#08x, %#08x) = %#08x, want %#08x", c.a, c.b, got, c.want)
		}
		check(c.a, c.b)
	}

	edges := v41RoutedExactMulEdges()
	for _, a := range edges {
		for _, b := range edges {
			check(a, b)
		}
	}

	const perDist = 500_000
	r := rand.New(rand.NewSource(0x41a1))
	for i := 0; i < 4*perDist; i++ {
		// Every (dist(a), dist(b)) combination is exercised equally.
		a := v41RoutedExactMulSample(r, i%4)
		b := v41RoutedExactMulSample(r, (i/4)%4)
		check(a, b)
	}
}

func TestV41RoutedExactLaneMatchesHostRoute(t *testing.T) {
	limits := []float32{0, -1, 7, 10, math.MaxFloat32, 7.123}
	luts := make(map[uint32][]float32, len(limits))
	for _, l := range limits {
		luts[math.Float32bits(l)] = V41ExactSiLULUT(l)
	}

	compare := func(gate, up, limit, weight float32) (uint32, uint32) {
		t.Helper()
		lut := luts[math.Float32bits(limit)]
		wantOut, wantFault := v41RoutedExactRefLane(gate, up, limit, weight)
		gotOut, gotFault := V41ExactRoutedLane(math.Float32bits(gate), math.Float32bits(up), limit, weight, lut)
		// Fault-zero-ness and the published bits must match exactly. The
		// oracle may additionally set a later fault bit: for a raw non-finite
		// gate or up it does not return before the BF16 publication check, so
		// Published is OR-ed in beside Projection. Every reference bit must
		// still be present in the oracle's mask.
		if (gotFault != 0) != (wantFault != 0) || gotOut != wantOut || wantFault&^gotFault != 0 {
			t.Fatalf("lane gate=%#08x up=%#08x limit=%#08x weight=%#08x: got out=%#08x fault=%#x, want out=%#08x fault=%#x",
				math.Float32bits(gate), math.Float32bits(up), math.Float32bits(limit), math.Float32bits(weight),
				gotOut, gotFault, wantOut, wantFault)
		}
		return gotOut, gotFault
	}

	// Explicit lanes that pin each fault bit to its host-route stage.
	inf := math.Float32frombits(0x7f800000)
	nan := math.Float32frombits(0x7fc00000)
	explicit := []struct {
		gate, up, limit, weight float32
		fault                   uint32
	}{
		{inf, 1, 0, 1, V41ExactFaultProjection},
		{nan, 1, 0, 1, V41ExactFaultProjection},
		{1, nan, 0, 1, V41ExactFaultProjection},
		{math.Float32frombits(0x7f7fffff), 1, 0, 1, V41ExactFaultPublished},
		{math.Float32frombits(0x7f7f0000), math.Float32frombits(0x3f810000), 0, 1, V41ExactFaultActivation},
		{math.Float32frombits(0x7f7f0000), 1, 0, math.MaxFloat32, V41ExactFaultWeighted},
		// gate*up = 2^64*1.6 * 2^63*1.6 lands in [0x7f7f8000, 0x7f7fffff]; BF16 publish rounds it to Inf.
		{math.Float32frombits(191<<23 | 53<<16), math.Float32frombits(190<<23 | 53<<16), 0, 1, V41ExactFaultDownOperand},
		{1, 1, 0, 1, 0},
	}
	var faults [5]int
	tally := func(fault uint32) {
		for b := 0; b < len(faults); b++ {
			if fault&(1<<b) != 0 {
				faults[b]++
			}
		}
	}
	for _, c := range explicit {
		_, fault := compare(c.gate, c.up, c.limit, c.weight)
		if c.fault == 0 && fault != 0 || c.fault != 0 && fault&c.fault != c.fault {
			t.Fatalf("explicit lane gate=%v up=%v limit=%v weight=%v: fault=%#x, want %#x", c.gate, c.up, c.limit, c.weight, fault, c.fault)
		}
		tally(fault)
	}

	weightOf := func(r *rand.Rand) float32 {
		switch r.Intn(20) {
		case 0:
			return 1
		case 1:
			return math.Float32frombits(1) // smallest subnormal
		case 2:
			return math.Float32frombits(0x007fffff)
		default:
			return float32(1 - r.Float64()) // (0, 1]
		}
	}
	sample := func(r *rand.Rand) float32 {
		switch c := r.Intn(100); {
		case c < 55: // realistic activations, |x| up to ~1e3
			scale := [...]float64{1, 10, 1000}[r.Intn(3)]
			return float32((r.Float64()*2 - 1) * scale)
		case c < 70: // tiny and subnormal, zero included
			b := r.Uint32() & 0x807fffff
			if r.Intn(3) == 0 {
				b |= uint32(1+r.Intn(8)) << 23
			}
			return math.Float32frombits(b)
		case c < 88: // huge, near 3.4e38, to reach the fault lanes
			return math.Float32frombits(r.Uint32()&0x807fffff | uint32(0xf0+r.Intn(15))<<23)
		case c < 98: // BF16-valued moderate
			return math.Float32frombits(math.Float32bits(float32(r.NormFloat64()*4)) & 0xffff0000)
		default: // any bits, including NaN and Inf
			return math.Float32frombits(r.Uint32())
		}
	}

	const lanes = 1_000_000
	r := rand.New(rand.NewSource(0x5a17))
	var published int
	for i := 0; i < lanes; i++ {
		limit := limits[i%len(limits)]
		gate, up := sample(r), sample(r)
		weight := weightOf(r)
		_, fault := compare(gate, up, limit, weight)
		if fault == 0 {
			published++
		}
		tally(fault)
	}
	t.Logf("lanes=%d published=%d faults(projection,published,activation,weighted,down)=%v", lanes, published, faults)
	for b, n := range faults {
		if n == 0 {
			t.Errorf("neither sweep nor explicit lanes reached fault bit %#x", 1<<b)
		}
	}
}

func TestV41RoutedExactSiLULUT(t *testing.T) {
	for _, limit := range []float32{0, -1, 7, 10, math.MaxFloat32, 7.123} {
		lut := V41ExactSiLULUT(limit)
		if len(lut) != V41ExactSiLULUTLen {
			t.Fatalf("limit %v: LUT len %d, want %d", limit, len(lut), V41ExactSiLULUTLen)
		}
		for b := 0; b < 1<<16; b++ {
			bits := uint32(b) << 16
			if !v41RoutedExactFinite(bits) {
				continue
			}
			want := math.Float32bits(V41ExactSiLU(math.Float32frombits(bits)))
			if got := math.Float32bits(lut[b]); got != want {
				t.Fatalf("limit %v: LUT[%#04x] (z=%#08x) = %#08x, want %#08x", limit, b, bits, got, want)
			}
		}
		want := math.Float32bits(V41ExactSiLU(limit))
		if got := math.Float32bits(lut[V41ExactSiLULUTLen-1]); got != want {
			t.Fatalf("limit %v: tail LUT = %#08x, want %#08x", limit, got, want)
		}
	}
}

func TestV41RoutedExactStatus(t *testing.T) {
	word := math.Float32frombits
	mask := V41ExactFaultProjection | V41ExactFaultPublished | V41ExactFaultActivation | V41ExactFaultWeighted | V41ExactFaultDownOperand

	fault, err := V41ExactRoutedStatus([]float32{0, 0, 0, 0})
	if err != nil || fault != 0 {
		t.Fatalf("zero status: fault=%#x err=%v, want 0 nil", fault, err)
	}
	for bit := uint(0); bit < 5; bit++ {
		want := uint32(1) << bit
		fault, err := V41ExactRoutedStatus([]float32{word(want), 0, 0, 0})
		if err != nil || fault != want {
			t.Fatalf("fault bit %d: fault=%#x err=%v, want %#x nil", bit, fault, err, want)
		}
	}
	if fault, err := V41ExactRoutedStatus([]float32{word(mask), 0, 0, 0}); err != nil || fault != mask {
		t.Fatalf("all known bits: fault=%#x err=%v, want %#x nil", fault, err, mask)
	}

	rejects := map[string][]float32{
		"unknown bit 5":          {word(1 << 5), 0, 0, 0},
		"unknown bit 31 (-0)":    {word(0x80000000), 0, 0, 0},
		"known plus unknown bit": {word(mask | 1<<7), 0, 0, 0},
		"reserved word 1":        {0, word(1), 0, 0},
		"reserved word 2":        {0, 0, word(0x3f800000), 0},
		"reserved word 3 (-0)":   {0, 0, 0, word(0x80000000)},
		"empty":                  {},
		"three words":            {0, 0, 0},
		"five words":             {0, 0, 0, 0, 0},
	}
	for name, tail := range rejects {
		if fault, err := V41ExactRoutedStatus(tail); err == nil {
			t.Fatalf("%s: accepted with fault=%#x, want error", name, fault)
		}
	}
}

func TestV41RoutedExactValidate(t *testing.T) {
	f32 := func(n int) Tensor { return NewF32(Default(), []int{n}, make([]float32, n)) }
	build := func(k, n int) ([]Tensor, []Tensor, []float32) {
		gates := make([]Tensor, k)
		ups := make([]Tensor, k)
		weights := make([]float32, k)
		for p := 0; p < k; p++ {
			gates[p], ups[p] = f32(n), f32(n)
			weights[p] = 1
		}
		return gates, ups, weights
	}

	gates, ups, weights := build(V41ExactRoutedMaxPicks, 4)
	if n, err := ValidateV41ExactRoutedBatch(gates, ups, weights, 7); err != nil || n != 4 {
		t.Fatalf("good k=%d batch: n=%d err=%v, want 4 nil", V41ExactRoutedMaxPicks, n, err)
	}
	if n, err := ValidateV41ExactRoutedBatch(gates[:1], ups[:1], weights[:1], 0); err != nil || n != 4 {
		t.Fatalf("good k=1 batch: n=%d err=%v, want 4 nil", n, err)
	}

	reject := func(name string, g, u []Tensor, w []float32, limit float32) {
		t.Helper()
		if _, err := ValidateV41ExactRoutedBatch(g, u, w, limit); err == nil {
			t.Fatalf("%s: accepted, want error", name)
		}
	}
	g9, u9, w9 := build(V41ExactRoutedMaxPicks+1, 4)
	g0, u0, w0 := build(0, 4)
	reject("k=0", g0, u0, w0, 7)
	reject("k=9", g9, u9, w9, 7)
	reject("ups length mismatch", gates, ups[:3], weights, 7)
	reject("weights length mismatch", gates, ups, weights[:3], 7)
	for _, limit := range []float32{float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN())} {
		reject("non-finite limit", gates, ups, weights, limit)
	}
	for _, w := range []float32{float32(math.Inf(1)), float32(math.NaN())} {
		bad := append([]float32(nil), weights...)
		bad[2] = w
		reject("non-finite weight", gates, ups, bad, 7)
	}

	bf16g, bf16u, _ := build(2, 4)
	bf16g[0].Dtype = BF16
	reject("BF16 gate", bf16g, bf16u, weights[:2], 7)
	f16u, _, _ := build(2, 4)
	f16u[1].Dtype = F16
	reject("F16 up", gates[:2], f16u, weights[:2], 7)

	wideUp, _, _ := build(2, 4)
	wideUp[0] = f32(5)
	reject("up width mismatch", gates[:2], wideUp, weights[:2], 7)
	wideGate, _, _ := build(2, 4)
	wideGate[1] = f32(3)
	reject("gate width mismatch", wideGate, ups[:2], weights[:2], 7)
	empty, emptyUp, _ := build(1, 0)
	reject("empty projection", empty, emptyUp, weights[:1], 7)
}
