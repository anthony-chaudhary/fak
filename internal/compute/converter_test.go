package compute

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"math/rand"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/computetrace"
	"github.com/anthony-chaudhary/fak/internal/kquantbits"
)

func assertFloat32BitsEqual(t *testing.T, label string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len=%d, want %d", label, len(got), len(want))
	}
	for i := range want {
		gb := math.Float32bits(got[i])
		wb := math.Float32bits(want[i])
		if gb != wb {
			t.Fatalf("%s[%d]: got %#08x (%v), want %#08x (%v)", label, i, gb, got[i], wb, want[i])
		}
	}
}

func assertHostTensorBitsEqual(t *testing.T, label string, got, want Tensor) {
	t.Helper()
	if got.Dtype != want.Dtype || got.Layout != want.Layout || !sameShape(got.Shape, want.Shape) {
		t.Fatalf("%s: metadata mismatch got=(%s,%d,%v) want=(%s,%d,%v)",
			label, got.Dtype, got.Layout, got.Shape, want.Dtype, want.Layout, want.Shape)
	}
	gh, gok := got.Buf().(*hostBuf)
	wh, wok := want.Buf().(*hostBuf)
	if !gok || !wok || gh == nil || wh == nil {
		t.Fatalf("%s: expected hostBuf tensors", label)
	}
	assertFloat32BitsEqual(t, label+".f32", gh.f32, wh.f32)
	if !bytes.Equal(i8View(gh.i8), i8View(wh.i8)) {
		t.Fatalf("%s: packed i8 payload differs (len got=%d want=%d)", label, len(gh.i8), len(wh.i8))
	}
	if (got.Quant == nil) != (want.Quant == nil) {
		t.Fatalf("%s: Quant nil mismatch got=%v want=%v", label, got.Quant == nil, want.Quant == nil)
	}
	if got.Quant != nil {
		if got.Quant.Block != want.Quant.Block || got.Quant.Axis != want.Quant.Axis ||
			got.Quant.Bits != want.Quant.Bits || got.Quant.Symmetric != want.Quant.Symmetric {
			t.Fatalf("%s: QuantSpec header mismatch got=%+v want=%+v", label, got.Quant, want.Quant)
		}
		assertFloat32BitsEqual(t, label+".scale", got.Quant.Scale, want.Quant.Scale)
	}
}

func cosineSimF32(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		fa, fb := float64(a[i]), float64(b[i])
		dot += fa * fb
		na += fa * fa
		nb += fb * fb
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

// buildFiniteRawBlocks constructs deterministic raw super-block bytes with small finite
// f16 scale headers so every K-quant and i-quant block decodes to finite values.
func buildFiniteRawBlocks(seed int64, blocks, blockBytes int, f16ScaleOffsets ...int) []byte {
	raw := make([]byte, blocks*blockBytes)
	r := rand.New(rand.NewSource(seed))
	_, _ = r.Read(raw)
	for b := 0; b < blocks; b++ {
		base := b * blockBytes
		for _, off := range f16ScaleOffsets {
			binary.LittleEndian.PutUint16(raw[base+off:], 0x2400) // 0.015625 in IEEE binary16
		}
	}
	return raw
}

func buildFiniteIQ4NLBlocks(seed int64, superBlocks int) []byte {
	// IQ4_NL carries 8 x 18-byte sub-blocks per 144-byte super-block; each 18-byte sub-block starts with f16 d.
	raw := make([]byte, superBlocks*iq4nlSuperBlock)
	r := rand.New(rand.NewSource(seed))
	_, _ = r.Read(raw)
	for sb := 0; sb < superBlocks; sb++ {
		for sub := 0; sub < 8; sub++ {
			off := sb*iq4nlSuperBlock + sub*18
			binary.LittleEndian.PutUint16(raw[off:], 0x2400)
		}
	}
	return raw
}

func buildFiniteIQ1MBlocks(seed int64, superBlocks int) []byte {
	// IQ1_M stores its super-block f16 scale fragmented across scales[0..3] high bits;
	// zeroing those scale words yields d=0 (finite zeros) or setting small positive exponent bits yields finite values.
	raw := make([]byte, superBlocks*iq1mSuperBlock)
	r := rand.New(rand.NewSource(seed))
	_, _ = r.Read(raw)
	for sb := 0; sb < superBlocks; sb++ {
		sc := raw[sb*iq1mSuperBlock+iq1mSuperBlock-8 : (sb+1)*iq1mSuperBlock]
		// Clear top bits that assemble the f16 exponent/sign, then set a small normal f16 scale (0x2400 -> hi nibble 0x2 in word 1).
		for i := 0; i < 4; i++ {
			w := binary.LittleEndian.Uint16(sc[2*i:]) & 0x0fff
			if i == 1 {
				w |= 0x2000
			}
			binary.LittleEndian.PutUint16(sc[2*i:], w)
		}
	}
	return raw
}

// fak-test:justify why=contract when=changed:internal/compute/converter.go
// fak-test:runtime fast est=50ms lane=default
func TestConvertTensorIdentityPassThrough(t *testing.T) {
	be := Default()
	f32Src := NewF32(be, []int{2, 32}, make([]float32, 64))
	q8Src := QuantizeQ8(be, []int{2, 32}, make([]float32, 64), 32)
	devSrc := makeTensor(fakeDevice{}, Q4_K, ColMajor, []int{2, 256}, &QuantSpec{Block: 256, Bits: 4}, devBuf{ready: true})

	for _, tc := range []struct {
		name string
		in   Tensor
	}{
		{"host_f32", f32Src},
		{"host_q8_0", q8Src},
		{"device_q4_k_colmajor", devSrc},
	} {
		got1, err := ConvertTensor(be, tc.in, tc.in.Dtype)
		if err != nil {
			t.Fatalf("%s ConvertTensor identity erred: %v", tc.name, err)
		}
		got2, err := tc.in.Convert(nil, tc.in.Dtype)
		if err != nil {
			t.Fatalf("%s Tensor.Convert identity erred: %v", tc.name, err)
		}
		for _, got := range []Tensor{got1, got2} {
			if got.Dtype != tc.in.Dtype || got.Layout != tc.in.Layout || got.Buf() != tc.in.Buf() || got.Backend() != tc.in.Backend() || got.Quant != tc.in.Quant {
				t.Fatalf("%s identity modified tensor header: got=%+v want=%+v", tc.name, got, tc.in)
			}
		}
	}
}

// fak-test:justify why=contract when=changed:internal/compute/converter.go
// fak-test:runtime fast est=200ms lane=default
func TestConvertersBitIdenticalToConcreteFunctions(t *testing.T) {
	be := Default()
	shape := []int{2, 256}
	numel := shape[0] * shape[1]
	r := rand.New(rand.NewSource(42))
	srcF32 := make([]float32, numel)
	for i := range srcF32 {
		srcF32[i] = float32(r.NormFloat64()) * 1.75
	}
	f32Tensor := NewF32(be, shape, append([]float32(nil), srcF32...))

	covered := map[ConverterPair]bool{}
	mark := func(from, to Dtype) {
		covered[ConverterPair{From: from, To: to}] = true
	}

	// 1. Float family (including signed zeros, subnormals, infinities, NaN).
	specialF32 := []float32{
		0, float32(math.Copysign(0, -1)), 1.0, -2.5, 1e-6, -65504,
		float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN()), 3.1415927,
	}
	specialTensor := NewF32(be, []int{2, 5}, append([]float32(nil), specialF32...))

	f16Conv, err := specialTensor.Convert(be, F16)
	if err != nil {
		t.Fatalf("F32->F16 erred: %v", err)
	}
	wantF16Bits := make([]uint16, len(specialF32))
	for i, v := range specialF32 {
		wantF16Bits[i] = Float32ToFloat16Bits(v)
	}
	wantF16, err := NewF16(be, []int{2, 5}, wantF16Bits)
	if err != nil {
		t.Fatal(err)
	}
	assertHostTensorBitsEqual(t, "F32->F16", f16Conv, wantF16)
	mark(F32, F16)

	f16Back, err := f16Conv.Convert(be, F32)
	if err != nil {
		t.Fatalf("F16->F32 erred: %v", err)
	}
	wantFromF16 := make([]float32, len(wantF16Bits))
	for i, h := range wantF16Bits {
		wantFromF16[i] = math.Float32frombits(kquantbits.F16BitsToF32Bits(h))
	}
	assertFloat32BitsEqual(t, "F16->F32", be.Read(f16Back), wantFromF16)
	mark(F16, F32)

	bf16Conv, err := specialTensor.Convert(be, BF16)
	if err != nil {
		t.Fatalf("F32->BF16 erred: %v", err)
	}
	wantBF16Bits := make([]uint16, len(specialF32))
	for i, v := range specialF32 {
		wantBF16Bits[i] = float32ToBF16(v)
	}
	wantBF16, err := NewBF16(be, []int{2, 5}, wantBF16Bits)
	if err != nil {
		t.Fatal(err)
	}
	assertHostTensorBitsEqual(t, "F32->BF16", bf16Conv, wantBF16)
	mark(F32, BF16)

	bf16Back, err := bf16Conv.Convert(be, F32)
	if err != nil {
		t.Fatalf("BF16->F32 erred: %v", err)
	}
	wantFromBF16 := make([]float32, len(wantBF16Bits))
	for i, b := range wantBF16Bits {
		wantFromBF16[i] = bf16ToFloat32(b)
	}
	assertFloat32BitsEqual(t, "BF16->F32", be.Read(bf16Back), wantFromBF16)
	mark(BF16, F32)

	f16ToBF16, err := f16Conv.Convert(be, BF16)
	if err != nil {
		t.Fatalf("F16->BF16 erred: %v", err)
	}
	wantF16ToBF16Bits := make([]uint16, len(wantF16Bits))
	for i, h := range wantF16Bits {
		wantF16ToBF16Bits[i] = float32ToBF16(math.Float32frombits(f16bitsToF32(h)))
	}
	wantF16ToBF16, _ := NewBF16(be, []int{2, 5}, wantF16ToBF16Bits)
	assertHostTensorBitsEqual(t, "F16->BF16", f16ToBF16, wantF16ToBF16)
	mark(F16, BF16)

	bf16ToF16, err := bf16Conv.Convert(be, F16)
	if err != nil {
		t.Fatalf("BF16->F16 erred: %v", err)
	}
	wantBF16ToF16Bits := make([]uint16, len(wantBF16Bits))
	for i, b := range wantBF16Bits {
		wantBF16ToF16Bits[i] = Float32ToFloat16Bits(bf16ToFloat32(b))
	}
	wantBF16ToF16, _ := NewF16(be, []int{2, 5}, wantBF16ToF16Bits)
	assertHostTensorBitsEqual(t, "BF16->F16", bf16ToF16, wantBF16ToF16)
	mark(BF16, F16)

	// 2. Q8_0 <-> F32.
	q8Conv, err := f32Tensor.Convert(be, Q8_0)
	if err != nil {
		t.Fatalf("F32->Q8_0 erred: %v", err)
	}
	wantQ8 := QuantizeQ8(be, shape, srcF32, 32)
	assertHostTensorBitsEqual(t, "F32->Q8_0", q8Conv, wantQ8)
	mark(F32, Q8_0)

	q8Dequant, err := q8Conv.Convert(be, F32)
	if err != nil {
		t.Fatalf("Q8_0->F32 erred: %v", err)
	}
	wantQ8F32 := make([]float32, numel)
	q8Codes := wantQ8.Buf().(HostBuffer).I8()
	for o := 0; o < shape[0]; o++ {
		for b := 0; b < shape[1]/32; b++ {
			sc := wantQ8.Quant.Scale[o*(shape[1]/32)+b]
			for i := 0; i < 32; i++ {
				idx := o*shape[1] + b*32 + i
				wantQ8F32[idx] = float32(q8Codes[idx]) * sc
			}
		}
	}
	assertFloat32BitsEqual(t, "Q8_0->F32", be.Read(q8Dequant), wantQ8F32)
	mark(Q8_0, F32)

	// 3. FP8 <-> F32.
	fp8Conv, err := f32Tensor.Convert(be, FP8)
	if err != nil {
		t.Fatalf("F32->FP8 erred: %v", err)
	}
	wantPlane, err := QuantizeKVFP8Plane(srcF32, shape[0], 1, shape[1])
	if err != nil {
		t.Fatal(err)
	}
	wantFP8, err := NewFP8(be, shape, wantPlane.Codes, wantPlane.Scales, shape[1])
	if err != nil {
		t.Fatal(err)
	}
	assertHostTensorBitsEqual(t, "F32->FP8", fp8Conv, wantFP8)
	mark(F32, FP8)

	fp8Dequant, err := fp8Conv.Convert(be, F32)
	if err != nil {
		t.Fatalf("FP8->F32 erred: %v", err)
	}
	wantFP8F32, err := DequantizeKVFP8Plane(wantPlane)
	if err != nil {
		t.Fatal(err)
	}
	assertFloat32BitsEqual(t, "FP8->F32", be.Read(fp8Dequant), wantFP8F32)
	mark(FP8, F32)

	// 4. I4 <-> F32 and Q8_0 <-> I4.
	i4Conv, err := f32Tensor.Convert(be, I4)
	if err != nil {
		t.Fatalf("F32->I4 erred: %v", err)
	}
	wantGS4, err := QuantizeGroupedSym4(srcF32, shape[0], shape[1], GroupedSym4CodecConfig{GroupSize: 32})
	if err != nil {
		t.Fatal(err)
	}
	wantI4, err := NewI4(be, shape, wantGS4.Data, 32)
	if err != nil {
		t.Fatal(err)
	}
	assertHostTensorBitsEqual(t, "F32->I4", i4Conv, wantI4)
	mark(F32, I4)

	i4Dequant, err := i4Conv.Convert(be, F32)
	if err != nil {
		t.Fatalf("I4->F32 erred: %v", err)
	}
	wantI4F32, err := wantGS4.Dequantize()
	if err != nil {
		t.Fatal(err)
	}
	assertFloat32BitsEqual(t, "I4->F32", be.Read(i4Dequant), wantI4F32)
	mark(I4, F32)

	q8ToI4, err := q8Conv.Convert(be, I4)
	if err != nil {
		t.Fatalf("Q8_0->I4 erred: %v", err)
	}
	wantQ8ToGS4, err := QuantizeGroupedSym4(wantQ8F32, shape[0], shape[1], GroupedSym4CodecConfig{GroupSize: 32})
	if err != nil {
		t.Fatal(err)
	}
	wantQ8ToI4, _ := NewI4(be, shape, wantQ8ToGS4.Data, 32)
	assertHostTensorBitsEqual(t, "Q8_0->I4", q8ToI4, wantQ8ToI4)
	mark(Q8_0, I4)

	i4ToQ8, err := i4Conv.Convert(be, Q8_0)
	if err != nil {
		t.Fatalf("I4->Q8_0 erred: %v", err)
	}
	wantI4ToQ8 := QuantizeQ8(be, shape, wantI4F32, 32)
	assertHostTensorBitsEqual(t, "I4->Q8_0", i4ToQ8, wantI4ToQ8)
	mark(I4, Q8_0)

	// 5. Q2_0 <-> F32.
	q2Conv, err := f32Tensor.Convert(be, Q2_0)
	if err != nil {
		t.Fatalf("F32->Q2_0 erred: %v", err)
	}
	wantQ2 := QuantizeQ2(be, shape, srcF32, q2Block)
	assertHostTensorBitsEqual(t, "F32->Q2_0", q2Conv, wantQ2)
	mark(F32, Q2_0)

	q2Dequant, err := q2Conv.Convert(be, F32)
	if err != nil {
		t.Fatalf("Q2_0->F32 erred: %v", err)
	}
	wantQ2F32 := make([]float32, numel)
	q2Raw := i8View(wantQ2.Buf().(HostBuffer).I8())
	rowBytes := shape[1] / 4
	for o := 0; o < shape[0]; o++ {
		for b := 0; b < shape[1]/q2Block; b++ {
			sc := wantQ2.Quant.Scale[o*(shape[1]/q2Block)+b]
			for i := 0; i < q2Block; i++ {
				wantQ2F32[o*shape[1]+b*q2Block+i] = float32(q2Code(q2Raw[o*rowBytes:(o+1)*rowBytes], b*q2Block+i)) * sc
			}
		}
	}
	assertFloat32BitsEqual(t, "Q2_0->F32", be.Read(q2Dequant), wantQ2F32)
	mark(Q2_0, F32)

	// 6. I3_GS <-> F32.
	i3Conv, err := f32Tensor.Convert(be, I3_GS)
	if err != nil {
		t.Fatalf("F32->I3_GS erred: %v", err)
	}
	i3Raw, i3Scale, err := QuantizeRowsI3GS(srcF32, shape[0], shape[1])
	if err != nil {
		t.Fatal(err)
	}
	wantI3 := NewI3GS(be, shape, i3Raw, i3Scale)
	assertHostTensorBitsEqual(t, "F32->I3_GS", i3Conv, wantI3)
	mark(F32, I3_GS)

	i3Dequant, err := i3Conv.Convert(be, F32)
	if err != nil {
		t.Fatalf("I3_GS->F32 erred: %v", err)
	}
	wantI3F32 := make([]float32, numel)
	nGroups := shape[1] / i3gsGroup
	for o := 0; o < shape[0]; o++ {
		for g := 0; g < nGroups; g++ {
			idx := o*nGroups + g
			grp := i3Raw[idx*i3gsGroupBytes : (idx+1)*i3gsGroupBytes]
			i3gsDequantGroup(wantI3F32[o*shape[1]+g*i3gsGroup:o*shape[1]+(g+1)*i3gsGroup], grp[:i3gsLowBytes], grp[i3gsLowBytes:], i3Scale[idx], i3gsGroup)
		}
	}
	assertFloat32BitsEqual(t, "I3_GS->F32", be.Read(i3Dequant), wantI3F32)
	mark(I3_GS, F32)

	// 7. NVFP4 <-> F32.
	nvConv, err := f32Tensor.Convert(be, NVFP4)
	if err != nil {
		t.Fatalf("F32->NVFP4 erred: %v", err)
	}
	wantNV, err := QuantizeNVFP4(be, shape, srcF32)
	if err != nil {
		t.Fatal(err)
	}
	assertHostTensorBitsEqual(t, "F32->NVFP4", nvConv, wantNV)
	mark(F32, NVFP4)

	nvDequant, err := nvConv.Convert(be, F32)
	if err != nil {
		t.Fatalf("NVFP4->F32 erred: %v", err)
	}
	nvPacked, nvScales, nvGlobal := nvfp4WeightPayload(wantNV)
	wantNVF32, err := DecodeNVFP4Reference(shape[0], shape[1], nvPacked, nvScales, nvGlobal)
	if err != nil {
		t.Fatal(err)
	}
	assertFloat32BitsEqual(t, "NVFP4->F32", be.Read(nvDequant), wantNVF32)
	mark(NVFP4, F32)

	// 8. K-quants -> F32 and -> Q8_0.
	blocks := numel / q4kSuper
	kCases := []struct {
		dt    Dtype
		build func() (Tensor, []float32)
	}{
		{
			dt: Q2_K,
			build: func() (Tensor, []float32) {
				raw := buildFiniteRawBlocks(101, blocks, q2kSuperBlock, 80, 82)
				want := make([]float32, numel)
				for b := 0; b < blocks; b++ {
					q2kDequantSuperBlock(want[b*256:(b+1)*256], raw[b*q2kSuperBlock:(b+1)*q2kSuperBlock])
				}
				return NewQ2K(be, shape, raw), want
			},
		},
		{
			dt: Q3_K,
			build: func() (Tensor, []float32) {
				raw := buildFiniteRawBlocks(102, blocks, q3kSuperBlock, 108)
				want := make([]float32, numel)
				DequantQ3K(want, raw)
				return NewQ3K(be, shape, raw), want
			},
		},
		{
			dt: Q4_K,
			build: func() (Tensor, []float32) {
				raw := buildFiniteRawBlocks(103, blocks, q4kSuperBlock, 0, 2)
				want := make([]float32, numel)
				if err := DequantizeQ4_K(want, raw, numel); err != nil {
					t.Fatal(err)
				}
				return NewQ4K(be, shape, raw), want
			},
		},
		{
			dt: Q5_K,
			build: func() (Tensor, []float32) {
				raw := buildFiniteRawBlocks(104, blocks, 176, 0, 2)
				want := make([]float32, numel)
				for b := 0; b < blocks; b++ {
					dequantQ5K(want[b*256:(b+1)*256], raw[b*176:(b+1)*176])
				}
				return NewQ5K(be, shape, raw), want
			},
		},
		{
			dt: Q6_K,
			build: func() (Tensor, []float32) {
				raw := buildFiniteRawBlocks(105, blocks, 210, 208)
				want := make([]float32, numel)
				for b := 0; b < blocks; b++ {
					dequantQ6K(want[b*256:(b+1)*256], raw[b*210:(b+1)*210])
				}
				return NewQ6K(be, shape, raw), want
			},
		},
	}
	for _, kc := range kCases {
		kt, wantF32 := kc.build()
		gotF32, err := kt.Convert(be, F32)
		if err != nil {
			t.Fatalf("%s->F32 erred: %v", kc.dt, err)
		}
		assertFloat32BitsEqual(t, kc.dt.String()+"->F32", be.Read(gotF32), wantF32)
		mark(kc.dt, F32)

		gotQ8, err := kt.Convert(be, Q8_0)
		if err != nil {
			t.Fatalf("%s->Q8_0 erred: %v", kc.dt, err)
		}
		assertHostTensorBitsEqual(t, kc.dt.String()+"->Q8_0", gotQ8, QuantizeQ8(be, shape, wantF32, 32))
		mark(kc.dt, Q8_0)
	}

	// 9. Native i-quants -> F32 and -> Q8_0.
	for dt, rf := range rawIQFormats {
		var raw []byte
		switch dt {
		case IQ4_NL:
			raw = buildFiniteIQ4NLBlocks(200+int64(dt), blocks)
		case IQ1_M:
			raw = buildFiniteIQ1MBlocks(200+int64(dt), blocks)
		default:
			raw = buildFiniteRawBlocks(200+int64(dt), blocks, rf.blockBytes, 0)
		}
		iqTensor := NewRawIQ(be, dt, shape, raw)
		wantIQF32 := DequantRawIQ(dt, shape[0], shape[1], raw)

		gotF32, err := iqTensor.Convert(be, F32)
		if err != nil {
			t.Fatalf("%s->F32 erred: %v", dt, err)
		}
		assertFloat32BitsEqual(t, dt.String()+"->F32", be.Read(gotF32), wantIQF32)
		mark(dt, F32)

		gotQ8, err := iqTensor.Convert(be, Q8_0)
		if err != nil {
			t.Fatalf("%s->Q8_0 erred: %v", dt, err)
		}
		assertHostTensorBitsEqual(t, dt.String()+"->Q8_0", gotQ8, QuantizeQ8(be, shape, wantIQF32, 32))
		mark(dt, Q8_0)
	}

	// Completeness guard: every registered converter pair must have been bit-identity verified above.
	for _, pair := range RegisteredConverters() {
		if !covered[pair] {
			t.Errorf("registered converter %s lacks a bit-identity oracle assertion", pair)
		}
	}
}

// fak-test:justify why=contract when=changed:internal/compute/converter.go
// fak-test:runtime fast est=100ms lane=default
func TestConverterRoundTrips(t *testing.T) {
	be := Default()
	shape := []int{4, 256}
	r := rand.New(rand.NewSource(99))
	src := make([]float32, shape[0]*shape[1])
	for i := range src {
		src[i] = float32(math.Sin(float64(i)*0.13))*2.5 + float32(r.NormFloat64())*0.4
	}
	f32T := NewF32(be, shape, append([]float32(nil), src...))

	// Exact round-trips from 16-bit floats through F32 and back.
	f16T, err := f32T.Convert(be, F16)
	if err != nil {
		t.Fatal(err)
	}
	f16ViaF32, err := f16T.Convert(be, F32)
	if err != nil {
		t.Fatal(err)
	}
	f16RT, err := f16ViaF32.Convert(be, F16)
	if err != nil {
		t.Fatal(err)
	}
	assertHostTensorBitsEqual(t, "F16->F32->F16", f16RT, f16T)

	bf16T, err := f32T.Convert(be, BF16)
	if err != nil {
		t.Fatal(err)
	}
	bf16ViaF32, err := bf16T.Convert(be, F32)
	if err != nil {
		t.Fatal(err)
	}
	bf16RT, err := bf16ViaF32.Convert(be, BF16)
	if err != nil {
		t.Fatal(err)
	}
	assertHostTensorBitsEqual(t, "BF16->F32->BF16", bf16RT, bf16T)

	// Lossy round-trips within documented fidelity bounds.
	for _, tc := range []struct {
		dt        Dtype
		minCosine float64
	}{
		{F16, 0.999999},
		{BF16, 0.99999},
		{Q8_0, 0.9999},
		{FP8, 0.999},
		{I4, 0.99},
		{I3_GS, 0.97},
		{NVFP4, 0.98},
		{Q2_0, 0.85},
	} {
		narrow, err := ConvertTensor(be, f32T, tc.dt)
		if err != nil {
			t.Fatalf("F32->%s erred: %v", tc.dt, err)
		}
		back, err := ConvertTensor(be, narrow, F32)
		if err != nil {
			t.Fatalf("%s->F32 erred: %v", tc.dt, err)
		}
		cos := cosineSimF32(src, be.Read(back))
		if cos < tc.minCosine {
			t.Errorf("F32->%s->F32 cosine = %.6f, want >= %.6f", tc.dt, cos, tc.minCosine)
		}
	}

	// FP8 -> F32 -> FP8 round-trip stability.
	fp8Once, err := f32T.Convert(be, FP8)
	if err != nil {
		t.Fatal(err)
	}
	fp8Wide, err := fp8Once.Convert(be, F32)
	if err != nil {
		t.Fatal(err)
	}
	fp8Twice, err := fp8Wide.Convert(be, FP8)
	if err != nil {
		t.Fatal(err)
	}
	fp8TwiceWide, err := fp8Twice.Convert(be, F32)
	if err != nil {
		t.Fatal(err)
	}
	if cos := cosineSimF32(be.Read(fp8Wide), be.Read(fp8TwiceWide)); cos < 0.99999 {
		t.Fatalf("FP8->F32->FP8 cosine = %.6f, want >= 0.99999", cos)
	}

	// Q8_0 -> I4 -> Q8_0 round-trip.
	q8Once, _ := f32T.Convert(be, Q8_0)
	i4Mid, err := q8Once.Convert(be, I4)
	if err != nil {
		t.Fatal(err)
	}
	q8Back, err := i4Mid.Convert(be, Q8_0)
	if err != nil {
		t.Fatal(err)
	}
	q8OnceF32, _ := q8Once.Convert(be, F32)
	q8BackF32, _ := q8Back.Convert(be, F32)
	if cos := cosineSimF32(be.Read(q8OnceF32), be.Read(q8BackF32)); cos < 0.99 {
		t.Fatalf("Q8_0->I4->Q8_0 cosine = %.6f, want >= 0.99", cos)
	}

	// Composable Q4_K -> Q8_0 -> F32 chain vs direct Q4_K -> F32.
	q4kRaw := buildFiniteRawBlocks(777, (shape[0]*shape[1])/q4kSuper, q4kSuperBlock, 0, 2)
	q4kT := NewQ4K(be, shape, q4kRaw)
	q4kDirectF32, err := q4kT.Convert(be, F32)
	if err != nil {
		t.Fatal(err)
	}
	q4kToQ8, err := q4kT.Convert(be, Q8_0)
	if err != nil {
		t.Fatal(err)
	}
	q4kViaQ8F32, err := q4kToQ8.Convert(be, F32)
	if err != nil {
		t.Fatal(err)
	}
	if cos := cosineSimF32(be.Read(q4kDirectF32), be.Read(q4kViaQ8F32)); cos < 0.9999 {
		t.Fatalf("Q4_K->Q8_0->F32 vs Q4_K->F32 cosine = %.6f, want >= 0.9999", cos)
	}
}

// fak-test:justify why=contract when=changed:internal/compute/converter.go
// fak-test:runtime fast est=20ms lane=default
func TestConvertTensorRefusesUnregisteredPairs(t *testing.T) {
	be := Default()
	shape := []int{2, 256}
	cases := []struct {
		name string
		src  Tensor
		to   Dtype
	}{
		{"f32_to_q4_k", NewF32(be, shape, make([]float32, 512)), Q4_K},
		{"f32_to_q5_k", NewF32(be, shape, make([]float32, 512)), Q5_K},
		{"f32_to_iq2_xxs", NewF32(be, shape, make([]float32, 512)), IQ2_XXS},
		{"f32_to_fp4", NewF32(be, shape, make([]float32, 512)), FP4},
		{"f32_to_i8", NewF32(be, shape, make([]float32, 512)), I8},
		{"fp4_to_f32", makeTensor(be, FP4, RowMajor, shape, &QuantSpec{Block: 32, Bits: 4}, &hostBuf{i8: make([]int8, 256)}), F32},
		{"i8_to_f32", makeTensor(be, I8, RowMajor, shape, &QuantSpec{Block: 32, Bits: 8}, &hostBuf{i8: make([]int8, 512)}), F32},
		{"q4_k_to_nvfp4", NewQ4K(be, shape, make([]byte, 2*q4kSuperBlock)), NVFP4},
		{"q2_0_to_i3_gs", QuantizeQ2(be, shape, make([]float32, 512), q2Block), I3_GS},
		{"f32_to_unknown_dtype", NewF32(be, shape, make([]float32, 512)), Dtype(250)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, ok := LookupConverter(tc.src.Dtype, tc.to); ok {
				t.Fatalf("pair %s->%s unexpectedly registered", tc.src.Dtype, tc.to)
			}
			_, err := ConvertTensor(be, tc.src, tc.to)
			if err == nil {
				t.Fatalf("ConvertTensor(%s -> %s) succeeded; want typed refusal", tc.src.Dtype, tc.to)
			}
			if !errors.Is(err, ErrConverterNotFound) {
				t.Fatalf("errors.Is(%v, ErrConverterNotFound) = false", err)
			}
			var uce *UnsupportedConversionError
			if !errors.As(err, &uce) {
				t.Fatalf("errors.As(%v, *UnsupportedConversionError) = false", err)
			}
			if uce.From != tc.src.Dtype || uce.To != tc.to {
				t.Fatalf("UnsupportedConversionError = (%s->%s), want (%s->%s)", uce.From, uce.To, tc.src.Dtype, tc.to)
			}
			wantPair := tc.src.Dtype.String() + "->" + tc.to.String()
			if !strings.Contains(err.Error(), wantPair) {
				t.Fatalf("error %q does not name pair %q", err.Error(), wantPair)
			}
		})
	}
}

// fak-test:justify why=contract when=changed:internal/compute/converter.go
// fak-test:runtime fast est=20ms lane=default
func TestConvertTensorMalformedInputsFailClosed(t *testing.T) {
	be := Default()
	cases := []struct {
		name string
		src  Tensor
		to   Dtype
	}{
		{"colmajor_f32", makeTensor(be, F32, ColMajor, []int{2, 32}, nil, &hostBuf{f32: make([]float32, 64)}), Q8_0},
		{"device_buf_without_hook", makeTensor(fakeDevice{}, F32, RowMajor, []int{2, 32}, nil, devBuf{ready: true}), Q8_0},
		{"unaligned_q8_width", NewF32(be, []int{2, 30}, make([]float32, 60)), Q8_0},
		{"rank1_to_q8", NewF32(be, []int{64}, make([]float32, 64)), Q8_0},
		{"truncated_f16_payload", makeTensor(be, F16, RowMajor, []int{2, 4}, nil, &hostBuf{i8: make([]int8, 7)}), F32},
		{"q8_missing_quantspec", makeTensor(be, Q8_0, RowMajor, []int{2, 32}, nil, &hostBuf{i8: make([]int8, 64)}), F32},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := tc.src.Convert(be, tc.to)
			if !errors.Is(err, ErrInvalidConversionInput) {
				t.Fatalf("Convert(%s) err = %v, want ErrInvalidConversionInput", tc.name, err)
			}
		})
	}
}

type hookConvertBackend struct {
	Backend
	called  int
	handled bool
	failErr error
}

func (b *hookConvertBackend) Name() string { return "hook-convert-be" }

func (b *hookConvertBackend) ConvertTensor(t Tensor, as Dtype) (Tensor, bool, error) {
	b.called++
	if !b.handled {
		return Tensor{}, false, nil
	}
	if b.failErr != nil {
		return Tensor{}, true, b.failErr
	}
	return NewF32(b, append([]int(nil), t.Shape...), []float32{42, 43, 44, 45}), true, nil
}

// fak-test:justify why=contract when=changed:internal/compute/converter.go
// fak-test:runtime fast est=30ms lane=default
func TestConverterRegistryOverrideBackendHookAndProvenance(t *testing.T) {
	be := Default()

	// 1. BackendConverter fast-path, decline-to-registry, and fail-closed error propagation.
	src := makeTensor(&hookConvertBackend{Backend: be}, FP4, RowMajor, []int{1, 4}, &QuantSpec{Block: 4, Bits: 4}, devBuf{ready: true})
	hb := &hookConvertBackend{Backend: be, handled: true}
	out, err := ConvertTensor(hb, src, F32)
	if err != nil || hb.called != 1 {
		t.Fatalf("BackendConverter handled path failed: err=%v called=%d", err, hb.called)
	}
	assertFloat32BitsEqual(t, "BackendConverter output", be.Read(out), []float32{42, 43, 44, 45})

	sentinel := errors.New("device fused dequant fault")
	hbFail := &hookConvertBackend{Backend: be, handled: true, failErr: sentinel}
	if _, err := ConvertTensor(hbFail, src, F32); !errors.Is(err, sentinel) {
		t.Fatalf("BackendConverter error was not propagated fail-closed: %v", err)
	}

	hbDecline := &hookConvertBackend{Backend: be, handled: false}
	f32In := NewF32(be, []int{1, 4}, []float32{1, -2, 3, -4})
	f16Out, err := ConvertTensor(hbDecline, f32In, F16)
	if err != nil || hbDecline.called != 1 || f16Out.Dtype != F16 {
		t.Fatalf("BackendConverter decline did not fall through to registry: err=%v called=%d dtype=%s", err, hbDecline.called, f16Out.Dtype)
	}

	// 2. RegisterConverter replacement in-place on a synthetic dtype pair.
	const synthFrom, synthTo = Dtype(240), Dtype(241)
	defer func() {
		converterMu.Lock()
		delete(converterRegistry, ConverterPair{From: synthFrom, To: synthTo})
		converterMu.Unlock()
	}()
	RegisterConverter(converterFunc{from: synthFrom, to: synthTo, fn: func(be Backend, t Tensor) (Tensor, error) {
		return makeTensor(be, synthTo, RowMajor, []int{1}, nil, &hostBuf{f32: []float32{1}}), nil
	}})
	RegisterConverter(converterFunc{from: synthFrom, to: synthTo, fn: func(be Backend, t Tensor) (Tensor, error) {
		return makeTensor(be, synthTo, RowMajor, []int{1}, nil, &hostBuf{f32: []float32{2}}), nil
	}})
	synthIn := makeTensor(be, synthFrom, RowMajor, []int{1}, nil, &hostBuf{f32: []float32{0}})
	synthOut, err := ConvertTensor(be, synthIn, synthTo)
	if err != nil || be.Read(synthOut)[0] != 2 {
		t.Fatalf("RegisterConverter replacement failed: err=%v val=%v", err, be.Read(synthOut))
	}

	// 3. Provenance digest emitted to computetrace when tracing is active.
	var observed []computetrace.Event
	computetrace.SetObserver(func(ev computetrace.Event) {
		if ev.Operation == "convert" {
			observed = append(observed, ev)
		}
	})
	defer computetrace.SetObserver(nil)

	if _, err := f32In.Convert(be, BF16); err != nil {
		t.Fatalf("traced Convert failed: %v", err)
	}
	if len(observed) != 1 {
		t.Fatalf("expected 1 convert trace event, got %d", len(observed))
	}
	wantDigest := ConverterProvenanceDigest(be, F32, BF16)
	if observed[0].ProvenanceDigest != wantDigest || observed[0].InputDType != "f32" || observed[0].OutputDType != "bf16" {
		t.Fatalf("unexpected convert trace event: %+v (want digest %q)", observed[0], wantDigest)
	}
}
