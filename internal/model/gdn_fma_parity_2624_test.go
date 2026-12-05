//go:build amd64

package model

// fak-private#2624 — cross-package and prefill-vs-decode witnesses for the GDN FMA-parity

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

const gdnDim2624 = 128

var gdnModelGates2624 = []struct {
	beta, decay float32
}{
	{0, float32(math.Exp(-1e-6))},
	{0, 0},
	{1e-8, 0.25},
	{0.001, float32(math.Exp(-1e-4))},
	{0.001, 0.01},
	{0.25, float32(math.Exp(-0.05))},
	{0.25, 0.125},
	{0.5, float32(math.Exp(-1e-6))},
	{0.5, 0.5},
	{0.6, 0.25},
	{0.75, 0.125},
	{0.9, 0.5},
	{0.999, 0.01},
	{1, 1},
	{1, 0},
}

type gdnOps2624 struct {
	st, qn, kn, vh, od, kvmem, delta []float32
}

func gdnNewOps2624() *gdnOps2624 {
	d := gdnDim2624
	return &gdnOps2624{
		st: make([]float32, d*d), qn: make([]float32, d), kn: make([]float32, d),
		vh: make([]float32, d), od: make([]float32, d), kvmem: make([]float32, d), delta: make([]float32, d),
	}
}

func (o *gdnOps2624) clone() *gdnOps2624 {
	c := gdnNewOps2624()
	copy(c.st, o.st)
	copy(c.qn, o.qn)
	copy(c.kn, o.kn)
	copy(c.vh, o.vh)
	copy(c.od, o.od)
	copy(c.kvmem, o.kvmem)
	copy(c.delta, o.delta)
	return c
}

var gdnBufNames2624 = []string{"st", "od", "kvmem", "delta"}

func (o *gdnOps2624) buf(n string) []float32 {
	switch n {
	case "st":
		return o.st
	case "od":
		return o.od
	case "kvmem":
		return o.kvmem
	case "delta":
		return o.delta
	}
	panic("unknown buffer " + n)
}

func assertGDNBits2624(tb testing.TB, ctx string, want, got []float32) {
	tb.Helper()
	if len(want) != len(got) {
		tb.Fatalf("%s: length mismatch got=%d want=%d", ctx, len(got), len(want))
	}
	reported := 0
	for i := range want {
		wb, gb := math.Float32bits(want[i]), math.Float32bits(got[i])
		if wb == gb {
			continue
		}
		if reported == 0 {
			tb.Errorf("%s: NOT bit-identical", ctx)
		}
		if reported < 8 {
			tb.Errorf("%s: [%d] want bits=0x%08x (%g) got bits=0x%08x (%g) ulpDelta=%d",
				ctx, i, wb, want[i], gb, got[i], int32(gb)-int32(wb))
		}
		reported++
	}
	if reported > 8 {
		tb.Errorf("%s: ... %d differing elements total", ctx, reported)
	}
}

func gdnMaxMag2624(v []float32) float64 {
	var m float64
	for _, x := range v {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			continue
		}
		if a := math.Abs(float64(x)); a > m {
			m = a
		}
	}
	return m
}

func gdnNonZero2624(bufs ...[]float32) bool {
	for _, b := range bufs {
		for _, x := range b {
			if x != 0 {
				return true
			}
		}
	}
	return false
}

func gdnSeedOps2624(rng *rand.Rand, o *gdnOps2624) {
	for i := range o.st {
		o.st[i] = rng.Float32()*0.2 - 0.1
	}
	for i := 0; i < gdnDim2624; i++ {
		o.qn[i] = rng.Float32()*0.2 - 0.1
		o.kn[i] = rng.Float32()*0.2 - 0.1
		o.vh[i] = rng.Float32()*0.2 - 0.1
		o.od[i] = rng.Float32()*0.02 - 0.01
	}
}

func TestGDNFMA2624ScalarHeadStepMatchesComputeBitwise(t *testing.T) {
	t.Setenv("FAK_VECTORIZED_DELTANET", "1")

	live := 0
	for gi, gate := range gdnModelGates2624 {
		rng := rand.New(rand.NewSource(int64(2625000 + gi)))
		base := gdnNewOps2624()
		gdnSeedOps2624(rng, base)
		ctx := fmt.Sprintf("scalar-vs-compute gate[%02d] beta=%g decay=%g", gi, gate.beta, gate.decay)

		modelOps := base.clone()
		ScalarHeadStep(modelOps.st, modelOps.qn, modelOps.kn, modelOps.vh, gate.beta, gate.decay,
			modelOps.od, modelOps.kvmem, modelOps.delta)

		computeOps := base.clone()
		compute.Wave32GatedDeltaNetStep(computeOps.st, computeOps.qn, computeOps.kn, computeOps.vh,
			gate.beta, gate.decay, computeOps.od, computeOps.kvmem, computeOps.delta)

		for _, name := range gdnBufNames2624 {
			assertGDNBits2624(t, ctx+" buf="+name, modelOps.buf(name), computeOps.buf(name))
		}
		if gdnNonZero2624(modelOps.st, modelOps.od, modelOps.kvmem, modelOps.delta) {
			live++
		}
	}
	if live < 12 {
		t.Fatalf("non-vacuity too low: only %d/%d gate pairs produced a non-zero result", live, len(gdnModelGates2624))
	}
	t.Logf("ScalarHeadStep vs compute.Wave32GatedDeltaNetStep: %d gate pairs, %d non-vacuous, all four buffers bit-identical",
		len(gdnModelGates2624), live)
}

func TestGDNFMA2624ScalarHeadStepMultiStepBitwise(t *testing.T) {
	t.Setenv("FAK_VECTORIZED_DELTANET", "1")

	const steps = 64
	pairs := []struct{ beta, decay float32 }{
		{0.5, float32(math.Exp(-1e-6))},
		{0.9, 0.5},
		{0.25, 0.125},
		{1, 0.25},
		{0.001, 0.5},
	}
	for pi, p := range pairs {
		rng := rand.New(rand.NewSource(int64(2625100 + pi)))
		base := gdnNewOps2624()
		gdnSeedOps2624(rng, base)
		modelOps, computeOps := base.clone(), base.clone()

		for step := 0; step < steps; step++ {
			ScalarHeadStep(modelOps.st, modelOps.qn, modelOps.kn, modelOps.vh, p.beta, p.decay,
				modelOps.od, modelOps.kvmem, modelOps.delta)
			compute.Wave32GatedDeltaNetStep(computeOps.st, computeOps.qn, computeOps.kn, computeOps.vh,
				p.beta, p.decay, computeOps.od, computeOps.kvmem, computeOps.delta)
			ctx := fmt.Sprintf("multi-step pair[%d] beta=%g decay=%g step=%d", pi, p.beta, p.decay, step)
			for _, name := range gdnBufNames2624 {
				assertGDNBits2624(t, ctx+" buf="+name, modelOps.buf(name), computeOps.buf(name))
			}
		}
		stMag, odMag := gdnMaxMag2624(modelOps.st), gdnMaxMag2624(modelOps.od)
		if stMag == 0 || odMag == 0 {
			t.Fatalf("pair[%d] beta=%g decay=%g: %d-step recurrence collapsed to zero (max|st|=%g, max|od|=%g) — vacuous",
				pi, p.beta, p.decay, steps, stMag, odMag)
		}
		t.Logf("pair[%d] beta=%g decay=%g: %d steps bit-identical, final max|st|=%g max|od|=%g",
			pi, p.beta, p.decay, steps, stMag, odMag)
	}
}

func TestGDNFMA2624VectorizedHeadStepMatchesScalarBitwise(t *testing.T) {
	t.Setenv("FAK_VECTORIZED_DELTANET", "1")

	if !HasVectorizedDeltaNetFor(gdnDim2624, gdnDim2624) {
		t.Skip("canonical 128x128 vectorized GDN kernel unavailable on this host (AVX-512F + OS ZMM state)")
	}

	rng := rand.New(rand.NewSource(int64(2625200)))
	base := gdnNewOps2624()
	gdnSeedOps2624(rng, base)
	beta, decay := float32(0.6), float32(0.25)

	scalarOps := base.clone()
	ResetGDNStepCounters()
	ScalarHeadStep(scalarOps.st, scalarOps.qn, scalarOps.kn, scalarOps.vh, beta, decay,
		scalarOps.od, scalarOps.kvmem, scalarOps.delta)
	if n := ScalarGDNStepCalls(); n != 1 {
		t.Errorf("ScalarHeadStep called %d time(s), want 1", n)
	}

	vecOps := base.clone()
	ResetGDNStepCounters()
	VectorizedHeadStep(vecOps.st, vecOps.qn, vecOps.kn, vecOps.vh, beta, decay,
		vecOps.od, vecOps.kvmem, vecOps.delta)
	vecCalls := VectorizedGDNStepCalls()
	scalarCalls := ScalarGDNStepCalls()

	if vecCalls == 0 {
		t.Fatal("VectorizedHeadStep on the canonical geometry never invoked compute.Wave32GatedDeltaNetStep")
	}
	if scalarCalls != 0 {
		t.Errorf("VectorizedHeadStep fell through to ScalarHeadStep (%d calls) on the canonical geometry", scalarCalls)
	}
	for _, name := range gdnBufNames2624 {
		assertGDNBits2624(t, "vectorized-vs-scalar buf="+name, scalarOps.buf(name), vecOps.buf(name))
	}
	t.Logf("VectorizedHeadStep invoked the AVX-512 arm %d time(s) and is bit-identical to ScalarHeadStep", vecCalls)

	if HasVectorizedDeltaNetFor(64, 64) {
		t.Error("model advertised the AVX-512 GDN kernel for the non-canonical 64x64 geometry")
	}
	kHd, vHd := 64, 64
	small := &gdnOps2624{
		st: make([]float32, kHd*vHd), qn: make([]float32, kHd), kn: make([]float32, kHd),
		vh: make([]float32, vHd), od: make([]float32, vHd), kvmem: make([]float32, vHd), delta: make([]float32, vHd),
	}
	for i := range small.st {
		small.st[i] = rng.Float32()*0.2 - 0.1
	}
	for i := 0; i < kHd; i++ {
		small.qn[i], small.kn[i] = rng.Float32()*0.2-0.1, rng.Float32()*0.2-0.1
	}
	for i := 0; i < vHd; i++ {
		small.vh[i], small.od[i] = rng.Float32()*0.2-0.1, rng.Float32()*0.02-0.01
	}
	ref := &gdnOps2624{
		st: append([]float32(nil), small.st...), qn: append([]float32(nil), small.qn...),
		kn: append([]float32(nil), small.kn...), vh: append([]float32(nil), small.vh...),
		od: append([]float32(nil), small.od...), kvmem: make([]float32, vHd), delta: make([]float32, vHd),
	}
	ResetGDNStepCounters()
	VectorizedHeadStep(ref.st, ref.qn, ref.kn, ref.vh, 0.5, 0.5, ref.od, ref.kvmem, ref.delta)
	if got := VectorizedGDNStepCalls(); got != 0 {
		t.Errorf("non-canonical 64x64 geometry invoked the AVX-512 arm %d time(s)", got)
	}
	if got := ScalarGDNStepCalls(); got != 1 {
		t.Errorf("non-canonical 64x64 geometry: ScalarHeadStep called %d times, want 1", got)
	}
	if !gdnNonZero2624(ref.st, ref.od, ref.kvmem, ref.delta) {
		t.Error("non-canonical 64x64 routing produced an all-zero result — the routing witness is vacuous")
	}
}

func gdnCanonicalCfg2624() Config {
	cfg := qwen35HybridTestCfg()
	cfg.HiddenSize = gdnDim2624
	cfg.LinearKeyHeadDim = gdnDim2624
	cfg.LinearValueHeadDim = gdnDim2624
	return cfg
}

// fak-private#2624: a last-bit split between the prefill scan and the decode kernel makes the
func TestGDNFMA2624PrefillScanVsDecodeStepsStateBitwise(t *testing.T) {
	cfg := gdnCanonicalCfg2624()
	m := NewSynthetic(cfg)
	_, nV, kHd, vHd, _, _, _ := cfg.linearAttnDims()
	layer := 0
	for !cfg.isLinearAttnLayer(layer) {
		layer++
	}
	if kHd != gdnDim2624 || vHd != gdnDim2624 {
		t.Fatalf("test config is not the canonical geometry: kHd=%d vHd=%d", kHd, vHd)
	}
	vectorized := HasVectorizedDeltaNetFor(kHd, vHd)
	t.Logf("canonical geometry kHd=%d vHd=%d; AVX-512 decode arm reachable=%v", kHd, vHd, vectorized)

	const span = 12
	panel := make([][]float32, span)
	for r := range panel {
		panel[r] = make([]float32, cfg.HiddenSize)
		for i := range panel[r] {
			panel[r][i] = float32(math.Sin(float64((r+1)*(i+3)*2624) * 0.017))
		}
	}

	ds := m.NewSession()
	defer ds.Close()
	mat := residentKernel{m}
	if ds.Cache.linear == nil {
		ds.Cache.linear = newLinearAttnCache(cfg)
	}
	decOut := make([][]float32, span)
	for r := range panel {
		decOut[r] = ds.linearAttnStep(layer, panel[r], mat)
	}
	decState := ds.Cache.linear.layer(cfg, layer)

	preState := newLinearAttnLayerState(cfg)
	preOut, err := m.linearAttnSeqBatchedState(layer, panel, &preState)
	if err != nil {
		t.Fatalf("prefill scan refused the canonical panel: %v", err)
	}
	if len(preOut) != span {
		t.Fatalf("prefill scan returned %d rows, want %d", len(preOut), span)
	}

	if len(preState.recurrent) != nV || len(decState.recurrent) != nV {
		t.Fatalf("recurrent head count mismatch: prefill=%d decode=%d want=%d",
			len(preState.recurrent), len(decState.recurrent), nV)
	}
	for h := 0; h < nV; h++ {
		assertGDNBits2624(t, fmt.Sprintf("prefill-vs-decode recurrent head %d (span %d)", h, span),
			decState.recurrent[h], preState.recurrent[h])
	}
	if len(preState.conv) != len(decState.conv) {
		t.Fatalf("conv window length mismatch: prefill=%d decode=%d", len(preState.conv), len(decState.conv))
	}
	for i := range decState.conv {
		assertGDNBits2624(t, fmt.Sprintf("prefill-vs-decode conv row %d", i), decState.conv[i], preState.conv[i])
	}
	for r := range preOut {
		assertGDNBits2624(t, fmt.Sprintf("prefill-vs-decode out_proj row %d", r), decOut[r], preOut[r])
	}

	liveHeads := 0
	for h := 0; h < nV; h++ {
		if gdnMaxMag2624(preState.recurrent[h]) > 1e-6 {
			liveHeads++
		}
	}
	if liveHeads == 0 {
		t.Fatal("every prefill recurrent head is zero — the prefill-vs-decode comparison is vacuous")
	}
	outMag := gdnMaxMag2624(preOut[len(preOut)-1])
	if outMag == 0 {
		t.Fatal("prefill out_proj row is all zero — the prefill-vs-decode comparison is vacuous")
	}
	t.Logf("span=%d: %d/%d recurrent heads live (max|st| head0=%g), final out_proj max|x|=%g, prefill and decode agree bit-for-bit",
		span, liveHeads, nV, gdnMaxMag2624(preState.recurrent[0]), outMag)
}

func TestGDNFMA2624PrefillArmIsGoScan(t *testing.T) {
	cfg := gdnCanonicalCfg2624()
	m := NewSynthetic(cfg)
	_, _, kHd, vHd, _, _, _ := cfg.linearAttnDims()
	layer := 0
	for !cfg.isLinearAttnLayer(layer) {
		layer++
	}
	if !HasVectorizedDeltaNetFor(kHd, vHd) {
		t.Skip("canonical 128x128 vectorized GDN kernel unavailable; the arm-premise contrast is not observable")
	}
	const span = 6
	panel := make([][]float32, span)
	for r := range panel {
		panel[r] = make([]float32, cfg.HiddenSize)
		for i := range panel[r] {
			panel[r][i] = float32(math.Sin(float64((r+2)*(i+5)*2624) * 0.013))
		}
	}

	preState := newLinearAttnLayerState(cfg)
	ResetGDNStepCounters()
	if _, err := m.linearAttnSeqBatchedState(layer, panel, &preState); err != nil {
		t.Fatalf("prefill scan refused the canonical panel: %v", err)
	}
	preVec := VectorizedGDNStepCalls()
	preScalar := ScalarGDNStepCalls()
	if preVec != 0 {
		t.Errorf("the multi-token prefill scan invoked the AVX-512 arm %d time(s); it must stay the pure-Go scan "+
			"so that the clause-6 prefill-vs-decode comparison still crosses implementations", preVec)
	}
	t.Logf("arm premise: the prefill scan invoked 0 vectorized and %d scalar head step(s) — it is an "+
		"independent inline Go scan, so the clause-6 comparison genuinely crosses implementations", preScalar)

	ds := m.NewSession()
	defer ds.Close()
	if ds.Cache.linear == nil {
		ds.Cache.linear = newLinearAttnCache(cfg)
	}
	ResetGDNStepCounters()
	for r := range panel {
		ds.linearAttnStep(layer, panel[r], residentKernel{m})
	}
	decVec := VectorizedGDNStepCalls()
	if decVec == 0 {
		t.Error("the decode step never invoked the AVX-512 arm on the canonical geometry; " +
			"the clause-6 prefill-vs-decode comparison would then be Go-vs-Go and vacuous")
	}
	t.Logf("arm premise: decode used %d vectorized GDN step(s) over %d tokens on the canonical 128x128 geometry", decVec, span)
}

func TestGDNFMA2624EnvSuppressesModelDispatch(t *testing.T) {
	cfg := gdnCanonicalCfg2624()
	_, _, kHd, vHd, _, _, _ := cfg.linearAttnDims()
	rng := rand.New(rand.NewSource(int64(2625300)))
	base := gdnNewOps2624()
	gdnSeedOps2624(rng, base)
	beta, decay := float32(0.75), float32(0.125)

	ref := base.clone()
	ScalarHeadStep(ref.st, ref.qn, ref.kn, ref.vh, beta, decay, ref.od, ref.kvmem, ref.delta)

	for _, v := range []string{"0", "false", "no", "off", "OFF"} {
		t.Setenv("FAK_VECTORIZED_DELTANET", v)
		if HasVectorizedDeltaNet() {
			t.Errorf("model.HasVectorizedDeltaNet() is true under FAK_VECTORIZED_DELTANET=%q", v)
		}
		if HasVectorizedDeltaNetFor(kHd, vHd) {
			t.Errorf("model advertised the vectorized GDN arm for the canonical geometry under %q", v)
		}
		got := base.clone()
		ResetGDNStepCounters()
		VectorizedHeadStep(got.st, got.qn, got.kn, got.vh, beta, decay, got.od, got.kvmem, got.delta)
		if n := VectorizedGDNStepCalls(); n != 0 {
			t.Errorf("%q: the vectorized arm ran %d time(s) under suppression", v, n)
		}
		if n := ScalarGDNStepCalls(); n != 1 {
			t.Errorf("%q: ScalarHeadStep ran %d time(s), want 1", v, n)
		}
		for _, name := range gdnBufNames2624 {
			assertGDNBits2624(t, "env="+v+" buf="+name, ref.buf(name), got.buf(name))
		}
	}
	if !gdnNonZero2624(ref.st, ref.od, ref.kvmem, ref.delta) {
		t.Fatal("the scalar reference produced an all-zero result — the suppression identity is vacuous")
	}

	for _, v := range []string{"1", "true", "on"} {
		t.Setenv("FAK_VECTORIZED_DELTANET", v)
		if got, want := HasVectorizedDeltaNet(), compute.HasVectorizedDeltaNet(); got != want {
			t.Errorf("%q: model capability=%v compute capability=%v", v, got, want)
		}
		if got, want := HasVectorizedDeltaNetFor(kHd, vHd), compute.HasVectorizedDeltaNetFor(kHd, vHd); got != want {
			t.Errorf("%q: model geometry capability=%v compute geometry capability=%v", v, got, want)
		}
	}
}
