package model

import (
	"encoding/binary"
	"math"
	"testing"
)

func v41LatentNormOracle(qLat, qNorm, wqB, kvRaw, kvNorm []float32, qLoraRank, qHeadDim int, eps float32, cfg Config) (q, kv []float32) {
	qr := rmsnormCfg(qLat, qNorm, eps, cfg)
	q = matRows(wqB, qr, qHeadDim, qLoraRank)
	kv = rmsnormCfg(kvRaw, kvNorm, eps, cfg)
	return q, kv
}

func v41SetTensorScale(m *Model, name string, scale float32) {
	meta, ok := m.manifest[name]
	if !ok {
		panic("v41SetTensorScale: missing tensor " + name)
	}
	n := meta.Nbytes / 4
	for i := 0; i < n; i++ {
		binary.LittleEndian.PutUint32(m.raw[meta.Offset+i*4:], math.Float32bits(scale))
	}
}

// fak-test:runtime medium est=5s lane=default
func TestV41AttnLatentNormAppliedOnFullPath(t *testing.T) {
	const eps = 1e-6

	{
		const (
			H     = 8
			qLora = 4
		)
		cfg := Config{HiddenSize: H, RMSNormEps: eps}
		qLat := []float32{3, -5, 7, 11}
		qNorm := []float32{1, 1, 1, 1}
		wqB := make([]float32, H*qLora)
		for i := range wqB {
			wqB[i] = float32((i%7)-3) * 0.25
		}
		kvRaw := []float32{2, 4, -6, 8, -10, 12, 14, -16}
		kvNorm := []float32{1, 1, 1, 1, 1, 1, 1, 1}

		qrProd := rmsnormCfg(qLat, qNorm, eps, cfg)
		qProd := matRows(wqB, qrProd, H, qLora)
		kvProd := rmsnormCfg(kvRaw, kvNorm, eps, cfg)

		qOra, kvOra := v41LatentNormOracle(qLat, qNorm, wqB, kvRaw, kvNorm, qLora, H, eps, cfg)
		if !equalFloat32Slices(qProd, qOra) {
			t.Fatalf("production q = %v, oracle q = %v; the reference q_norm->wq_b order is not applied", qProd, qOra)
		}
		if !equalFloat32Slices(kvProd, kvOra) {
			t.Fatalf("production kv = %v, oracle kv = %v; the reference kv_norm order is not applied", kvProd, kvOra)
		}
		if equalFloat32Slices(matRows(wqB, qLat, H, qLora), qProd) {
			t.Fatal("un-normed and normed q agree; the fixture is not discriminating")
		}
		if maxAbs32(qrProd) >= maxAbs32(qLat) {
			t.Fatalf("normed latent max |v| = %g >= raw max |v| = %g; the norm did not bound the magnitude",
				maxAbs32(qrProd), maxAbs32(qLat))
		}
	}

	{
		const hd = 512
		big := make([]float32, hd)
		for i := range big {
			big[i] = 1e19
		}
		var dot float32
		for i := 0; i < hd; i++ {
			dot += big[i] * big[i]
		}
		if !math.IsInf(float64(dot), 1) {
			t.Fatalf("512-term accumulation of 1e19 magnitudes = %g, want +Inf (the non-finite producer)", dot)
		}
	}

	m := v41LatentNormPatchedMHC(t)
	for _, suffix := range []string{"attn.wq_a.weight", "attn.wkv.weight"} {
		name := layerName(0, suffix)
		weights := append([]float32(nil), m.tensor(name)...)
		for i := range weights {
			weights[i] *= 1e6
		}
		v41WriteTensorF32(t, m, name, weights)
	}
	if err := m.v41ForwardAdmitted(); err != nil {
		t.Fatalf("full-geometry model refused at admission: %v", err)
	}
	act, err := m.forwardV41([]int{0, 1}, nil)
	if err != nil {
		t.Fatalf("full-path forward error = %v, want finite normalized projections", err)
	}
	if act == nil || len(act.Logits) != 2 {
		t.Fatalf("full-path forward returned %v, want two logit rows", act)
	}
	want := v41OracleForwardLatentNorm(t, m, []int{0, 1}, v41LatentNormOpts{})
	for r, row := range act.Logits {
		for i, v := range row {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("logits[%d][%d] = %v, want finite; the latent norm did not bound the attention input", r, i, v)
			}
		}
		v41LogitsClose(t, "large pre-norm full forward", row, want[r])
	}
	for _, control := range []struct {
		name string
		opts v41LatentNormOpts
	}{
		{name: "omit Q norm", opts: v41LatentNormOpts{omitQ: true}},
		{name: "omit KV norm", opts: v41LatentNormOpts{omitKV: true}},
	} {
		bad := v41OracleForwardLatentNorm(t, m, []int{0, 1}, control.opts)
		if !v41LogitsDiverge(sysFlatten(want), sysFlatten(bad), cpuOracleTol) {
			t.Fatalf("%s does not move full-forward logits beyond tolerance %g", control.name, cpuOracleTol)
		}
	}
}

func maxAbs32(v []float32) float32 {
	var m float32
	for _, x := range v {
		if a := float32(math.Abs(float64(x))); a > m {
			m = a
		}
	}
	return m
}
