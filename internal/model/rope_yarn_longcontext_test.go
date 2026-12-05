package model

import (
	"math"
	"testing"
)

const bonsaiShaped262K = `{
	"model_type": "qwen3_5_text",
	"hidden_size": 6144, "num_hidden_layers": 8, "num_attention_heads": 24,
	"num_key_value_heads": 4, "head_dim": 256, "intermediate_size": 17408,
	"vocab_size": 248320, "rms_norm_eps": 1e-6,
	"layer_types": [
		"linear_attention", "linear_attention", "linear_attention", "full_attention",
		"linear_attention", "linear_attention", "linear_attention", "full_attention"
	],
	"partial_rotary_factor": 0.25,
	"max_position_embeddings": 262144,
	"rope_theta": 10000000,
	"rope_scaling": {
		"rope_type": "yarn", "factor": 8.0,
		"original_max_position_embeddings": 32768
	}
}`

const bonsaiShapedBase = `{
	"model_type": "qwen3_5_text",
	"hidden_size": 6144, "num_hidden_layers": 8, "num_attention_heads": 24,
	"num_key_value_heads": 4, "head_dim": 256, "intermediate_size": 17408,
	"vocab_size": 248320, "rms_norm_eps": 1e-6,
	"layer_types": [
		"linear_attention", "linear_attention", "linear_attention", "full_attention",
		"linear_attention", "linear_attention", "linear_attention", "full_attention"
	],
	"partial_rotary_factor": 0.25,
	"max_position_embeddings": 32768,
	"rope_theta": 10000000
}`

const (
	yarnLongCtx      = 262144 // the extended window
	yarnOrigCtx      = 32768  // the trained window
	yarnLongCtxScale = 8.0    // yarnLongCtx / yarnOrigCtx
)

func TestYarnLongContextConfigReachesYarnAt262K(t *testing.T) {
	cfg := decodeRopeCfg(t, bonsaiShaped262K)

	if cfg.RopeScaling != "yarn" {
		t.Fatalf("RopeScaling = %q, want %q — a 262K config on a bare inv_freq mis-rotates every long offset", cfg.RopeScaling, "yarn")
	}
	if cfg.RopeFactor != yarnLongCtxScale {
		t.Fatalf("RopeFactor = %v, want %v", cfg.RopeFactor, yarnLongCtxScale)
	}
	if cfg.RopeOrigContext != yarnOrigCtx {
		t.Fatalf("RopeOrigContext = %d, want %d", cfg.RopeOrigContext, yarnOrigCtx)
	}
	if cfg.MaxPositionEmbeddings != yarnLongCtx {
		t.Fatalf("MaxPositionEmbeddings = %d, want %d", cfg.MaxPositionEmbeddings, yarnLongCtx)
	}
	if got := float64(cfg.RopeOrigContext) * cfg.RopeFactor; got != float64(cfg.MaxPositionEmbeddings) {
		t.Fatalf("original_max_position_embeddings * factor = %v, want max_position_embeddings %d", got, cfg.MaxPositionEmbeddings)
	}

	if !cfg.IsQwen35Hybrid() {
		t.Fatal("fixture is not recognized as a Qwen3.5/3.6 hybrid — the partial-rotary and KV-layer branches under test would not fire")
	}
	if got := cfg.rotaryDim(); got != 64 {
		t.Fatalf("rotaryDim = %d, want 64", got)
	}
	if got := cfg.invFreqDenom(); got != 64 {
		t.Fatalf("invFreqDenom = %d, want the rotary dim 64 (head_dim 256 would over-scale every frequency)", got)
	}

	wantAttn := 0.1*math.Log(yarnLongCtxScale) + 1
	if got := cfg.ropeAttentionFactor(); math.Abs(got-wantAttn) > 1e-12 {
		t.Fatalf("ropeAttentionFactor = %v, want %v (0.1*ln(factor)+1)", got, wantAttn)
	}
}

func yarnRefInvFreq(headDim int, partial, theta, factor float64, origCtx int, betaFast, betaSlow float64) []float64 {
	dim := int(float64(headDim) * partial)
	half := dim / 2

	correctionDim := func(rot float64) float64 {
		return (float64(dim) * math.Log(float64(origCtx)/(rot*2*math.Pi))) / (2 * math.Log(theta))
	}
	low := math.Max(math.Floor(correctionDim(betaFast)), 0)
	high := math.Min(math.Ceil(correctionDim(betaSlow)), float64(dim-1))

	inv := make([]float64, half)
	for j := 0; j < half; j++ {
		posFreq := math.Pow(theta, float64(2*j)/float64(dim))
		extrapolation := 1.0 / posFreq
		interpolation := 1.0 / (factor * posFreq)
		ramp := (float64(j) - low) / (high - low)
		ramp = math.Min(math.Max(ramp, 0), 1)
		extrapolationFactor := 1 - ramp
		inv[j] = interpolation*(1-extrapolationFactor) + extrapolation*extrapolationFactor
	}
	return inv
}

func TestYarnLongContextMatchesTheHFReferenceTable(t *testing.T) {
	cfg := decodeRopeCfg(t, bonsaiShaped262K)
	got := invFreq(cfg, 0)
	want := yarnRefInvFreq(256, 0.25, 1e7, yarnLongCtxScale, yarnOrigCtx, 32, 1)

	if len(got) != len(want) {
		t.Fatalf("inv_freq length = %d, want %d", len(got), len(want))
	}
	if len(got) != 32 {
		t.Fatalf("inv_freq length = %d, want 32 (rotary_dim 64 / 2)", len(got))
	}
	for j := range got {
		if d := math.Abs(got[j] - want[j]); d > 1e-15*math.Abs(want[j])+1e-18 {
			t.Fatalf("inv_freq[%d] = %.17g, HF reference = %.17g (delta %g)", j, got[j], want[j], d)
		}
	}
}

func bandsOf(t *testing.T, headDim int, partial, theta float64, origCtx int, betaFast, betaSlow float64) (extrapolated, interpolated []int) {
	t.Helper()
	dim := int(float64(headDim) * partial)
	correctionDim := func(rot float64) float64 {
		return (float64(dim) * math.Log(float64(origCtx)/(rot*2*math.Pi))) / (2 * math.Log(theta))
	}
	low := math.Max(math.Floor(correctionDim(betaFast)), 0)
	high := math.Min(math.Ceil(correctionDim(betaSlow)), float64(dim-1))
	for j := 0; j < dim/2; j++ {
		switch {
		case float64(j) <= low:
			extrapolated = append(extrapolated, j)
		case float64(j) >= high:
			interpolated = append(interpolated, j)
		}
	}
	if len(extrapolated) == 0 || len(interpolated) == 0 {
		t.Fatalf("degenerate ramp for this geometry: low=%v high=%v — the band assertions would be vacuous", low, high)
	}
	return extrapolated, interpolated
}

func TestYarnLongContextKeepsHighOffsetsInTheTrainedBand(t *testing.T) {
	cfg := decodeRopeCfg(t, bonsaiShaped262K)
	base := decodeRopeCfg(t, bonsaiShapedBase)
	if base.RopeScaling != "" {
		t.Fatalf("reference config picked up RopeScaling=%q; it must be the unscaled table", base.RopeScaling)
	}

	inv := invFreq(cfg, 0)
	bare := invFreq(base, 0)
	if len(inv) != len(bare) {
		t.Fatalf("table lengths differ: %d vs %d", len(inv), len(bare))
	}
	extrapolated, interpolated := bandsOf(t, 256, 0.25, 1e7, yarnOrigCtx, 32, 1)

	for _, j := range interpolated {
		if want := bare[j] / yarnLongCtxScale; inv[j] != want {
			t.Fatalf("inv_freq[%d] = %.17g, want the unscaled %.17g divided by factor %v = %.17g",
				j, inv[j], bare[j], yarnLongCtxScale, want)
		}
		longAngle := float64(yarnLongCtx) * inv[j]
		refAngle := float64(yarnOrigCtx) * bare[j]
		if longAngle != refAngle {
			t.Fatalf("dim %d: angle at extended offset %d = %.17g, want the unscaled angle at offset %d = %.17g",
				j, yarnLongCtx, longAngle, yarnOrigCtx, refAngle)
		}
	}

	cosLong, sinLong := ropeRowFromInv(inv, yarnLongCtx)
	cosRef, sinRef := ropeRowFromInv(bare, yarnOrigCtx)
	for _, j := range interpolated {
		if cosLong[j] != cosRef[j] || sinLong[j] != sinRef[j] {
			t.Fatalf("dim %d: (cos,sin) at offset %d = (%v,%v), want the unscaled row at offset %d = (%v,%v)",
				j, yarnLongCtx, cosLong[j], sinLong[j], yarnOrigCtx, cosRef[j], sinRef[j])
		}
	}

	const lastPos = yarnLongCtx - 1
	for _, j := range interpolated {
		effective := float64(lastPos) * inv[j] / bare[j]
		if effective >= float64(yarnOrigCtx) {
			t.Fatalf("dim %d: offset %d maps to effective position %.4f, want < %d (the trained window)",
				j, lastPos, effective, yarnOrigCtx)
		}
	}

	for _, j := range extrapolated {
		if inv[j] != bare[j] {
			t.Fatalf("inv_freq[%d] = %.17g, want the unscaled %.17g — high-frequency dims must be left alone by NTK-by-parts",
				j, inv[j], bare[j])
		}
		revs := float64(yarnOrigCtx) * bare[j] / (2 * math.Pi)
		if revs < 32 {
			t.Fatalf("dim %d is unscaled but completes only %.2f revolutions inside the trained %d-window (want >= 32): "+
				"running it to offset %d extrapolates into angles training never covered", j, revs, yarnOrigCtx, lastPos)
		}
	}

	var maxDelta float64
	cosBareLong, _ := ropeRowFromInv(bare, lastPos)
	cosYarnLong, _ := ropeRowFromInv(inv, lastPos)
	for j := range cosYarnLong {
		if d := math.Abs(float64(cosYarnLong[j] - cosBareLong[j])); d > maxDelta {
			maxDelta = d
		}
	}
	if maxDelta < 0.1 {
		t.Fatalf("yarn and unscaled cos rows at offset %d differ by only %g — the scaling is not running and this test is vacuous", lastPos, maxDelta)
	}
	t.Logf("offset %d: %d interpolated dims at exact trained-window parity, %d extrapolated dims periodic; max|cos delta| vs unscaled = %g",
		lastPos, len(interpolated), len(extrapolated), maxDelta)
}

func TestYarnLongContext262KKVBudgetIsBounded(t *testing.T) {
	cfg := decodeRopeCfg(t, bonsaiShaped262K)

	kvLayers := cfg.KVQuantLayers()
	if len(kvLayers) != 2 || kvLayers[0] != 3 || kvLayers[1] != 7 {
		t.Fatalf("KV-holding layers = %v, want [3 7] — the ~75%% linear-attention layers hold a recurrent state, not KV", kvLayers)
	}

	const perRowElems = 4 * 256
	f32 := cfg.KVCacheBytesAtBits(yarnLongCtx, 32)
	q4 := cfg.KVCacheBytesAtBits(yarnLongCtx, 4)

	wantF32 := int64(2) * 2 * perRowElems * 4 * yarnLongCtx // layers * (K+V) * elems * 4B
	if f32 != wantF32 {
		t.Fatalf("f32 KV at %d positions = %d bytes, want %d", yarnLongCtx, f32, wantF32)
	}
	if wantF32 != 4<<30 {
		t.Fatalf("fixture sanity: f32 KV = %d bytes, want exactly 4 GiB", wantF32)
	}
	if want := int64(768) << 20; q4 != want {
		t.Fatalf("4-bit KV at %d positions = %d bytes, want %d (768 MiB)", yarnLongCtx, q4, want)
	}
	if got := float64(f32) / float64(q4); math.Abs(got-32.0/6.0) > 1e-9 {
		t.Fatalf("f32:4-bit ratio = %v, want 32/6 — the group metadata is being dropped from the accounting", got)
	}

	dense := cfg
	dense.LayerTypes = nil
	if got := dense.KVCacheBytesAtBits(yarnLongCtx, 4); got != 4*q4 {
		t.Fatalf("all-layers 4-bit KV = %d bytes, want 4x the hybrid's %d", got, q4)
	}

	row := make([]float32, perRowElems)
	for i := range row {
		row[i] = float32(math.Sin(float64(i) * 0.37))
	}
	q := QuantizeKV4(row)
	bound := q.ErrorBound()
	if bound <= 0 {
		t.Fatalf("ErrorBound = %v on a non-constant row, want > 0", bound)
	}
	back := q.Dequantize()
	for i := range row {
		if d := float32(math.Abs(float64(back[i] - row[i]))); d > bound {
			t.Fatalf("element %d round-tripped with error %v, exceeding the stated bound %v", i, d, bound)
		}
	}
	t.Logf("262K KV: %d of %d layers hold KV; f32 %d MiB -> 4-bit %d MiB; round-trip error bound %g",
		len(kvLayers), cfg.NumLayers, f32>>20, q4>>20, bound)
}
