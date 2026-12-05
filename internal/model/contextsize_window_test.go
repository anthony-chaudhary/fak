package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

const gemma4WindowedCtx = 16384

const kvPerTokenPerLayerF32 = 2 * 512 * 3 * 4 // = 12288

func TestContextSizeConfigChargesPerLayerWindow(t *testing.T) {
	t.Setenv("FAK_HYBRID_KV", "1")
	cfg := gemma4ShapedConfig()
	kv := cfg.ContextSizeConfig().KV

	if len(kv.WindowPerLayer) != kv.NumLayers {
		t.Fatalf("WindowPerLayer = %v (len %d), want one entry per layer (NumLayers = %d): the corrected KVCacheShape is not reaching compute.KVConfig",
			kv.WindowPerLayer, len(kv.WindowPerLayer), kv.NumLayers)
	}
	for l, got := range kv.WindowPerLayer {
		wantWindow := cfg.Window[l]
		if wantWindow < 0 {
			wantWindow = 0 // the -1 full-attention sentinel is not a one-token bound
		}
		if got != wantWindow {
			t.Fatalf("WindowPerLayer[%d] = %d, want %d (source cadence Config.Window[%d] = %d)", l, got, wantWindow, l, cfg.Window[l])
		}
	}

	const uniformSlots = 30 * gemma4WindowedCtx         // 491520
	const windowedSlots = 25*1024 + 5*gemma4WindowedCtx // 107520
	wantUniform := int64(uniformSlots) * kvPerTokenPerLayerF32
	wantWindowed := int64(windowedSlots) * kvPerTokenPerLayerF32

	got := compute.EstimateKVStoreBytes(kv, gemma4WindowedCtx)
	if got == wantUniform {
		t.Fatalf("EstimateKVStoreBytes = %d, the UNIFORM over-estimate: the per-layer window is not being charged", got)
	}
	if got != wantWindowed {
		t.Fatalf("EstimateKVStoreBytes(ctx=%d) = %d, want %d (25 layers capped at 1024 + 5 global at full ctx)",
			gemma4WindowedCtx, got, wantWindowed)
	}

	if wantUniform*7 != got*32 {
		t.Errorf("over-charge ratio is not 32/7: uniform %d vs windowed %d", wantUniform, got)
	}
}

func TestContextSizeConfigGateOffStaysUniform(t *testing.T) {
	t.Setenv("FAK_HYBRID_KV", "")
	kv := gemma4ShapedConfig().ContextSizeConfig().KV

	if kv.WindowPerLayer != nil {
		t.Fatalf("gate off: WindowPerLayer = %v, want nil", kv.WindowPerLayer)
	}
	want := int64(30*gemma4WindowedCtx) * kvPerTokenPerLayerF32
	if got := compute.EstimateKVStoreBytes(kv, gemma4WindowedCtx); got != want {
		t.Fatalf("gate off: EstimateKVStoreBytes = %d, want the uniform %d", got, want)
	}
}

func TestContextSizeConfigNoWindowUnchanged(t *testing.T) {
	t.Setenv("FAK_HYBRID_KV", "1")
	plain := Config{NumLayers: 32, NumKVHeads: 8, HeadDim: 128, RopeTheta: 10000}
	kv := plain.ContextSizeConfig().KV

	if kv.WindowPerLayer != nil {
		t.Fatalf("uniformly-global model: WindowPerLayer = %v, want nil", kv.WindowPerLayer)
	}
	perLayer := int64(8 * 128 * 3 * 4)
	for _, ctx := range []int{1, 512, 4096, 131072} {
		for _, prec := range []compute.KVPrecision{compute.KVPrecisionF32, compute.KVPrecisionQ8} {
			cfg := kv
			cfg.Precision = prec
			bare := compute.KVConfig{NumLayers: 32, NumKVHeads: 8, HeadDim: 128, RopeTheta: 10000, Precision: prec}
			if got, want := compute.EstimateKVStoreBytes(cfg, ctx), compute.EstimateKVStoreBytes(bare, ctx); got != want {
				t.Errorf("ctx=%d prec=%v: projected %d, want the window-free %d", ctx, prec, got, want)
			}
		}
	}
	if got, want := compute.EstimateKVStoreBytes(kv, 4096), int64(32*4096)*perLayer; got != want {
		t.Errorf("f32 ctx=4096: %d, want %d", got, want)
	}
}

func TestContextSizeConfigWindowWiderThanContextUnchanged(t *testing.T) {
	t.Setenv("FAK_HYBRID_KV", "1")
	kv := gemma4ShapedConfig().ContextSizeConfig().KV // window 1024
	for _, ctx := range []int{1, 512, 1024} {
		want := int64(30*ctx) * kvPerTokenPerLayerF32
		if got := compute.EstimateKVStoreBytes(kv, ctx); got != want {
			t.Errorf("ctx=%d (at or below the 1024 window): %d, want the uniform %d", ctx, got, want)
		}
	}
	if got, want := compute.EstimateKVStoreBytes(kv, 1025), int64(30*1025)*kvPerTokenPerLayerF32; got >= want {
		t.Errorf("ctx=1025: %d, want strictly below the uniform %d", got, want)
	}
}

func TestContextSizeConfigAutoSizerDerivationUnchanged(t *testing.T) {
	cfg := gemma4ShapedConfig()
	cfg.MaxPositionEmbeddings = 131072
	const avail = 8 << 30 // 8 GiB ceiling: big enough to clear the 512-token floor, small

	t.Setenv("FAK_HYBRID_KV", "")
	offTokens, offPlan := compute.AutoSizeContextPlan(cfg.ContextSizeConfig(), nil, avail, -1)

	t.Setenv("FAK_HYBRID_KV", "1")
	onTokens, onPlan := compute.AutoSizeContextPlan(cfg.ContextSizeConfig(), nil, avail, -1)

	if offTokens <= compute.MinAutoContextTokens || offTokens >= cfg.MaxPositionEmbeddings {
		t.Fatalf("derived %d tokens, which is a clamp endpoint — the test would be vacuous; retune avail", offTokens)
	}
	if onTokens != offTokens {
		t.Fatalf("gate flipped the DERIVED context: %d with the window vs %d without. largestFittingContext must keep dividing by the uniform per-token rate until the cache trims, or this reserves less than it allocates",
			onTokens, offTokens)
	}
	offKV, onKV := offPlan.ByClass()[compute.MemoryKVCache], onPlan.ByClass()[compute.MemoryKVCache]
	if offKV <= 0 || onKV <= 0 {
		t.Fatalf("no kv_cache demand row: off=%d on=%d", offKV, onKV)
	}
	if onKV >= offKV {
		t.Errorf("kv_cache demand at %d tokens: %d with the window, %d without — the discount is not reaching the plan", onTokens, onKV, offKV)
	}
	wantOn := int64(25*1024+5*onTokens) * kvPerTokenPerLayerF32
	if onKV != wantOn {
		t.Errorf("kv_cache demand = %d, want %d (25 layers capped at 1024 + 5 global at %d)", onKV, wantOn, onTokens)
	}
}
