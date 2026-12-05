package model

import "testing"

func compressionScheduleCfg() Config {
	return Config{
		NumLayers:      2,
		NumHeads:       4,
		NumKVHeads:     1,
		HeadDim:        8,
		Window:         []int{128, 128},
		CompressRatios: []int{2, 0},
	}
}

// fak-test:runtime fast est=1ms
func TestKVLayerGroupCompressionScheduleNeverWindowOnly(t *testing.T) {
	cfg := compressionScheduleCfg()
	if !cfg.hasKVCompressionSchedule() {
		t.Fatal("fixture does not declare a compression schedule; the guard arm is vacuous")
	}

	if got := cfg.KVLayerGroupOf(0); got == KVGroupSlidingWindow {
		t.Fatalf("compressing layer 0 classified %v; windowForLayer() alone omits its compressed rows", got)
	}
	const ctx = 4096
	if got, want := cfg.KVLayerResidentPositions(0, ctx), ctx; got != want {
		t.Fatalf("compressing layer 0 resident positions = %d, want %d (full ctx, not window-capped)", got, want)
	}
	if got, want := cfg.KVLayerResidentFloats(0, ctx), ctx*cfg.NumKVHeads*cfg.HeadDim*kvGroupPlanes; got != want {
		t.Fatalf("compressing layer 0 resident floats = %d, want %d", got, want)
	}
}

// fak-test:runtime fast est=1ms
func TestResidentKVFloatsV41CompressionNeverWindowOnly(t *testing.T) {
	_, cfg := readDeepSeekV41Config(t)
	if !cfg.hasKVCompressionSchedule() {
		t.Fatal("V4.1 fixture does not declare a compression schedule; the witness is vacuous")
	}
	t.Setenv("FAK_HYBRID_KV", "1")

	const ctx = 1048576
	windowOnly := 0
	for l := 0; l < cfg.NumLayers; l++ {
		w := cfg.windowForLayer(l)
		if w <= 0 || w > ctx {
			w = ctx
		}
		windowOnly += w * cfg.NumKVHeads * cfg.HeadDim * kvGroupPlanes
	}
	if windowOnly == 0 || windowOnly == cfg.UniformKVFloats(ctx) {
		t.Fatalf("window-only baseline %d is degenerate (uniform=%d); witness vacuous", windowOnly, cfg.UniformKVFloats(ctx))
	}
	if got := cfg.ResidentKVFloats(ctx); got == windowOnly {
		t.Fatalf("ResidentKVFloats(%d) = %d equals the window-only figure; the compression schedule was dropped", ctx, got)
	}
}
