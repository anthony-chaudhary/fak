package model

import "testing"

func hybridKVGroupCfg() Config {
	return Config{
		NumLayers:           3,
		NumHeads:            4,
		NumKVHeads:          2,
		HeadDim:             8,
		LayerTypes:          []string{"linear_attention", "sliding_attention", "full_attention"},
		Window:              []int{-1, 4, -1},
		LinearNumKeyHeads:   2,
		LinearNumValueHeads: 2,
		LinearKeyHeadDim:    4,
		LinearValueHeadDim:  4,
		LinearConvKernelDim: 3,
	}
}

func TestKVLayerGroupClassification(t *testing.T) {
	cfg := hybridKVGroupCfg()
	want := []KVLayerGroup{KVGroupRecurrent, KVGroupSlidingWindow, KVGroupFull}
	for l, g := range want {
		if got := cfg.KVLayerGroupOf(l); got != g {
			t.Fatalf("layer %d group = %v, want %v", l, got, g)
		}
	}
	plain := Config{NumLayers: 4, NumHeads: 4, NumKVHeads: 2, HeadDim: 8}
	for l := 0; l < plain.NumLayers; l++ {
		if got := plain.KVLayerGroupOf(l); got != KVGroupFull {
			t.Fatalf("plain layer %d group = %v, want full-attention", l, got)
		}
	}
}

func TestKVGroupBudgetArithmetic(t *testing.T) {
	cfg := hybridKVGroupCfg()
	stride := cfg.NumKVHeads * cfg.HeadDim // 16
	const window = 4

	wantRecurrent := 32 + 48
	if got := cfg.recurrentStateFloats(); got != wantRecurrent {
		t.Fatalf("recurrentStateFloats = %d, want %d", got, wantRecurrent)
	}

	for _, ctx := range []int{0, 1, 2, 4, 8, 16, 64, 256} {
		b := cfg.KVGroupBudgetAt(ctx)

		if b.FullLayers != 1 || b.WindowLayers != 1 || b.RecurrentLayers != 1 {
			t.Fatalf("ctx=%d group layer counts = full %d / window %d / recurrent %d, want 1/1/1",
				ctx, b.FullLayers, b.WindowLayers, b.RecurrentLayers)
		}

		wantFull := ctx * stride * kvGroupPlanes
		if b.FullFloats != wantFull {
			t.Fatalf("ctx=%d full floats = %d, want %d (linear in ctx)", ctx, b.FullFloats, wantFull)
		}

		residentWindow := ctx
		if residentWindow > window {
			residentWindow = window
		}
		wantWindow := residentWindow * stride * kvGroupPlanes
		if b.WindowFloats != wantWindow {
			t.Fatalf("ctx=%d window floats = %d, want %d (cap at window=%d)", ctx, b.WindowFloats, wantWindow, window)
		}

		if b.RecurrentFloats != wantRecurrent {
			t.Fatalf("ctx=%d recurrent floats = %d, want %d (O(1) in ctx)", ctx, b.RecurrentFloats, wantRecurrent)
		}
	}

	small, large := cfg.KVGroupBudgetAt(window), cfg.KVGroupBudgetAt(window*100)
	if small.WindowFloats != large.WindowFloats {
		t.Fatalf("window floats grew past window: %d -> %d", small.WindowFloats, large.WindowFloats)
	}
	if large.FullFloats <= small.FullFloats {
		t.Fatalf("full floats did not grow with ctx: %d -> %d", small.FullFloats, large.FullFloats)
	}
	if small.RecurrentFloats != large.RecurrentFloats {
		t.Fatalf("recurrent floats changed with ctx: %d -> %d", small.RecurrentFloats, large.RecurrentFloats)
	}
}

func TestKVGroupBudgetBeatsUniform(t *testing.T) {
	cfg := hybridKVGroupCfg()
	const ctx = 1024
	grouped := cfg.KVGroupBudgetAt(ctx).TotalFloats()
	uniform := cfg.UniformKVFloats(ctx)
	if grouped >= uniform {
		t.Fatalf("grouped budget %d not smaller than uniform %d at ctx=%d", grouped, uniform, ctx)
	}
	stride := cfg.NumKVHeads * cfg.HeadDim
	wantFullShare := ctx * stride * kvGroupPlanes
	if got := cfg.KVGroupBudgetAt(ctx).FullFloats; got != wantFullShare {
		t.Fatalf("full-layer grouped share = %d, want uniform share %d", got, wantFullShare)
	}
}

func TestResidentKVFloatsGateDefaultOff(t *testing.T) {
	cfg := hybridKVGroupCfg()
	const ctx = 512

	if HybridKVGroupsEnabled() {
		t.Fatal("hybrid KV groups must default OFF")
	}
	if got, want := cfg.ResidentKVFloats(ctx), cfg.UniformKVFloats(ctx); got != want {
		t.Fatalf("gate off: ResidentKVFloats = %d, want uniform %d", got, want)
	}

	t.Setenv("FAK_HYBRID_KV", "1")
	if !HybridKVGroupsEnabled() {
		t.Fatal("FAK_HYBRID_KV=1 must enable hybrid KV groups")
	}
	if got, want := cfg.ResidentKVFloats(ctx), cfg.KVGroupBudgetAt(ctx).TotalFloats(); got != want {
		t.Fatalf("gate on: ResidentKVFloats = %d, want grouped %d", got, want)
	}
	if cfg.ResidentKVFloats(ctx) >= cfg.UniformKVFloats(ctx) {
		t.Fatalf("gate on: grouped %d not smaller than uniform %d", cfg.ResidentKVFloats(ctx), cfg.UniformKVFloats(ctx))
	}
}

func TestGroupBudgetBlocks(t *testing.T) {
	cfg := hybridKVGroupCfg()
	const blockTokens = 4
	pool := NewPagedKVPool(cfg, blockTokens)

	full, window, recurrent := pool.GroupBudgetBlocks(cfg, 10)
	if full != 3 || window != 1 || recurrent != 0 {
		t.Fatalf("GroupBudgetBlocks(10) = full %d / window %d / recurrent %d, want 3/1/0", full, window, recurrent)
	}

	full1, window1, _ := pool.GroupBudgetBlocks(cfg, 4)
	full2, window2, _ := pool.GroupBudgetBlocks(cfg, 400)
	if window1 != window2 {
		t.Fatalf("window block demand grew past window: %d -> %d", window1, window2)
	}
	if full2 <= full1 {
		t.Fatalf("full block demand did not grow with ctx: %d -> %d", full1, full2)
	}
}
