package model

import (
	"math"
	"testing"
)

func TestMiniMaxM4FP4BlockRoundTrip(t *testing.T) {
	t.Run("exact_e2m1_levels", func(t *testing.T) {
		src := []float32{
			0, 0.5, 1, 1.5, 2, 3, 4, 6,
			-0.5, -1, -1.5, -2, -3, -4, -6, 0,
		}
		codes, scales := Quantize1DFP4Block(src)
		if len(codes) != len(src)/2 {
			t.Fatalf("codes len = %d, want len(src)/2 packed nibble bytes = %d", len(codes), len(src)/2)
		}
		if len(scales) != 1 || scales[0] != 1.0 {
			t.Fatalf("scales = %v, want [1]", scales)
		}
		got := Dequantize1DFP4Block(codes, scales, len(src))
		for i, want := range src {
			if got[i] != want {
				t.Fatalf("idx %d: got %g, want %g", i, got[i], want)
			}
		}
	})

	t.Run("scaled_multiblock_accuracy", func(t *testing.T) {
		n := 37
		src := make([]float32, n)
		for i := range src {
			src[i] = float32(math.Sin(float64(i)*0.41)) * 3.5
		}
		codes, scales := Quantize1DFP4Block(src)
		if len(scales) != 3 {
			t.Fatalf("scales len = %d, want 3", len(scales))
		}
		got := Dequantize1DFP4Block(codes, scales, n)
		if len(got) != n {
			t.Fatalf("got len = %d, want %d", len(got), n)
		}
		for i := range src {
			tol := float32(math.Abs(float64(src[i])))*0.35 + 0.25
			if diff := float32(math.Abs(float64(got[i] - src[i]))); diff > tol {
				t.Fatalf("idx %d: got %g, want %g (diff %g > tol %g)", i, got[i], src[i], diff, tol)
			}
		}
	})
}

func TestMiniMaxM4BatchedMoEPrefillParity(t *testing.T) {
	m, _ := buildMiniMaxM4Fixture(t, 2, 4, 2)
	const layer = 2
	const batch = 8
	H := m.Cfg.HiddenSize
	x := make([][]float32, batch)
	for q := 0; q < batch; q++ {
		row := make([]float32, H)
		for i := 0; i < H; i++ {
			row[i] = float32(math.Sin(float64(q*H+i)*0.19)) * 0.25
		}
		x[q] = row
	}

	mat := f32Kernel{m}
	want := make([][]float32, batch)
	for q := 0; q < batch; q++ {
		want[q] = glmMoeFFN{}.apply(m, layer, x[q], mat)
	}

	got := RunM4BatchedMoEPrefillPanel(m, layer, x)
	if len(got) != batch {
		t.Fatalf("got batch = %d, want %d", len(got), batch)
	}
	var maxDiff float32
	for q := 0; q < batch; q++ {
		if len(got[q]) != H {
			t.Fatalf("row %d len = %d, want %d", q, len(got[q]), H)
		}
		for i := 0; i < H; i++ {
			if d := float32(math.Abs(float64(got[q][i] - want[q][i]))); d > maxDiff {
				maxDiff = d
			}
		}
	}
	if maxDiff > 1e-4 {
		t.Fatalf("maxAbsDiff = %g > 1e-4", maxDiff)
	}
}

func TestMiniMaxM4ExpertRingLRU(t *testing.T) {
	t.Run("pinned_retention_and_lru_eviction", func(t *testing.T) {
		ring := NewM4ExpertRing(2, 2)
		if !ring.Pin(0, 0) || !ring.Pin(0, 1) {
			t.Fatalf("expected Pin to succeed within pinnedCap")
		}
		if ring.Pin(0, 2) {
			t.Fatalf("expected Pin beyond pinnedCap to return false")
		}

		if ring.Acquire(0, 10) {
			t.Fatalf("expected initial acquire of 10 to miss")
		}
		if ring.Acquire(0, 11) {
			t.Fatalf("expected initial acquire of 11 to miss")
		}
		if !ring.Acquire(0, 10) {
			t.Fatalf("expected second acquire of 10 to hit")
		}
		if ring.Acquire(0, 12) {
			t.Fatalf("expected initial acquire of 12 to miss and evict 11")
		}
		if ring.Acquire(0, 11) {
			t.Fatalf("expected evicted expert 11 to miss")
		}
		if !ring.Acquire(0, 0) || !ring.Acquire(0, 1) {
			t.Fatalf("expected pinned experts 0 and 1 to remain resident")
		}
		st := ring.Stats()
		if st.Evictions < 2 {
			t.Fatalf("evictions = %d, want >= 2", st.Evictions)
		}
	})

	t.Run("pre_gemv_prefetch_batch_hit_rate", func(t *testing.T) {
		ring := NewM4ExpertRing(1, 8)
		ring.Pin(2, 0)
		batch := []int{0, 3, 7, 15, 31, 63, 127, 255, 383}
		ring.PrefetchBatch(2, batch)
		for _, e := range batch {
			if !ring.Acquire(2, e) {
				t.Fatalf("expected pre-GEMV prefetched expert %d to be resident", e)
			}
		}
		st := ring.Stats()
		if st.Hits != int64(len(batch)) || st.Misses != 0 || st.HitRate() != 1.0 {
			t.Fatalf("unexpected stats: %+v hitRate=%g", st, st.HitRate())
		}
	})
}

func BenchmarkMiniMaxM4BatchedMoEPrefill(b *testing.B) {
	cfg := Config{
		ModelType:           "minimax_m4",
		HiddenSize:          128,
		IntermediateSize:    96,
		MoEIntermediateSize: 96,
		NumLayers:           1,
		NumExperts:          16,
		NumExpertsPerTok:    4,
		NSharedExperts:      1,
		RoutedScalingFactor: 1.5,
		ScoringFunc:         "sigmoid",
		NormTopKProb:        true,
	}
	mb := newM4TestBuilder(cfg)
	seq := 0
	fill := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			seq++
			out[i] = float32(math.Sin(float64(seq)*0.31)) * 0.05
		}
		return out
	}
	H, I := cfg.HiddenSize, cfg.IntermediateSize
	mb.add(routerName(0), []int{cfg.NumExperts, H}, fill(cfg.NumExperts*H))
	for e := 0; e < cfg.NumExperts; e++ {
		mb.add(expertName(0, e, "gate_proj.weight"), []int{I, H}, fill(I*H))
		mb.add(expertName(0, e, "up_proj.weight"), []int{I, H}, fill(I*H))
		mb.add(expertName(0, e, "down_proj.weight"), []int{H, I}, fill(H*I))
	}
	mb.add(layerName(0, "mlp.shared_experts.gate_proj.weight"), []int{I, H}, fill(I*H))
	mb.add(layerName(0, "mlp.shared_experts.up_proj.weight"), []int{I, H}, fill(I*H))
	mb.add(layerName(0, "mlp.shared_experts.down_proj.weight"), []int{H, I}, fill(H*I))
	m := mb.build()

	const P = 32
	x := make([][]float32, P)
	for q := 0; q < P; q++ {
		x[q] = fill(H)
	}
	mat := f32Kernel{m}

	b.Run("batched_panel", func(b *testing.B) {
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			_ = RunM4BatchedMoEPrefillPanel(m, 0, x)
		}
	})

	b.Run("token_by_token", func(b *testing.B) {
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			for q := 0; q < P; q++ {
				_ = glmMoeFFN{}.apply(m, 0, x[q], mat)
			}
		}
	})
}
