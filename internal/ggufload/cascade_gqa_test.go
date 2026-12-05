package ggufload

import (
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

// fak-test:runtime fast est=2s
func TestCascadeGQAMemoryAndThroughput(t *testing.T) {
	prefixes := []int{4096, 8192, 16384}
	const (
		batchSize = 64
		sufCap    = 512
	)

	qwen38Cfg := model.Config{
		ModelType:             "qwen35",
		NumLayers:             64,
		NumHeads:              32,
		NumKVHeads:            4,
		HeadDim:               128,
		FullAttentionInterval: 4,
		LayerTypes: func() []string {
			lt := make([]string, 64)
			for i := range lt {
				if (i+1)%4 == 0 {
					lt[i] = "full_attention"
				} else {
					lt[i] = "linear_attention"
				}
			}
			return lt
		}(),
	}

	gqaCfg := model.Config{
		ModelType:  "llama",
		NumLayers:  32,
		NumHeads:   32,
		NumKVHeads: 8,
		HeadDim:    128,
	}

	mlaModelCfg := model.Config{
		ModelType: "deepseek2",
		NumLayers: 60,
		NumHeads:  128,
	}
	mlaCfg := &model.MLAConfig{
		KVLatentDim: 512,
		RopeDim:     64,
	}

	models := []struct {
		name string
		cfg  model.Config
		mla  *model.MLAConfig
	}{
		{name: "Qwen3.8-Hybrid", cfg: qwen38Cfg},
		{name: "Standard-GQA", cfg: gqaCfg},
		{name: "MLA-Latent", cfg: mlaModelCfg, mla: mlaCfg},
	}

	for _, mc := range models {
		for _, p := range prefixes {
			dc := CascadeDecoderConfigFromModel(mc.cfg, mc.mla, p, sufCap, batchSize, true)
			dc.BandwidthGBps = 900.0
			dc.WeightReadBytes = 8 << 30
			b := ComputeCascadeMemoryBudget(dc, batchSize)
			if b.VRAMReduction < 4.0 {
				t.Fatalf("%s C=%d P=%d expected >=4x VRAM reduction, got %.2fx", mc.name, batchSize, p, b.VRAMReduction)
			}
			if b.CascadeTokPerSec <= b.BaselineTokPerSec {
				t.Fatalf("%s C=%d P=%d expected cascade tok/s (%.1f) > baseline (%.1f)",
					mc.name, batchSize, p, b.CascadeTokPerSec, b.BaselineTokPerSec)
			}
			t.Logf("%s C=%d P=%d: baseKV=%.1f MiB cascKV=%.1f MiB (%.2fx) base=%.1f tok/s casc=%.1f tok/s (%.2fx)",
				mc.name, batchSize, p,
				float64(b.BaselineKVBytes)/(1<<20),
				float64(b.CascadeKVBytes)/(1<<20),
				b.VRAMReduction,
				b.BaselineTokPerSec,
				b.CascadeTokPerSec,
				b.Speedup)
		}
	}
}

// fak-test:runtime fast est=2s
func TestCascadeGQADecoderParity(t *testing.T) {
	qwen38Cfg := model.Config{
		ModelType:             "qwen35",
		NumLayers:             8,
		NumHeads:              8,
		NumKVHeads:            2,
		HeadDim:               64,
		FullAttentionInterval: 4,
		LayerTypes: []string{
			"linear_attention", "linear_attention", "linear_attention", "full_attention",
			"linear_attention", "linear_attention", "linear_attention", "full_attention",
		},
	}
	mlaCfg := &model.MLAConfig{KVLatentDim: 48, RopeDim: 16}

	cases := []struct {
		name string
		dc   CascadeDecoderConfig
	}{
		{
			name: "Qwen38",
			dc:   CascadeDecoderConfigFromModel(qwen38Cfg, nil, 32, 16, 2, false),
		},
		{
			name: "MLA",
			dc:   CascadeDecoderConfigFromModel(model.Config{NumLayers: 4, NumHeads: 8}, mlaCfg, 32, 16, 2, false),
		},
		{
			name: "GenericHybrid",
			dc: CascadeDecoderConfigFromModel(model.Config{
				ModelType:             "nemotron_h",
				NumLayers:             8,
				NumHeads:              8,
				NumKVHeads:            2,
				HeadDim:               64,
				FullAttentionInterval: 4,
			}, nil, 32, 16, 2, false),
		},
		{
			name: "StandardGQA",
			dc: CascadeDecoderConfigFromModel(model.Config{
				ModelType:  "llama",
				NumLayers:  4,
				NumHeads:   8,
				NumKVHeads: 2,
				HeadDim:    64,
			}, nil, 32, 16, 2, false),
		},
	}

	if cases[2].dc.Arch != compute.CascadeArchHybrid || cases[2].dc.FullAttnLayers != 2 {
		t.Fatalf("GenericHybrid expected Arch=%v FullAttnLayers=2, got Arch=%v FullAttnLayers=%d",
			compute.CascadeArchHybrid, cases[2].dc.Arch, cases[2].dc.FullAttnLayers)
	}
	if cases[3].dc.Arch != compute.CascadeArchGQA || cases[3].dc.FullAttnLayers != 4 {
		t.Fatalf("StandardGQA expected Arch=%v FullAttnLayers=4, got Arch=%v FullAttnLayers=%d",
			compute.CascadeArchGQA, cases[3].dc.Arch, cases[3].dc.FullAttnLayers)
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dc := tc.dc
			pool, err := compute.NewSharedPrefixPool(dc.KVHeads, dc.KeyDim, dc.ValueDim, dc.PrefLen, dc.PrefLen, false)
			if err != nil {
				t.Fatalf("NewSharedPrefixPool: %v", err)
			}
			defer pool.Release()

			kStride := dc.KVHeads * dc.KeyDim
			vStride := dc.KVHeads * dc.ValueDim
			prefK := make([]float32, dc.PrefLen*kStride)
			prefV := make([]float32, dc.PrefLen*vStride)
			for i := range prefK {
				prefK[i] = float32((i%13)-6) * 0.05
			}
			for i := range prefV {
				prefV[i] = float32((i%11)-5) * 0.07
			}
			if err := pool.LoadPrefix(prefK, prefV); err != nil {
				t.Fatalf("LoadPrefix: %v", err)
			}

			positions := []int{31, 40}
			c := len(positions)
			q := make([]float32, c*dc.Heads*dc.KeyDim)
			sufK := make([]float32, c*dc.SufCap*kStride)
			sufV := make([]float32, c*dc.SufCap*vStride)
			out := make([]float32, c*dc.Heads*dc.ValueDim)
			for i := range q {
				q[i] = float32((i%9)-4) * 0.1
			}
			for i := range sufK {
				sufK[i] = float32((i%17)-8) * 0.04
			}
			for i := range sufV {
				sufV[i] = float32((i%15)-7) * 0.06
			}

			if err := CascadeAttendLayer(dc, pool, sufK, sufV, q, nil, out, positions); err != nil {
				t.Fatalf("CascadeAttendLayer: %v", err)
			}

			for i, v := range out {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					t.Fatalf("out[%d] is non-finite: %v", i, v)
				}
			}
		})
	}
}

func BenchmarkCascadeGQAC64(b *testing.B) {
	dc := CascadeDecoderConfig{
		Enabled:  true,
		Arch:     compute.CascadeArchQwen38,
		Heads:    16,
		KVHeads:  4,
		HeadDim:  64,
		KeyDim:   64,
		ValueDim: 64,
		PrefLen:  4096,
		SufCap:   128,
		MaxBatch: 64,
	}
	pool, err := compute.NewSharedPrefixPool(dc.KVHeads, dc.KeyDim, dc.ValueDim, dc.PrefLen, dc.PrefLen, false)
	if err != nil {
		b.Fatal(err)
	}
	defer pool.Release()

	const C = 64
	kStride := dc.KVHeads * dc.KeyDim
	vStride := dc.KVHeads * dc.ValueDim
	q := make([]float32, C*dc.Heads*dc.KeyDim)
	sufK := make([]float32, C*dc.SufCap*kStride)
	sufV := make([]float32, C*dc.SufCap*vStride)
	out := make([]float32, C*dc.Heads*dc.ValueDim)
	positions := make([]int, C)
	for i := range positions {
		positions[i] = dc.PrefLen + 32
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := CascadeAttendLayer(dc, pool, sufK, sufV, q, nil, out, positions); err != nil {
			b.Fatal(err)
		}
	}
}

func TestSharedPrefixLenMultiModel(t *testing.T) {
	prompts := [][]int{
		{1, 2, 3, 4, 5},
		{1, 2, 3, 9, 8},
		{1, 2, 3, 4},
	}
	if got := SharedPrefixLen(prompts, []int{0, 1, 2}); got != 3 {
		t.Fatalf("SharedPrefixLen = %d, want 3", got)
	}
	if got := SharedPrefixLen(prompts, []int{0, 2}); got != 3 {
		t.Fatalf("SharedPrefixLen([0,2]) = %d, want 3", got)
	}
	if got := SharedPrefixLen(prompts, []int{0}); got != 0 {
		t.Fatalf("SharedPrefixLen(single) = %d, want 0", got)
	}
}
