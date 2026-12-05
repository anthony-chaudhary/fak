package ggufload

import (
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

type CascadeDecoderConfig struct {
	Enabled         bool
	Arch            compute.CascadeArchKind
	Layers          int
	FullAttnLayers  int
	Heads           int
	KVHeads         int
	HeadDim         int
	KeyDim          int
	ValueDim        int
	SlidingWindow   int
	PrefLen         int
	SufCap          int
	MaxBatch        int
	KVHalf          bool
	BandwidthGBps   float64
	WeightReadBytes int64
}

type CascadeMemoryBudget struct {
	BatchSize         int
	PrefLen           int
	SufCap            int
	BaselineKVBytes   int64
	CascadeKVBytes    int64
	SharedPrefixBytes int64
	PrivateSufBytes   int64
	VRAMReduction     float64
	BaselineTokPerSec float64
	CascadeTokPerSec  float64
	Speedup           float64
}

type CascadeModelSpec struct {
	Layers         int
	FullAttnLayers int
	Heads          int
	KVHeads        int
	HeadDim        int
	KeyDim         int
	ValueDim       int
	SlidingWindow  int
	IsHybrid       bool
	IsMLA          bool
}

func CascadeDecoderConfigFromSpec(spec CascadeModelSpec, prefLen, sufCap, maxBatch int, kvHalf bool) CascadeDecoderConfig {
	arch := compute.CascadeArchGQA
	if spec.IsMLA {
		arch = compute.CascadeArchMLA
	} else if spec.IsHybrid {
		arch = compute.CascadeArchHybrid
	}
	fullLayers := spec.FullAttnLayers
	if fullLayers <= 0 {
		fullLayers = spec.Layers
	}
	keyDim := spec.KeyDim
	if keyDim <= 0 {
		keyDim = spec.HeadDim
	}
	valDim := spec.ValueDim
	if valDim <= 0 {
		valDim = spec.HeadDim
	}
	if maxBatch <= 0 {
		maxBatch = 64
	}
	if sufCap <= 0 {
		sufCap = 512
	}
	return CascadeDecoderConfig{
		Enabled:        prefLen > 0,
		Arch:           arch,
		Layers:         spec.Layers,
		FullAttnLayers: fullLayers,
		Heads:          spec.Heads,
		KVHeads:        spec.KVHeads,
		HeadDim:        spec.HeadDim,
		KeyDim:         keyDim,
		ValueDim:       valDim,
		SlidingWindow:  spec.SlidingWindow,
		PrefLen:        prefLen,
		SufCap:         sufCap,
		MaxBatch:       maxBatch,
		KVHalf:         kvHalf,
		BandwidthGBps:  900.0,
	}
}

func CascadeDecoderConfigFromModel(cfg model.Config, mla *model.MLAConfig, prefLen, sufCap, maxBatch int, kvHalf bool) CascadeDecoderConfig {
	fullLayers := cfg.NumLayers
	isHybrid := cfg.IsQwen35Hybrid() || cfg.FullAttentionInterval > 0 || len(cfg.LayerTypes) > 0
	if isHybrid {
		fullLayers = 0
		for l := 0; l < cfg.NumLayers; l++ {
			if l < len(cfg.LayerTypes) && cfg.LayerTypes[l] == "full_attention" {
				fullLayers++
			}
		}
		if fullLayers == 0 && cfg.FullAttentionInterval > 0 {
			fullLayers = cfg.NumLayers / cfg.FullAttentionInterval
		}
		if fullLayers == 0 || fullLayers >= cfg.NumLayers {
			isHybrid = false
			fullLayers = cfg.NumLayers
		}
	}
	kvHeads := cfg.NumKVHeads
	keyDim := cfg.HeadDim
	valDim := cfg.HeadDim
	isMLA := false
	if mla != nil && mla.KVLatentDim > 0 {
		isMLA = true
		kvHeads = 1
		keyDim = mla.KVLatentDim + mla.RopeDim
		valDim = mla.KVLatentDim
	}
	window := cfg.LocalAttentionWindow
	for _, w := range cfg.Window {
		if w > 0 {
			window = w
			break
		}
	}
	return CascadeDecoderConfigFromSpec(CascadeModelSpec{
		Layers:         cfg.NumLayers,
		FullAttnLayers: fullLayers,
		Heads:          cfg.NumHeads,
		KVHeads:        kvHeads,
		HeadDim:        cfg.HeadDim,
		KeyDim:         keyDim,
		ValueDim:       valDim,
		SlidingWindow:  window,
		IsHybrid:       isHybrid,
		IsMLA:          isMLA,
	}, prefLen, sufCap, maxBatch, kvHalf)
}

func (c CascadeDecoderConfig) AttentionParams() compute.CascadeAttentionParams {
	return compute.CascadeAttentionParams{
		Arch:     c.Arch,
		Heads:    c.Heads,
		KVHeads:  c.KVHeads,
		HeadDim:  c.HeadDim,
		KeyDim:   c.KeyDim,
		ValueDim: c.ValueDim,
		Window:   c.SlidingWindow,
		PrefLen:  c.PrefLen,
		PrefCap:  c.PrefLen,
		SufCap:   c.SufCap,
		KVHalf:   c.KVHalf,
	}
}

func ComputeCascadeMemoryBudget(cfg CascadeDecoderConfig, batchSize int) CascadeMemoryBudget {
	elemBytes := int64(4)
	if cfg.KVHalf {
		elemBytes = 2
	}
	attnLayers := int64(cfg.FullAttnLayers)
	if attnLayers <= 0 {
		attnLayers = int64(cfg.Layers)
	}
	perTokBytes := int64(cfg.KVHeads) * int64(cfg.KeyDim+cfg.ValueDim) * elemBytes
	if cfg.Arch == compute.CascadeArchMLA {
		perTokBytes = int64(cfg.KeyDim) * elemBytes
	}

	c := int64(batchSize)
	p := int64(cfg.PrefLen)
	s := int64(cfg.SufCap)

	baseKV := c * (p + s) * attnLayers * perTokBytes
	sharedPref := p * attnLayers * perTokBytes
	privSuf := c * s * attnLayers * perTokBytes
	cascKV := sharedPref + privSuf

	reduction := 1.0
	if cascKV > 0 {
		reduction = float64(baseKV) / float64(cascKV)
	}

	bwBytesPerSec := cfg.BandwidthGBps * 1e9
	if bwBytesPerSec <= 0 {
		bwBytesPerSec = 900e9
	}
	weightBytes := cfg.WeightReadBytes
	if weightBytes <= 0 {
		weightBytes = 4 << 30
	}
	baseStepBytes := float64(weightBytes + baseKV)
	cascStepBytes := float64(weightBytes + cascKV)
	baseTokPerSec := float64(batchSize) * bwBytesPerSec / baseStepBytes
	cascTokPerSec := float64(batchSize) * bwBytesPerSec / cascStepBytes
	speedup := cascTokPerSec / baseTokPerSec

	return CascadeMemoryBudget{
		BatchSize:         batchSize,
		PrefLen:           cfg.PrefLen,
		SufCap:            cfg.SufCap,
		BaselineKVBytes:   baseKV,
		CascadeKVBytes:    cascKV,
		SharedPrefixBytes: sharedPref,
		PrivateSufBytes:   privSuf,
		VRAMReduction:     reduction,
		BaselineTokPerSec: baseTokPerSec,
		CascadeTokPerSec:  cascTokPerSec,
		Speedup:           speedup,
	}
}

func CascadeAttendLayer(cfg CascadeDecoderConfig, pool *compute.SharedPrefixPool, sufK, sufV, q, sinks, out []float32, positions []int) error {
	if !cfg.Enabled {
		return fmt.Errorf("cascade gqa: cascade decoder config is disabled")
	}
	params := cfg.AttentionParams()
	params.HasSink = len(sinks) > 0
	return compute.CascadeAttendBatchCPU(params, pool, sufK, sufV, q, sinks, out, positions)
}
