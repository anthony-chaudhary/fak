package model

import "github.com/anthony-chaudhary/fak/internal/compute"

func (c Config) ContextSizeConfig() compute.ContextSizeConfig {
	return c.ContextSizeConfigWithPrecision(compute.KVPrecisionF32)
}

func (c Config) ContextSizeConfigWithPrecision(prec compute.KVPrecision) compute.ContextSizeConfig {
	if c.IsDeepSeekV41() {
		prec = compute.KVPrecisionF32
	}
	kv := compute.KVConfig{
		NumLayers:  c.NumLayers,
		NumKVHeads: c.NumKVHeads,
		HeadDim:    c.HeadDim,
		RopeTheta:  c.RopeTheta,
		Precision:  prec,
	}
	var sessionState compute.MemoryPlan
	var compressedKV []compute.CompressedKVLayer
	if c.IsQwen35Hybrid() {
		if recurrentBytes, ok := recurrentGeometryBytes(c); ok {
			fullLayers := 0
			for l := 0; l < c.NumLayers; l++ {
				if !c.isLinearAttnLayer(l) {
					fullLayers++
				}
			}
			kv.NumLayers = fullLayers
			if recurrentBytes > 0 {
				sessionState = compute.MemoryPlan{{
					Class:  compute.MemoryKVCache,
					Bytes:  recurrentBytes,
					Detail: "qwen35-gdn-recurrent-conv-state",
					DType:  compute.F32.String(),
				}}
			}
		}
	}
	if HybridKVGroupsEnabled() {
		if shape, ok := c.v4FlashCompressedKVShape(); ok {
			compressedKV = make([]compute.CompressedKVLayer, shape.Layers)
			var inflightBytes int64
			for l, ratio := range shape.PerLayer.CompressRatio {
				compressedKV[l] = compute.CompressedKVLayer{
					WindowRows:    shape.PerLayer.Window[l],
					Ratio:         ratio,
					RowBytes:      int64(shape.KVLoraRank) * 4,
					IndexRowBytes: int64(shape.PerLayer.IndexHeadDim[l]) * 4,
				}
				rows := ratio - 1
				if ratio == 4 {
					rows = 2*ratio - 1 // overlapping compressor retains both groups
				}
				if ratio > 0 {
					inflightBytes += int64(rows) * int64(c.HiddenSize+c.HeadDim) * 4
				}
			}
			sessionState = append(sessionState, compute.MemoryDemand{
				Class: compute.MemoryKVCache, Bytes: inflightBytes,
				Detail: "deepseek-v4-compressor-inflight-rows", DType: compute.F32.String(),
			})
		}
		if c.IsDeepSeekV41() {
			if layers, inflight, ok := c.v41CompressedKVCharge(); ok {
				compressedKV = layers
				sessionState = append(sessionState, compute.MemoryDemand{
					Class: compute.MemoryKVCache, Bytes: inflight,
					Detail: "deepseek-v41-compressor-inflight-rows", DType: compute.F32.String(),
				})
			}
		}
		if p := c.KVCacheShape().PerLayer; p != nil && !c.hasKVCompressionSchedule() {
			kv.WindowPerLayer = p.Window
		}
	}
	return compute.ContextSizeConfig{
		KV:           kv,
		SessionState: sessionState,
		CompressedKV: compressedKV,
		Scratch: compute.TransformerScratchConfig{
			HiddenSize:       c.HiddenSize,
			IntermediateSize: c.ScratchFFNWidth(),
			VocabSize:        c.VocabSize,
			NumLayers:        c.NumLayers,
			NumHeads:         c.NumHeads,
			NumKVHeads:       c.NumKVHeads,
			HeadDim:          c.HeadDim,
			IncludeLogits:    true,
		},
		MaxContext: c.MaxPositionEmbeddings,
	}
}

func (c Config) v41CompressedKVCharge() ([]compute.CompressedKVLayer, int64, bool) {
	if !c.IsDeepSeekV41() || !v41PublishedDecoderSchedule(c) {
		return nil, 0, false
	}
	m := c.DeepSeekV41
	if m == nil || !v41EqualInts(m.KVSourceLayerIDs, v41PublishedKVSourceLayerIDs) ||
		!v41EqualInts(m.IndexSourceLayerIDs, v41PublishedIndexSourceLayerIDs) {
		return nil, 0, false
	}
	if c.HeadDim <= 0 || c.HiddenSize <= 0 || c.IndexHeadDim <= 0 {
		return nil, 0, false
	}
	rowBytes, indexBytes := int64(c.HeadDim)*4, int64(c.IndexHeadDim)*4
	kvSource := make(map[int]bool, len(v41PublishedKVSourceLayerIDs))
	for _, l := range v41PublishedKVSourceLayerIDs {
		kvSource[l] = true
	}
	indexOnly := make(map[int]bool, len(v41PublishedIndexSourceLayerIDs))
	for _, l := range v41PublishedIndexSourceLayerIDs {
		if !kvSource[l] {
			indexOnly[l] = true
		}
	}
	n := v41PublishedNumLayers
	layers := make([]compute.CompressedKVLayer, 0, n+len(indexOnly))
	var inflight int64
	for l := 0; l < n; l++ {
		ratio := c.CompressRatios[l]
		entry := compute.CompressedKVLayer{WindowRows: v41WindowSize, RowBytes: rowBytes}
		switch {
		case kvSource[l]:
			entry.Ratio = ratio
			entry.IndexRowBytes = indexBytes
		case indexOnly[l]:
			layers = append(layers, entry, compute.CompressedKVLayer{
				WindowRows:    1,
				Ratio:         ratio,
				IndexRowBytes: indexBytes,
			})
			if ratio > 1 {
				inflight += int64(ratio-1) * int64(c.HiddenSize+c.HeadDim) * 4
			}
			continue
		}
		if ratio > 1 {
			inflight += int64(ratio-1) * int64(c.HiddenSize+c.HeadDim) * 4
		}
		layers = append(layers, entry)
	}
	return layers, inflight, true
}
