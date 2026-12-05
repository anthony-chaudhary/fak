package ctxmmu

type ModelShape struct {
	// AttentionHeadCount is the number of attention heads the served model uses.
	AttentionHeadCount int

	// SlidingWindowSize is the sliding-window size recorded on attention masks.
	SlidingWindowSize int

	// RoPEBaseFrequency is the RoPE base frequency of the served model.
	RoPEBaseFrequency float64

	// MTPDraftDepth is the speculative multi-token-prediction draft depth.
	MTPDraftDepth int

	// DeltaNet* fields describe the hybrid linear-attention (Gated-DeltaNet) stack.
	DeltaNetLayers     int
	DeltaNetValueHeads int
	DeltaNetKeyHeadDim int
	DeltaNetValHeadDim int
	DeltaNetConvKernel int
}

var DefaultModelShape = ModelShape{
	AttentionHeadCount: 32,
	SlidingWindowSize:  4096,
	RoPEBaseFrequency:  1000000.0,
	MTPDraftDepth:      4,
	DeltaNetLayers:     DefaultDeltaNetLayers,
	DeltaNetValueHeads: DefaultDeltaNetValueHeads,
	DeltaNetKeyHeadDim: DefaultDeltaNetKeyHeadDim,
	DeltaNetValHeadDim: DefaultDeltaNetValHeadDim,
	DeltaNetConvKernel: DefaultDeltaNetConvKernel,
}

func (s ModelShape) normalized() ModelShape {
	d := DefaultModelShape
	if s.AttentionHeadCount <= 0 {
		s.AttentionHeadCount = d.AttentionHeadCount
	}
	if s.SlidingWindowSize <= 0 {
		s.SlidingWindowSize = d.SlidingWindowSize
	}
	if s.RoPEBaseFrequency <= 0 {
		s.RoPEBaseFrequency = d.RoPEBaseFrequency
	}
	if s.MTPDraftDepth <= 0 {
		s.MTPDraftDepth = d.MTPDraftDepth
	}
	if s.DeltaNetLayers <= 0 {
		s.DeltaNetLayers = d.DeltaNetLayers
	}
	if s.DeltaNetValueHeads <= 0 {
		s.DeltaNetValueHeads = d.DeltaNetValueHeads
	}
	if s.DeltaNetKeyHeadDim <= 0 {
		s.DeltaNetKeyHeadDim = d.DeltaNetKeyHeadDim
	}
	if s.DeltaNetValHeadDim <= 0 {
		s.DeltaNetValHeadDim = d.DeltaNetValHeadDim
	}
	if s.DeltaNetConvKernel <= 0 {
		s.DeltaNetConvKernel = d.DeltaNetConvKernel
	}
	return s
}
