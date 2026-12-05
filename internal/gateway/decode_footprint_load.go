package gateway

type DecodeFootprintInputs struct {
	ExpectedOutputTokens int
	GeneratedTokens      int
	BlockTokens          int
	BlockBytes           int
	Scale                float64
}

func anticipatedRemainderBlocks(in DecodeFootprintInputs) int {
	if in.ExpectedOutputTokens <= 0 || in.GeneratedTokens < 0 || in.BlockTokens <= 0 {
		return 0
	}
	scale := in.Scale
	if scale <= 0 {
		return 0
	}
	if scale > 1 {
		scale = 1
	}
	remaining := in.ExpectedOutputTokens - in.GeneratedTokens
	if remaining <= 0 {
		return 0
	}
	rawBlocks := remaining / in.BlockTokens
	if remaining%in.BlockTokens != 0 {
		rawBlocks++
	}
	if scale >= 1 {
		return rawBlocks
	}
	scaled := int(float64(rawBlocks) * scale)
	if scaled < 0 {
		return 0
	}
	return scaled
}

func AnticipatedDecodeBlocks(in DecodeFootprintInputs) int {
	return anticipatedRemainderBlocks(in)
}

func AnticipatedDecodeBytes(in DecodeFootprintInputs) int {
	if in.BlockBytes <= 0 {
		return 0
	}
	blocks := anticipatedRemainderBlocks(in)
	if blocks > maxIntValue()/in.BlockBytes {
		return maxIntValue()
	}
	return blocks * in.BlockBytes
}

func EffectiveLoadWithDecodeFootprint(base int, in DecodeFootprintInputs) int {
	if base < 0 {
		base = 0
	}
	return saturatingNonnegativeAdd(base, AnticipatedDecodeBlocks(in))
}

func saturatingNonnegativeAdd(a, b int) int {
	if a < 0 {
		a = 0
	}
	if b < 0 {
		b = 0
	}
	if a > maxIntValue()-b {
		return maxIntValue()
	}
	return a + b
}

func maxIntValue() int { return int(^uint(0) >> 1) }
