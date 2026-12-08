package model

import (
	"fmt"
	"math"
	"strings"
)

func (c *Config) deriveConfigAxes(h configJSONHints) error {
	if err := c.deriveHeadAndLoopAxes(h); err != nil {
		return err
	}
	if c.HiddenActivation == "" {
		c.HiddenActivation = h.HiddenActivation
	}
	if c.HiddenAct == "" {
		c.HiddenAct = h.HiddenAct
	}
	family := c.archFamilyKey()

	c.deriveKVHeadAndRopeAxes(h, family)
	c.deriveBiasNormActivationAxes(h, family)
	if err := c.deriveBlockTopologyAxis(h, family); err != nil {
		return err
	}
	c.deriveGemmaAndQKNormAxes(h, family)
	c.deriveMoEAxes(h, family)
	c.deriveAltSpellingAxes(h)
	c.deriveLayerNormFamilyAxes(h, family)
	return nil
}

func (c *Config) deriveAltSpellingAxes(h configJSONHints) {
	if c.NumExpertsPerTok == 0 && h.NumExpertsPerTokAlt != nil {
		c.NumExpertsPerTok = *h.NumExpertsPerTokAlt
	}
	if c.NSharedExperts == 0 && h.NSharedExpertsAlt != nil {
		c.NSharedExperts = *h.NSharedExpertsAlt
	}
	if c.NGroup == 0 && h.NGroupAlt != nil {
		c.NGroup = *h.NGroupAlt
	}
	if h.NormTopKProb == nil && h.MoERenormalizeAlt != nil {
		c.NormTopKProb = *h.MoERenormalizeAlt
	}
	if c.ScoringFunc == "" && h.MoERouterActivationAlt != "" {
		c.ScoringFunc = h.MoERouterActivationAlt
	}
	if c.ImageTokenID == 0 && h.MediaPlaceholderTokenIDAlt != nil {
		c.ImageTokenID = *h.MediaPlaceholderTokenIDAlt
	}
}

func (c *Config) deriveHeadAndLoopAxes(h configJSONHints) error {
	if c.HeadDim == 0 && c.QKNopeHeadDim > 0 && c.QKRopeHeadDim > 0 {
		c.HeadDim = c.QKNopeHeadDim + c.QKRopeHeadDim
	}
	// Nanbeige4.2 explicitly fixes head_dim = 128 and must NOT derive hidden_size/num_heads (e.g. 3072/48=64).
	if !c.isNanbeige() && c.HeadDim == 0 && c.HiddenSize != 0 && c.NumHeads != 0 {
		c.HeadDim = c.HiddenSize / c.NumHeads
	}
	if c.NumLoops == 0 && h.LoopsAlt != nil {
		c.NumLoops = *h.LoopsAlt
	}
	if c.NumLoops == 0 && h.RecurrentLoopsAlt != nil {
		c.NumLoops = *h.RecurrentLoopsAlt
	}
	if c.isNanbeige() {
		return c.validateNanbeigeVariant(h)
	}
	return nil
}

func (c *Config) validateNanbeigeVariant(h configJSONHints) error {
	if c.NumLoops == 0 {
		c.NumLoops = 2
	}
	sharedCache := c.SharedCache || (h.SharedCache != nil && *h.SharedCache)
	if sharedCache {
		return &UnsupportedNanbeigeVariantError{
			Reason:      "shared_cache=true is not supported",
			NumLayers:   c.NumLayers,
			NumLoops:    c.NumLoops,
			HeadDim:     c.HeadDim,
			SharedCache: true,
		}
	}
	if h.LoopShareKV != nil && *h.LoopShareKV {
		return &UnsupportedNanbeigeVariantError{
			Reason:    "loop_share_kv=true is not supported",
			NumLayers: c.NumLayers,
			NumLoops:  c.NumLoops,
			HeadDim:   c.HeadDim,
		}
	}
	if h.SkipLoopFinalNorm != nil && *h.SkipLoopFinalNorm {
		return &UnsupportedNanbeigeVariantError{
			Reason:    "skip_loop_final_norm=true is not supported",
			NumLayers: c.NumLayers,
			NumLoops:  c.NumLoops,
			HeadDim:   c.HeadDim,
		}
	}
	if c.NumLayers != 22 {
		return &UnsupportedNanbeigeVariantError{
			Reason:      fmt.Sprintf("num_hidden_layers must be 22, got %d", c.NumLayers),
			NumLayers:   c.NumLayers,
			NumLoops:    c.NumLoops,
			HeadDim:     c.HeadDim,
			SharedCache: sharedCache,
		}
	}
	if c.NumLoops != 2 {
		return &UnsupportedNanbeigeVariantError{
			Reason:      fmt.Sprintf("num_loops must be 2, got %d", c.NumLoops),
			NumLayers:   c.NumLayers,
			NumLoops:    c.NumLoops,
			HeadDim:     c.HeadDim,
			SharedCache: sharedCache,
		}
	}
	if c.HeadDim != 128 {
		return &UnsupportedNanbeigeVariantError{
			Reason:      fmt.Sprintf("head_dim must be 128, got %d", c.HeadDim),
			NumLayers:   c.NumLayers,
			NumLoops:    c.NumLoops,
			HeadDim:     c.HeadDim,
			SharedCache: sharedCache,
		}
	}
	return nil
}

func (c *Config) deriveKVHeadAndRopeAxes(h configJSONHints, family string) {
	if c.RMSNormEps == 0 && h.LayerNormEps != nil {
		c.RMSNormEps = *h.LayerNormEps
	}
	if c.NumKVHeads == 0 {
		switch {
		case c.NumKVAttentionHeads > 0:
			c.NumKVHeads = c.NumKVAttentionHeads
		case h.MultiQuery != nil && *h.MultiQuery:
			c.NumKVHeads = 1
		case h.NumKVHeadsAlt != nil && *h.NumKVHeadsAlt > 0 && *h.NumKVHeadsAlt <= c.NumHeads:
			c.NumKVHeads = *h.NumKVHeadsAlt
		}
	}
	if c.NumKVHeads == 0 {
		c.NumKVHeads = c.NumHeads
	}
	if c.IntermediateSize == 0 && strings.Contains(family, "falcon") && c.HiddenSize > 0 {
		c.IntermediateSize = 4 * c.HiddenSize
	}
	c.promoteLongRope("linear")
	if c.promoteLongRope("llama3") {
		c.RopeLowFreqFactor = c.LongRope.LowFreqFactor
		c.RopeHighFreqFactor = c.LongRope.HighFreqFactor
	}
	if c.promoteLongRope("yarn") && c.RopeTheta == 0 {
		c.RopeTheta = c.LongRope.RopeTheta
	}
	if c.RopeScaling == "" {
		if rp, ok := c.RopeParameters["default"]; ok && (rp.kind() == "yarn" || rp.kind() == "linear") {
			c.RopeScaling = rp.kind()
			c.RopeFactor = rp.Factor
			c.RopeOrigContext = rp.OriginalMaxPositionEmbeddings
			if c.RopeTheta == 0 {
				c.RopeTheta = rp.RopeTheta
			}
		}
	}
	if c.PartialRotaryFactor == 0 {
		if rp, ok := c.RopeParameters["default"]; ok && rp.PartialRotaryFactor != 0 {
			c.PartialRotaryFactor = rp.PartialRotaryFactor
		}
	}
	if c.RopeTheta == 0 {
		if rp, ok := c.RopeParameters["default"]; ok && rp.RopeTheta != 0 {
			c.RopeTheta = rp.RopeTheta
		}
	}
}

func (c *Config) deriveBiasNormActivationAxes(h configJSONHints, family string) {
	if h.AttentionBias == nil && strings.Contains(family, "qwen2") {
		c.AttentionBias = true
	}
	if c.IsQwen35Hybrid() && h.NormGain1p == nil {
		c.NormGain1p = true
	}
	if h.UseQKNorm != nil && h.QKNorm == nil {
		c.QKNorm = *h.UseQKNorm
	}
	if act := strings.ToLower(c.activationName()); act == "gelu_pytorch_tanh" && h.ActGeluTanh == nil {
		c.ActGeluTanh = true
	} else if act == "gelu" && h.ActGeluErf == nil {
		c.ActGeluErf = true
	}
}

func (c *Config) deriveBlockTopologyAxis(h configJSONHints, family string) error {
	if h.BlockTopology != "" {
		topo, ok := parseBlockTopology(h.BlockTopology)
		if !ok {
			return fmt.Errorf("block_topology: unknown %q", h.BlockTopology)
		}
		c.BlockTopology = topo
		return nil
	}
	switch {
	case strings.Contains(family, "gemma2") || strings.Contains(family, "gemma3") || strings.Contains(family, "ergo"):
		c.BlockTopology = SandwichNorm
	case strings.Contains(family, "olmo2"):
		c.BlockTopology = PostNorm
	case strings.Contains(family, "gptneox") || strings.Contains(family, "cohere") || (strings.Contains(family, "falcon") && c.ParallelAttention):
		c.BlockTopology = ParallelResidual
	}
	return nil
}

func (c *Config) deriveGemmaAndQKNormAxes(h configJSONHints, family string) {
	if strings.Contains(family, "gemma") {
		if h.NormGain1p == nil {
			c.NormGain1p = true
		}
		if h.ActGeluTanh == nil {
			c.ActGeluTanh = true
		}
		if h.EmbedScale == nil && c.EmbedScale == 0 && c.HiddenSize > 0 {
			c.EmbedScale = math.Sqrt(float64(c.HiddenSize))
		}
	}
	c.deriveLayerAttentionAxes(family, h.SlidingWindow, h.UseSlidingWindow)
	if strings.Contains(family, "olmo2") || strings.Contains(family, "cohere2") || strings.Contains(family, "qwen3") || strings.Contains(family, "gemma3") || strings.Contains(family, "minimax") {
		if h.QKNorm == nil && h.UseQKNorm == nil {
			c.QKNorm = true
		}
	}
}

func (c *Config) deriveMoEAxes(h configJSONHints, family string) {
	if c.NumExperts == 0 && h.NumExpertsAlt != nil && *h.NumExpertsAlt > 0 {
		c.NumExperts = *h.NumExpertsAlt
	}
	if c.NumExperts == 0 && h.NumRoutedExpertsAlt != nil && *h.NumRoutedExpertsAlt > 0 {
		c.NumExperts = *h.NumRoutedExpertsAlt
	}
	if c.SharedIntermediateSize == 0 && h.SharedExpertIntermediateAlt != nil && *h.SharedExpertIntermediateAlt > 0 {
		c.SharedIntermediateSize = *h.SharedExpertIntermediateAlt
	}
	if c.FirstKDenseReplace == 0 && c.NumDenseBlocks > 0 {
		c.FirstKDenseReplace = c.NumDenseBlocks
	}
	if c.RoutedScalingFactor == 0 && c.MoERoutedScalingFactor != 0 {
		c.RoutedScalingFactor = c.MoERoutedScalingFactor
	}
	if strings.Contains(family, "mixtral") && c.NumExperts > 0 && h.NormTopKProb == nil {
		c.NormTopKProb = true
	}
	if (c.ModelType == "qwen3_5_moe" || c.ModelType == "qwen3_5_moe_text") && c.NumExperts > 0 && h.NormTopKProb == nil {
		// Qwen3.5-MoE always renormalizes selected router weights; published Ornith configs omit this field.
		c.NormTopKProb = true
	}
	if strings.Contains(family, "minimax") && h.NormGain1p == nil {
		c.NormGain1p = true
	}
	if strings.Contains(family, "minimax") && c.NumExperts > 0 {
		if !c.NormTopKProb {
			c.NormTopKProb = true
		}
		if c.NSharedExperts == 0 {
			c.NSharedExperts = 1
		}
	}
}

func (c *Config) deriveLayerNormFamilyAxes(h configJSONHints, family string) {
	if strings.Contains(family, "cohere") && h.LogitScale == nil && c.LogitScale == 0 {
		c.LogitScale = 0.0625
	}
	if strings.Contains(family, "cohere") && h.LayerNorm == nil {
		c.LayerNorm = true
	}
	if strings.Contains(family, "cohere") {
		c.QKNormPerHeadWeight = true
	}
	if strings.Contains(family, "gptneox") {
		if h.LayerNorm == nil {
			c.LayerNorm = true
		}
		if h.DenseMLP == nil {
			c.DenseMLP = true
		}
	}
	if strings.Contains(family, "falcon") {
		if h.LayerNorm == nil {
			c.LayerNorm = true
		}
		if h.DenseMLP == nil {
			c.DenseMLP = true
		}
	}
	if strings.Contains(family, "mpt") {
		if h.LayerNorm == nil {
			c.LayerNorm = true
		}
		if h.DenseMLP == nil {
			c.DenseMLP = true
		}
		if h.ActGeluErf == nil {
			c.ActGeluErf = true
		}
		if h.Alibi == nil {
			c.Alibi = true
		}
	}
	if strings.Contains(family, "stablelm") && h.LayerNorm == nil {
		c.LayerNorm = true
	}
}

func gemmaSlidingWindowPattern(family string) int {
	switch {
	case strings.Contains(family, "gemma3"):
		return 6
	case strings.Contains(family, "gemma2"):
		return 2
	}
	return 0
}

func familySlidingWindowPattern(family string) int {
	if pattern := gemmaSlidingWindowPattern(family); pattern > 0 {
		return pattern
	}
	if strings.Contains(family, "gptoss") {
		return 2
	}
	if strings.Contains(family, "ergo") {
		return 4
	}
	return 0
}

func (c *Config) deriveLayerAttentionAxes(family string, slidingWindow *int, useSlidingWindow *bool) {
	if c.NumLayers <= 0 {
		return
	}
	if defaultPattern := familySlidingWindowPattern(family); defaultPattern > 0 && len(c.LayerTypes) == 0 {
		pattern := c.SlidingWindowPattern
		if pattern == 0 && c.GlobalAttentionEveryNLayers > 0 {
			pattern = c.GlobalAttentionEveryNLayers
		}
		if pattern == 0 {
			pattern = defaultPattern
		}
		c.LayerTypes = make([]string, c.NumLayers)
		for l := range c.LayerTypes {
			if pattern > 0 && (l+1)%pattern == 0 {
				c.LayerTypes[l] = "full_attention"
			} else {
				c.LayerTypes[l] = "sliding_attention"
			}
		}
	}
	win := 0
	if slidingWindow != nil && *slidingWindow > 0 {
		win = *slidingWindow
	} else if c.LocalAttentionWindow > 0 {
		win = c.LocalAttentionWindow
	}
	if len(c.Window) == 0 && win > 0 && (useSlidingWindow == nil || *useSlidingWindow) {
		c.Window = make([]int, c.NumLayers)
		for l := range c.Window {
			if c.layerType(l) == "full_attention" {
				c.Window[l] = -1
			} else {
				c.Window[l] = win
			}
		}
	}
	if c.IsErgo() && len(c.LayerTypes) > 0 && len(c.RopeDimPerLayer) == 0 && c.HeadDim > 0 {
		// Ergo applies RoPE on sliding_attention layers and NoPE (0 rotary dims) on full_attention layers.
		c.RopeDimPerLayer = make([]int, c.NumLayers)
		for l := range c.RopeDimPerLayer {
			if c.layerType(l) == "sliding_attention" {
				c.RopeDimPerLayer[l] = c.HeadDim
			}
		}
	}
	if c.IsErgo() && len(c.LayerTypes) > 0 && len(c.NoPELayers) == 0 {
		c.NoPELayers = ErgoNoPELayers(c.LayerTypes)
	}
	if c.IsErgo() {
		c.QKNorm = true
	}
	if len(c.RopeThetaPerLayer) == 0 {
		c.deriveRopeThetaPerLayer(family)
	}
}

func (c *Config) deriveRopeThetaPerLayer(family string) {
	if c.NumLayers <= 0 || len(c.LayerTypes) == 0 {
		return
	}
	fullTheta := c.RopeTheta
	localTheta := c.RopeLocalBaseFreq
	if rp, ok := c.RopeParameters["full_attention"]; ok && rp.RopeTheta != 0 {
		fullTheta = rp.RopeTheta
	}
	if rp, ok := c.RopeParameters["sliding_attention"]; ok && rp.RopeTheta != 0 {
		localTheta = rp.RopeTheta
	}
	if c.IsErgo() {
		if localTheta == 0 {
			localTheta = c.RopeTheta
		}
		fullTheta = 0
	}
	if fullTheta == 0 && strings.Contains(family, "gemma3") {
		fullTheta = 1000000
	}
	if localTheta == 0 && strings.Contains(family, "gemma3") {
		localTheta = 10000
	}
	if fullTheta == 0 && localTheta == 0 {
		return
	}
	c.RopeThetaPerLayer = make([]float64, c.NumLayers)
	for l := range c.RopeThetaPerLayer {
		switch c.layerType(l) {
		case "sliding_attention":
			c.RopeThetaPerLayer[l] = localTheta
		case "full_attention":
			c.RopeThetaPerLayer[l] = fullTheta
		}
	}
}
