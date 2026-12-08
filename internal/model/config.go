package model

import (
	"bytes"
	"encoding/json"
	"strings"
	"unicode/utf8"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type Config struct {
	GLM5Next    bool               `json:"-"`
	DeepSeekV41 *DeepSeekV41Config `json:"-"`
	// Qwen4Exp carries the Qwen3.8-Flash-Next GGUF axes with no generic field.
	Qwen4Exp *Qwen4ExpHParams `json:"-"`
	// EnableResidualHook gates the activation-space write seam. Its zero value is off.
	EnableResidualHook     bool
	residualHook           ResidualHook
	EnableV41HeadScaleLoan bool `json:"-"`

	HiddenSize        int     `json:"hidden_size"`
	NumLayers         int     `json:"num_hidden_layers"`
	NumLoops          int     `json:"num_loops"`
	NumHeads          int     `json:"num_attention_heads"`
	NumKVHeads        int     `json:"num_key_value_heads"`
	HeadDim           int     `json:"head_dim"`
	SharedCache       bool    `json:"shared_cache,omitempty"`
	IntermediateSize  int     `json:"intermediate_size"`
	VocabSize         int     `json:"vocab_size"`
	RMSNormEps        float64 `json:"rms_norm_eps"`
	RopeTheta         float64 `json:"rope_theta"`
	TieWordEmbeddings bool    `json:"tie_word_embeddings"`
	AttentionBias     bool    `json:"attention_bias"`
	ModelType         string  `json:"model_type"`
	// Name preserves the exact checkpoint identity when the source declares one.
	Name               string            `json:"-"`
	Architectures      []string          `json:"architectures,omitempty"`
	LayerTypes         []string          `json:"layer_types,omitempty"`
	HiddenAct          string            `json:"hidden_act,omitempty"`
	HiddenActivation   string            `json:"hidden_activation,omitempty"`
	TensorAliases      map[string]string `json:"tensor_aliases,omitempty"`
	QuantizationConfig json.RawMessage   `json:"quantization_config,omitempty"`

	ImageTokenID int `json:"image_token_id"`

	HasVision bool `json:"-"`

	EOSTokenID  int   `json:"-"`
	EOSTokenIDs []int `json:"-"`
	BOSTokenID  *int  `json:"-"`
	AddBOSToken *bool `json:"-"`
	// eosJSONDecoded preserves explicit zero/null across later JSON overlays.
	eosJSONDecoded bool

	RopeScaling        string  `json:"rope_scaling_type"`
	RopeFactor         float64 `json:"rope_scaling_factor"`
	RopeLowFreqFactor  float64 `json:"rope_scaling_low_freq_factor"`
	RopeHighFreqFactor float64 `json:"rope_scaling_high_freq_factor"`
	RopeOrigContext    int     `json:"rope_scaling_original_max_position_embeddings"`

	QKNorm    bool    `json:"qk_norm"`
	QKNormEps float64 `json:"qk_norm_eps"`

	QKNormPerHeadWeight bool `json:"qk_norm_per_head_weight"`

	NormGain1p bool `json:"norm_gain_1p"`

	LayerNorm bool `json:"layer_norm,omitempty"`

	ActGeluTanh bool `json:"act_gelu_tanh"`

	// ActGeluErf selects exact GELU (erf form) instead of SiLU. false (default) = SiLU.
	ActGeluErf bool `json:"act_gelu_erf,omitempty"`

	ActivationSituBeta       float64 `json:"activation_situ_beta,omitempty"`
	ActivationSituLinearBeta float64 `json:"activation_situ_linear_beta,omitempty"`

	AttnSoftcap  float64 `json:"attn_logit_softcapping"`
	LogitSoftcap float64 `json:"final_logit_softcapping"`

	EmbedScale float64 `json:"embed_scale"`

	LogitScale float64 `json:"logit_scale"`

	ParallelAttention bool `json:"parallel_attn,omitempty"`

	Alibi        bool    `json:"alibi,omitempty"`
	AlibiBiasMax float64 `json:"alibi_bias_max,omitempty"`

	QueryPreAttnScalar int `json:"query_pre_attn_scalar"`

	Window []int `json:"sliding_window_per_layer,omitempty"`

	SlidingWindowPattern int `json:"sliding_window_pattern,omitempty"`

	RopeThetaPerLayer []float64 `json:"rope_theta_per_layer,omitempty"`

	PartialRotaryFactor float64 `json:"partial_rotary_factor,omitempty"`

	MaxPositionEmbeddings int `json:"max_position_embeddings"`

	LongRope          *RopeScaling   `json:"rope_scaling"`
	RopeParameters    RopeParameters `json:"rope_parameters,omitempty"`
	RopeLocalBaseFreq float64        `json:"rope_local_base_freq,omitempty"`

	HeadDimPerLayer    []int  `json:"head_dim_per_layer,omitempty"`
	NumKVHeadsPerLayer []int  `json:"num_kv_heads_per_layer,omitempty"`
	RopeDimPerLayer    []int  `json:"rope_dim_per_layer,omitempty"`
	NoPELayers         []bool `json:"nope_layers,omitempty"`

	SuppressTokens []int `json:"suppress_tokens,omitempty"`

	NumExperts             int     `json:"num_local_experts"`
	NumExpertsPerTok       int     `json:"num_experts_per_tok"`
	NormTopKProb           bool    `json:"norm_topk_prob"`
	MoEIntermediateSize    int     `json:"moe_intermediate_size,omitempty"`
	RoutedExpertHiddenSize int     `json:"routed_expert_hidden_size,omitempty"`
	LatentMoEUseNorm       bool    `json:"latent_moe_use_norm,omitempty"`
	NSharedExperts         int     `json:"n_shared_experts,omitempty"`
	FirstKDenseReplace     int     `json:"first_k_dense_replace,omitempty"`
	MoELayerFreq           int     `json:"moe_layer_freq,omitempty"`
	NGroup                 int     `json:"n_group,omitempty"`
	TopKGroup              int     `json:"topk_group,omitempty"`
	RoutedScalingFactor    float64 `json:"routed_scaling_factor,omitempty"`
	ScoringFunc            string  `json:"scoring_func,omitempty"`
	TopKMethod             string  `json:"topk_method,omitempty"`

	// MoELayerSchedule retains MiniMax's per-layer moe_layer_freq array in normalized exports.
	MoELayerSchedule []int `json:"moe_layer_schedule,omitempty"`

	// Amazon Ergo (ErgoForCausalLM) 3:1 hybrid attention & ReLU^2 MoE axes.
	GlobalAttentionEveryNLayers int     `json:"global_attention_every_n_layers,omitempty"`
	LocalAttentionWindow        int     `json:"local_attention_window,omitempty"`
	FirstDenseIntermediateSize  int     `json:"first_dense_intermediate_size,omitempty"`
	NumDenseBlocks              int     `json:"num_dense_blocks,omitempty"`
	MoERoutingMethod            string  `json:"moe_routing_method,omitempty"`
	MoERoutedScalingFactor      float64 `json:"moe_routed_scaling_factor,omitempty"`
	MoEExpertOutputRMSNorm      bool    `json:"moe_expert_output_rms_norm,omitempty"`
	MoELoadBalanceStrategy      string  `json:"moe_load_balance_strategy,omitempty"`
	NumKVAttentionHeads         int     `json:"num_kv_attention_heads,omitempty"`

	MoELayout             string `json:"moe_layout,omitempty"`
	MoEWeightFormat       string `json:"moe_weight_format,omitempty"`
	MoEBlockScaleElements int    `json:"moe_block_scale_elements,omitempty"`
	MoEBlockScaleEncoding string `json:"moe_block_scale_encoding,omitempty"`

	NumNextNPredictLayers     int  `json:"num_nextn_predict_layers,omitempty"`
	MTPNumHiddenLayers        int  `json:"mtp_num_hidden_layers,omitempty"`
	MTPUseDedicatedEmbeddings bool `json:"mtp_use_dedicated_embeddings,omitempty"`

	LinearConvKernelDim   int  `json:"linear_conv_kernel_dim,omitempty"`
	LinearKeyHeadDim      int  `json:"linear_key_head_dim,omitempty"`
	LinearNumKeyHeads     int  `json:"linear_num_key_heads,omitempty"`
	LinearValueHeadDim    int  `json:"linear_value_head_dim,omitempty"`
	LinearNumValueHeads   int  `json:"linear_num_value_heads,omitempty"`
	AttnOutputGate        bool `json:"attn_output_gate,omitempty"`
	FullAttentionInterval int  `json:"full_attention_interval,omitempty"`

	QLoraRank        int      `json:"q_lora_rank,omitempty"`
	KVLoraRank       int      `json:"kv_lora_rank,omitempty"`
	QKNopeHeadDim    int      `json:"qk_nope_head_dim,omitempty"`
	QKRopeHeadDim    int      `json:"qk_rope_head_dim,omitempty"`
	VHeadDim         int      `json:"v_head_dim,omitempty"`
	MLAUseNope       bool     `json:"mla_use_nope,omitempty"`
	MLAUseOutputGate bool     `json:"mla_use_output_gate,omitempty"`
	AttnResBlockSize int      `json:"attn_res_block_size,omitempty"`
	IndexNHeads      int      `json:"index_n_heads,omitempty"`
	IndexHeadDim     int      `json:"index_head_dim,omitempty"`
	IndexTopK        int      `json:"index_topk,omitempty"`
	IndexerTypes     []string `json:"indexer_types,omitempty"`

	IndexKNormType      string `json:"index_k_norm_type,omitempty"`
	IndexSkipTopkOffset int    `json:"index_skip_topk_offset,omitempty"`
	IndexTopkFreq       int    `json:"index_topk_freq,omitempty"`

	IndexKpool                 int  `json:"index_kpool,omitempty"`
	IndexKpoolAlwaysSelectTail bool `json:"index_kpool_always_select_tail,omitempty"`

	LinearGateLowerBound float64 `json:"linear_gate_lower_bound,omitempty"`

	LinearUseFullRankGate bool `json:"linear_use_full_rank_gate,omitempty"`

	CompressRatios    []int   `json:"compress_ratios,omitempty"`
	HCMult            int     `json:"hc_mult,omitempty"`
	HCEps             float64 `json:"hc_eps,omitempty"`
	HCSinkhornIters   int     `json:"hc_sinkhorn_iters,omitempty"`
	OGroups           int     `json:"o_groups,omitempty"`
	OLoraRank         int     `json:"o_lora_rank,omitempty"`
	CompressRopeTheta float64 `json:"compress_rope_theta,omitempty"`

	CSACompressionRate int `json:"csa_compression_rate,omitempty"`
	HCACompressionRate int `json:"hca_compression_rate,omitempty"`

	IndexBlockSize   int `json:"index_block_size,omitempty"`
	IndexTopKBlocks  int `json:"index_topk_blocks,omitempty"`
	IndexLocalBlocks int `json:"index_local_blocks,omitempty"`

	UseMSA2              bool `json:"use_msa2,omitempty"`
	SharedKV             bool `json:"shared_kv,omitempty"`
	RotaryFreeValue      bool `json:"rotary_free_value,omitempty"`
	IndexInitBlocks      int  `json:"index_init_blocks,omitempty"`
	IndexCompressFactor  int  `json:"index_compress_factor,omitempty"`
	IndexLookaheadLayers int  `json:"index_lookahead_layers,omitempty"`

	SwigluAlpha            float64 `json:"swiglu_alpha,omitempty"`
	SwigluLimit            float64 `json:"swiglu_limit,omitempty"`
	ExpertDtype            string  `json:"expert_dtype,omitempty"`
	SharedIntermediateSize int     `json:"shared_intermediate_size,omitempty"`

	DenseIntermediateSize int `json:"dense_intermediate_size,omitempty"`

	DenseMLP bool `json:"dense_mlp,omitempty"`

	BlockTopology BlockTopology `json:"-"`
}

type RopeScaling struct {
	Type                          string    `json:"type"`
	RopeType                      string    `json:"rope_type"`
	Factor                        float64   `json:"factor"`
	AttentionFactor               float64   `json:"attention_factor"`
	LowFreqFactor                 float64   `json:"low_freq_factor"`
	HighFreqFactor                float64   `json:"high_freq_factor"`
	RopeTheta                     float64   `json:"rope_theta"`
	PartialRotaryFactor           float64   `json:"partial_rotary_factor"`
	BetaFast                      float64   `json:"beta_fast"`
	BetaSlow                      float64   `json:"beta_slow"`
	MScale                        float64   `json:"mscale"`
	MScaleAllDim                  float64   `json:"mscale_all_dim"`
	Truncate                      *bool     `json:"truncate"`
	ShortFactor                   []float64 `json:"short_factor"`
	LongFactor                    []float64 `json:"long_factor"`
	OriginalMaxPositionEmbeddings int       `json:"original_max_position_embeddings"`
}

type RopeParameters map[string]RopeScaling

func (rp *RopeParameters) UnmarshalJSON(b []byte) error {
	if len(b) == 0 || string(b) == "null" {
		return nil
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(b, &raw); err != nil {
		return err
	}
	out := make(RopeParameters)
	flat := false
	for k, v := range raw {
		var r RopeScaling
		if err := json.Unmarshal(v, &r); err != nil {
			flat = true
			break
		}
		out[k] = r
	}
	if flat {
		var r RopeScaling
		if err := json.Unmarshal(b, &r); err != nil {
			return err
		}
		out["default"] = r
	}
	*rp = out
	return nil
}

func (r *RopeScaling) kind() string {
	if r == nil {
		return ""
	}
	if r.Type != "" {
		return r.Type
	}
	return r.RopeType
}

type eosToken struct {
	ids     []int
	present bool
}

func (e *eosToken) UnmarshalJSON(b []byte) error {
	e.present = true
	if len(b) == 0 || string(b) == "null" {
		return nil
	}
	if b[0] == '[' {
		return json.Unmarshal(b, &e.ids)
	}
	var one int
	if err := json.Unmarshal(b, &one); err != nil {
		return err
	}
	e.ids = []int{one}
	return nil
}

type configAlias Config

type configJSONHints struct {
	BlockTopology               string   `json:"block_topology"`
	AttentionBias               *bool    `json:"attention_bias"`
	UseQKNorm                   *bool    `json:"use_qk_norm"`
	QKNorm                      *bool    `json:"qk_norm"`
	NormGain1p                  *bool    `json:"norm_gain_1p"`
	LayerNorm                   *bool    `json:"layer_norm"`
	ActGeluTanh                 *bool    `json:"act_gelu_tanh"`
	ActGeluErf                  *bool    `json:"act_gelu_erf"`
	DenseMLP                    *bool    `json:"dense_mlp"`
	EmbedScale                  *float64 `json:"embed_scale"`
	LogitScale                  *float64 `json:"logit_scale"`
	ParallelAttention           *bool    `json:"parallel_attn"`
	LayerNormEps                *float64 `json:"layer_norm_epsilon"`
	MultiQuery                  *bool    `json:"multi_query"`
	NumKVHeadsAlt               *int     `json:"num_kv_heads"`
	NormTopKProb                *bool    `json:"norm_topk_prob"`
	NumExpertsAlt               *int     `json:"num_experts"`
	NumRoutedExpertsAlt         *int     `json:"n_routed_experts"`
	SharedExpertIntermediateAlt *int     `json:"shared_expert_intermediate_size"`
	NumExpertsPerTokAlt         *int     `json:"num_experts_per_token"`
	NSharedExpertsAlt           *int     `json:"num_shared_experts"`
	NGroupAlt                   *int     `json:"num_expert_group"`
	MoERenormalizeAlt           *bool    `json:"moe_renormalize"`
	MoERouterActivationAlt      string   `json:"moe_router_activation_func"`
	MediaPlaceholderTokenIDAlt  *int     `json:"media_placeholder_token_id"`
	Alibi                       *bool    `json:"alibi"`
	SlidingWindow               *int     `json:"sliding_window"`
	UseSlidingWindow            *bool    `json:"use_sliding_window"`
	Window                      []int    `json:"sliding_window_per_layer"`
	HiddenAct                   string   `json:"hidden_act"`
	HiddenActivation            string   `json:"hidden_activation"`

	// Nanbeige hints / alternative loop field names & variant flags.
	LoopsAlt          *int  `json:"loops"`
	RecurrentLoopsAlt *int  `json:"recurrent_loops"`
	SharedCache       *bool `json:"shared_cache"`
	LoopShareKV       *bool `json:"loop_share_kv"`
	SkipLoopFinalNorm *bool `json:"skip_loop_final_norm"`
}

type glm5LinearAttnConfigJSON struct {
	NumHeads            int     `json:"num_heads"`
	HeadDim             int     `json:"head_dim"`
	ShortConvKernelSize int     `json:"short_conv_kernel_size"`
	GateLowerBound      float64 `json:"gate_lower_bound"`
	KDALayers           []int   `json:"kda_layers"`
	FullAttnLayers      []int   `json:"full_attn_layers"`
	UseFullRankGate     bool    `json:"use_full_rank_gate"`
}

type kimiK31DSAConfigJSON struct {
	DsaLayers           []int  `json:"dsa_layers"`
	FullAttnLayers      []int  `json:"full_attn_layers"`
	IndexNHeads         int    `json:"index_num_heads"`
	IndexHeadDim        int    `json:"index_head_dim"`
	IndexTopK           int    `json:"index_topk"`
	IndexKNormType      string `json:"index_k_norm_type"`
	IndexSkipTopkOffset int    `json:"index_skip_topk_offset"`
	IndexTopkFreq       int    `json:"index_topk_freq"`
}

func (c *Config) UnmarshalJSON(b []byte) error {
	eosInitiallyUnset := !c.eosJSONDecoded && c.EOSTokenID == 0 && len(c.EOSTokenIDs) == 0
	c.GLM5Next = isExactGLM5NextConfig(b)
	c.DeepSeekV41 = nil
	aux := struct {
		*configAlias
		EOS          eosToken        `json:"eos_token_id"`
		MoELayerFreq json.RawMessage `json:"moe_layer_freq"`
	}{configAlias: (*configAlias)(c)}
	var probe struct {
		TextConfig   json.RawMessage `json:"text_config"`
		VisionConfig json.RawMessage `json:"vision_config"`
	}
	_ = json.Unmarshal(b, &probe)
	c.HasVision = len(probe.VisionConfig) > 0 && string(probe.VisionConfig) != "null"
	lm := b
	if len(probe.TextConfig) > 0 && string(probe.TextConfig) != "null" {
		if err := json.Unmarshal(probe.TextConfig, &aux); err != nil {
			return err
		}
		lm = probe.TextConfig
	}
	if err := json.Unmarshal(b, &aux); err != nil {
		return err
	}
	var hints configJSONHints
	if err := json.Unmarshal(lm, &hints); err != nil {
		return err
	}
	if len(probe.TextConfig) > 0 && string(probe.TextConfig) != "null" {
		var wrapperHints configJSONHints
		if err := json.Unmarshal(b, &wrapperHints); err != nil {
			return err
		}
		if wrapperHints.NormTopKProb != nil {
			hints.NormTopKProb = wrapperHints.NormTopKProb
		}
		if wrapperHints.SharedCache != nil {
			hints.SharedCache = wrapperHints.SharedCache
		}
		if wrapperHints.LoopsAlt != nil {
			hints.LoopsAlt = wrapperHints.LoopsAlt
		}
		if wrapperHints.RecurrentLoopsAlt != nil {
			hints.RecurrentLoopsAlt = wrapperHints.RecurrentLoopsAlt
		}
		if wrapperHints.MediaPlaceholderTokenIDAlt != nil {
			hints.MediaPlaceholderTokenIDAlt = wrapperHints.MediaPlaceholderTokenIDAlt
		}
	}
	c.EOSTokenIDs = aux.EOS.ids
	var linearWrap struct {
		LinearAttnConfig *glm5LinearAttnConfigJSON `json:"linear_attn_config"`
	}
	if err := json.Unmarshal(lm, &linearWrap); err == nil && linearWrap.LinearAttnConfig != nil {
		lc := linearWrap.LinearAttnConfig
		if c.LinearNumKeyHeads == 0 {
			c.LinearNumKeyHeads = lc.NumHeads
		}
		if c.LinearNumValueHeads == 0 {
			c.LinearNumValueHeads = lc.NumHeads
		}
		if c.LinearKeyHeadDim == 0 {
			c.LinearKeyHeadDim = lc.HeadDim
		}
		if c.LinearValueHeadDim == 0 {
			c.LinearValueHeadDim = lc.HeadDim
		}
		if c.LinearConvKernelDim == 0 {
			c.LinearConvKernelDim = lc.ShortConvKernelSize
		}
		if c.LinearGateLowerBound == 0 {
			c.LinearGateLowerBound = lc.GateLowerBound
		}
		if lc.UseFullRankGate {
			c.LinearUseFullRankGate = true
		}
	}
	var dsaWrap struct {
		DSAConfig *kimiK31DSAConfigJSON `json:"dsa_config"`
	}
	if err := json.Unmarshal(lm, &dsaWrap); err == nil && dsaWrap.DSAConfig != nil {
		dc := dsaWrap.DSAConfig
		if c.IndexNHeads == 0 {
			c.IndexNHeads = dc.IndexNHeads
		}
		if c.IndexHeadDim == 0 {
			c.IndexHeadDim = dc.IndexHeadDim
		}
		if c.IndexTopK == 0 {
			c.IndexTopK = dc.IndexTopK
		}
		if c.IndexKNormType == "" {
			c.IndexKNormType = dc.IndexKNormType
		}
		if c.IndexSkipTopkOffset == 0 {
			c.IndexSkipTopkOffset = dc.IndexSkipTopkOffset
		}
		if c.IndexTopkFreq == 0 {
			c.IndexTopkFreq = dc.IndexTopkFreq
		}
	}
	var kdaList, dsaList, fullList []int
	if lc := linearWrap.LinearAttnConfig; lc != nil {
		kdaList = lc.KDALayers
		fullList = lc.FullAttnLayers
	}
	if dc := dsaWrap.DSAConfig; dc != nil {
		dsaList = dc.DsaLayers
		if len(fullList) == 0 {
			fullList = dc.FullAttnLayers
		}
	}
	c.normalizeKimiK31LayerTypes(kdaList, dsaList, fullList)
	if !aux.EOS.present && eosInitiallyUnset {
		c.EOSTokenID = -1
	} else if len(c.EOSTokenIDs) > 0 {
		c.EOSTokenID = c.EOSTokenIDs[0]
	}
	if err := c.deriveConfigAxes(hints); err != nil {
		return err
	}
	if err := c.decodeMiniMaxConfig(b, lm, aux.MoELayerFreq); err != nil {
		return err
	}
	metadata, err := parseDeepSeekV41Metadata(b, lm, *c)
	if err != nil {
		return err
	}
	c.DeepSeekV41 = metadata
	c.eosJSONDecoded = true
	return nil
}

func (c *Config) normalizeKimiK31LayerTypes(kda, dsa, fullAttn []int) {
	if len(c.LayerTypes) != 0 || c.NumLayers <= 0 || c.GLM5Next {
		return
	}
	if len(kda) == 0 && len(dsa) == 0 && len(fullAttn) == 0 {
		return
	}
	member := func(list []int, l int) bool {
		for _, v := range list {
			if v == l {
				return true
			}
		}
		return false
	}
	tokens := make([]string, c.NumLayers)
	for l := 1; l <= c.NumLayers; l++ {
		switch {
		case member(dsa, l):
			tokens[l-1] = KimiK31LayerTypeDSA
		case member(kda, l):
			tokens[l-1] = KimiK31LayerTypeKDA
		case member(fullAttn, l):
			tokens[l-1] = "full_attention"
		}
	}
	c.LayerTypes = tokens
}

func (c *Config) promoteLongRope(kind string) bool {
	if c.RopeScaling != "" || c.LongRope == nil || c.LongRope.kind() != kind {
		return false
	}
	c.RopeScaling = kind
	c.RopeFactor = c.LongRope.Factor
	c.RopeOrigContext = c.LongRope.OriginalMaxPositionEmbeddings
	return true
}

func (c Config) layerType(layer int) string {
	if layer < 0 || layer >= len(c.LayerTypes) {
		return ""
	}
	return c.LayerTypes[layer]
}

func (c Config) activationName() string {
	if c.HiddenActivation != "" {
		return c.HiddenActivation
	}
	return c.HiddenAct
}

func (c Config) archFamilyKey() string {
	var buf [128]byte
	if key, ok := c.appendArchFamilyKey(buf[:0]); ok {
		return string(key)
	}
	return c.archFamilyKeyUnicode()
}

func (c Config) archFamilyHas(sub string) bool {
	var buf [128]byte
	key, ok := c.appendArchFamilyKey(buf[:0])
	if !ok {
		return strings.Contains(c.archFamilyKeyUnicode(), sub)
	}
	return bytes.Contains(key, []byte(sub))
}

func (c Config) appendArchFamilyKey(dst []byte) ([]byte, bool) {
	add := func(s string) bool {
		for i := 0; i < len(s); i++ {
			ch := s[i]
			switch {
			case ch >= utf8.RuneSelf:
				return false
			case ch == '_' || ch == '-' || ch == ' ':
			case 'A' <= ch && ch <= 'Z':
				dst = append(dst, ch+('a'-'A'))
			default:
				dst = append(dst, ch)
			}
		}
		return true
	}
	if !add(c.ModelType) {
		return nil, false
	}
	for _, arch := range c.Architectures {
		if !add(arch) {
			return nil, false
		}
	}
	return dst, true
}

var archFamilyKeyStrip = strings.NewReplacer("_", "", "-", "", " ", "")

func (c Config) archFamilyKeyUnicode() string {
	var b strings.Builder
	b.WriteString(c.ModelType)
	for _, arch := range c.Architectures {
		b.WriteByte(' ')
		b.WriteString(arch)
	}
	return archFamilyKeyStrip.Replace(strings.ToLower(b.String()))
}

func (c Config) isGPTNeoX() bool {
	return c.archFamilyHas("gptneox")
}

func (c Config) isGPTOSS() bool {
	return c.archFamilyHas("gptoss")
}

func (c Config) IsNanbeige() bool {
	return strings.EqualFold(c.ModelType, "nanbeige") || c.archFamilyHas("nanbeige")
}

func (c Config) isNanbeige() bool {
	return c.IsNanbeige()
}

func (c Config) IsErgo() bool {
	if strings.EqualFold(c.ModelType, "ergo") {
		return true
	}
	for _, arch := range c.Architectures {
		if strings.EqualFold(arch, "ErgoForCausalLM") {
			return true
		}
	}
	return false
}

type UnsupportedNanbeigeVariantError struct {
	Reason      string
	NumLayers   int
	NumLoops    int
	HeadDim     int
	SharedCache bool
}

func (e *UnsupportedNanbeigeVariantError) Error() string {
	if e.Reason != "" {
		return "model: unsupported nanbeige variant: " + e.Reason
	}
	return "model: unsupported nanbeige variant"
}

func (c Config) isGLM() bool {
	return c.archFamilyHas("glm")
}

func (c Config) isGLMMoeDsa() bool {
	return c.isGLM() && c.archFamilyHas("dsa")
}

func (c Config) NumMTPLayers() int {
	if c.MTPNumHiddenLayers > 0 {
		return c.MTPNumHiddenLayers
	}
	if c.NumNextNPredictLayers > 0 {
		return c.NumNextNPredictLayers
	}
	return 0
}

func (c Config) HasMTPHead() bool {
	return c.NumMTPLayers() > 0
}

func (c Config) SelfSpeculationSubstrateReady() bool {
	return c.HasMTPHead() && RetainMTP
}

func (c Config) usesMLAMoELayout() bool {
	return c.isGLMMoeDsa() || c.ModelType == "deepseek2"
}

func (c Config) InKernelBackendPrefixReuseSupported() bool {
	return c.isGLMMoeDsa() || c.IsQwen35Hybrid() || c.isDenseAttentionOnly()
}

func (c Config) isDenseAttentionOnly() bool {
	if c.IsDeepSeekV41() || c.isGemma4() || c.GLM5Next || c.IsKimiK31() || c.IsQwen35Hybrid() ||
		c.IsInkling2Loop() || c.IsQwen4Exp() || c.isMiniMax() || c.usesMLAMoELayout() {
		return false
	}
	if c.LinearNumKeyHeads > 0 || c.LinearNumValueHeads > 0 ||
		c.LinearKeyHeadDim > 0 || c.LinearValueHeadDim > 0 || c.LinearConvKernelDim > 0 {
		return false
	}
	for _, lt := range c.LayerTypes {
		if lt != "full_attention" && lt != "sliding_attention" {
			return false
		}
	}
	return true
}

func (c Config) InKernelBackendPrefixReuseSupportedFor(be compute.Backend) bool {
	if be == nil {
		return false
	}
	if c.IsDeepSeekV41() {
		return v41QualifiedBackend(be.Name())
	}
	return c.InKernelBackendPrefixReuseSupported()
}

func (c Config) HostCompletePrefixSnapshotSupported() bool {
	if c.isGemma4() {
		return false
	}
	return true
}

func (c Config) isMiniMax() bool {
	return c.archFamilyHas("minimax")
}

func (c Config) isMiniMaxSparseAttn() bool {
	if !c.isMiniMax() {
		return false
	}
	if c.archFamilyHas("m3") {
		return true
	}
	for _, t := range c.LayerTypes {
		if t == "minimax_m3_sparse" {
			return true
		}
	}
	return false
}

func (c Config) isMSALayer(l int) bool {
	return c.isMiniMax() && c.layerType(l) == "minimax_m3_sparse"
}

func (c Config) isMiniMaxM4() bool {
	if !c.isMiniMax() {
		return false
	}
	if c.archFamilyHas("m4") || c.UseMSA2 {
		return true
	}
	for _, t := range c.LayerTypes {
		if t == "minimax_m4_msa2" {
			return true
		}
	}
	return false
}

func (c Config) msa2ValueDim() int {
	if c.RotaryFreeValue || c.isMiniMaxM4() {
		if v := c.HeadDim - c.rotaryDim(); v > 0 {
			return v
		}
	}
	if c.VHeadDim > 0 {
		return c.VHeadDim
	}
	return c.HeadDim
}

func (c Config) msa2CompressFactor() int {
	if c.IndexCompressFactor > 0 {
		return c.IndexCompressFactor
	}
	if c.isMiniMaxM4() {
		return 4
	}
	return 1
}

func (c Config) msa2LookaheadLayers() int {
	if c.IndexLookaheadLayers > 0 {
		return c.IndexLookaheadLayers
	}
	if c.isMiniMaxM4() {
		return 2
	}
	return 0
}

func (c Config) IsKimiK31() bool {
	return c.archFamilyHas("kimik31")
}

func parseBlockTopology(s string) (BlockTopology, bool) {
	key := strings.NewReplacer("_", "", "-", "", " ", "").Replace(strings.ToLower(s))
	switch key {
	case "", "pre", "prenorm":
		return PreNorm, true
	case "post", "postnorm":
		return PostNorm, true
	case "sandwich", "sandwichnorm":
		return SandwichNorm, true
	case "parallel", "parallelresidual":
		return ParallelResidual, true
	default:
		return PreNorm, false
	}
}

func (c Config) IsEOS(id int) bool {
	if len(c.EOSTokenIDs) == 0 {
		return id == c.EOSTokenID
	}
	for _, eos := range c.EOSTokenIDs {
		if id == eos {
			return true
		}
	}
	return false
}

// isLongrope reports whether this config drives the Phi longrope RoPE variant.
func (c Config) isLongrope() bool { return c.LongRope != nil && c.LongRope.kind() == "longrope" }

func (c Config) IsMoE() bool { return c.NumExperts > 0 }

func (c Config) V4CompressionRates() (csa, hca int, ok bool) {
	if c.CSACompressionRate <= 1 || c.HCACompressionRate <= c.CSACompressionRate {
		return c.CSACompressionRate, c.HCACompressionRate, false
	}
	return c.CSACompressionRate, c.HCACompressionRate, true
}

func (c Config) GroupSize() int { return c.NumHeads / c.NumKVHeads }

func (c Config) windowForLayer(l int) int {
	if l < 0 || l >= len(c.Window) {
		return -1
	}
	return c.Window[l]
}

func (c Config) hasLayerSpecificRopeTheta() bool {
	for l := 0; l < c.NumLayers && l < len(c.RopeThetaPerLayer); l++ {
		if c.RopeThetaPerLayer[l] != 0 && c.RopeThetaPerLayer[l] != c.RopeTheta {
			return true
		}
	}
	return false
}
