// SPDX-License-Identifier: Apache-2.0
// DFly2 configuration and checkpoint compatibility helpers for sparse target models.

package model

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
)

const dfly2DefaultBlockSize = 16

// DFly2RopeParameters captures nested RoPE settings used by Hy4-flash configs.
type DFly2RopeParameters struct {
	RopeTheta        *float64 `json:"rope_theta,omitempty"`
	RopeType         string   `json:"rope_type,omitempty"`
	MRopeSection     []int    `json:"mrope_section,omitempty"`
	MRopeInterleaved bool     `json:"mrope_interleaved,omitempty"`
}

// DFly2LayerInts represents an AngelSpec config field that may be encoded in
// JSON as null, a single integer (broadcast to all draft layers), or a list of
// nullable integers (one per draft layer).
type DFly2LayerInts struct {
	Single *int
	List   []*int
	IsList bool
}

// UnmarshalJSON decodes null, a scalar int, or a JSON array of nullable ints.
func (d *DFly2LayerInts) UnmarshalJSON(data []byte) error {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		*d = DFly2LayerInts{}
		return nil
	}
	if trimmed[0] == '[' {
		var list []*int
		if err := json.Unmarshal(trimmed, &list); err != nil {
			return err
		}
		*d = DFly2LayerInts{List: list, IsList: true}
		return nil
	}
	var single int
	if err := json.Unmarshal(trimmed, &single); err != nil {
		return err
	}
	*d = DFly2LayerInts{Single: &single}
	return nil
}

// Resolve expands the scalar or list setting to one entry per draft layer.
func (d *DFly2LayerInts) Resolve(numDraftLayers int) []*int {
	if d == nil || (!d.IsList && d.Single == nil) {
		return nil
	}
	if d.IsList {
		out := make([]*int, len(d.List))
		for i, v := range d.List {
			if v != nil {
				cp := *v
				out[i] = &cp
			}
		}
		return out
	}
	out := make([]*int, numDraftLayers)
	for i := range out {
		cp := *d.Single
		out[i] = &cp
	}
	return out
}

// DFly2Config holds the parsed DFly2 draft model configuration for DS-V4.1-Flash,
// GLM-5.3-Flash, and Hy4-flash checkpoints.
type DFly2Config struct {
	Architectures         []string `json:"architectures,omitempty"`
	ModelType             string   `json:"model_type"`
	ModelArch             string   `json:"model_arch"`
	LayerArch             string   `json:"layer_arch"`
	AttentionType         string   `json:"attention_type"`
	HiddenSize            int      `json:"hidden_size"`
	IntermediateSize      int      `json:"intermediate_size,omitempty"`
	NumHiddenLayers       int      `json:"num_hidden_layers"`
	NumAttentionHeads     int      `json:"num_attention_heads"`
	NumKeyValueHeads      int      `json:"num_key_value_heads,omitempty"`
	HeadDim               int      `json:"head_dim,omitempty"`
	VocabSize             int      `json:"vocab_size"`
	RMSNormEps            float64  `json:"rms_norm_eps"`
	MaxPositionEmbeddings int      `json:"max_position_embeddings"`
	TieWordEmbeddings     bool     `json:"tie_word_embeddings"`
	HiddenAct             string   `json:"hidden_act,omitempty"`

	// RoPE configuration.
	RopeTheta      *float64             `json:"rope_theta,omitempty"`
	RopeFactor     float64              `json:"rope_factor,omitempty"`
	OriginalSeqLen int                  `json:"original_seq_len,omitempty"`
	RopeParameters *DFly2RopeParameters `json:"rope_parameters,omitempty"`

	// MLA / Attention geometry.
	QLoraRank         int     `json:"q_lora_rank,omitempty"`
	KVLoraRank        int     `json:"kv_lora_rank,omitempty"`
	QKNopeHeadDim     int     `json:"qk_nope_head_dim,omitempty"`
	QKRopeHeadDim     int     `json:"qk_rope_head_dim,omitempty"`
	QKHeadDim         int     `json:"qk_head_dim,omitempty"`
	VHeadDim          int     `json:"v_head_dim,omitempty"`
	OLoraRank         int     `json:"o_lora_rank,omitempty"`
	OGroups           int     `json:"o_groups,omitempty"`
	GatedMLA          bool    `json:"gated_mla,omitempty"`
	GatingType        string  `json:"gating_type,omitempty"`
	LearnableSink     bool    `json:"learnable_sink,omitempty"`
	LearnableSinkInit float64 `json:"learnable_sink_init,omitempty"`
	AttnPostProjNorm  bool    `json:"attn_post_proj_norm,omitempty"`

	// MoE and mHC residual fields (DS-V4.1-Flash).
	DraftMLPType        string  `json:"draft_mlp_type,omitempty"`
	NumExperts          int     `json:"num_experts,omitempty"`
	NumExpertsPerTok    int     `json:"num_experts_per_tok,omitempty"`
	NumSharedExperts    int     `json:"num_shared_experts,omitempty"`
	MoEIntermediateSize int     `json:"moe_intermediate_size,omitempty"`
	RouteNorm           bool    `json:"route_norm,omitempty"`
	RouterScalingFactor float64 `json:"router_scaling_factor,omitempty"`
	SwiGLULimit         float64 `json:"swiglu_limit,omitempty"`
	HCMult              int     `json:"hc_mult,omitempty"`
	HCSinkhornIters     int     `json:"hc_sinkhorn_iters,omitempty"`
	HCEps               float64 `json:"hc_eps,omitempty"`

	// Target pairing, KV Share, and Index Share.
	NumTargetLayers        int             `json:"num_target_layers"`
	TargetHiddenSize       int             `json:"target_hidden_size"`
	TargetNumHiddenLayers  int             `json:"target_num_hidden_layers"`
	TargetLayerIDs         []int           `json:"target_layer_ids,omitempty"`
	MaskTokenID            int             `json:"mask_token_id"`
	BlockSize              int             `json:"block_size,omitempty"`
	ContextLocalWindow     *DFly2LayerInts `json:"context_local_window,omitempty"`
	TargetIndexLayer       *DFly2LayerInts `json:"target_index_layer,omitempty"`
	TargetIndexTopK        *int            `json:"target_index_topk,omitempty"`
	TargetKVLayers         *DFly2LayerInts `json:"target_kv_layers,omitempty"`
	TargetIndexUnionLayers []int           `json:"target_index_union_layers,omitempty"`
	TargetAttnInitLayers   *DFly2LayerInts `json:"target_attn_init_layers,omitempty"`
	IndexTopK              *int            `json:"index_topk,omitempty"`
	DSABackend             string          `json:"dsa_backend,omitempty"`

	// Fusion, hidden-states correction, confidence, and Markov heads.
	MTPFusion                        string `json:"mtp_fusion,omitempty"`
	MTPFusionInit                    string `json:"mtp_fusion_init,omitempty"`
	EnableHiddenCorrection           bool   `json:"enable_hidden_correction,omitempty"`
	HiddenCorrectionIntermediateSize *int   `json:"hidden_correction_intermediate_size,omitempty"`
	AttentiveCorrection              bool   `json:"attentive_correction,omitempty"`
	EnableConfidenceHead             bool   `json:"enable_confidence_head,omitempty"`
	ConfidenceOnPrenormHidden        bool   `json:"confidence_on_prenorm_hidden,omitempty"`
	MarkovRank                       int    `json:"markov_rank,omitempty"`
	ConfidenceHeadWithMarkov         bool   `json:"confidence_head_with_markov,omitempty"`
}

// ParseDFly2Config decodes a DFly2 checkpoint config JSON and validates its
// geometry, layer pairing, and KV/index-share invariants.
func ParseDFly2Config(data []byte) (*DFly2Config, error) {
	if len(bytes.TrimSpace(data)) == 0 {
		return nil, errors.New("dfly2: empty config JSON")
	}
	cfg := &DFly2Config{
		ModelType:             "dfly2",
		ModelArch:             "dflash",
		LayerArch:             "dflash",
		AttentionType:         "gqa",
		RMSNormEps:            1e-6,
		MaxPositionEmbeddings: 32768,
		NumTargetLayers:       5,
		BlockSize:             dfly2DefaultBlockSize,
		HCMult:                1,
		HCSinkhornIters:       20,
		HCEps:                 1e-6,
	}
	if err := json.Unmarshal(data, cfg); err != nil {
		return nil, fmt.Errorf("dfly2: parse config JSON: %w", err)
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	return cfg, nil
}

// EffectiveBlockSize returns the draft block size, defaulting to 16 when unset.
func (c *DFly2Config) EffectiveBlockSize() int {
	if c == nil || c.BlockSize <= 0 {
		return dfly2DefaultBlockSize
	}
	return c.BlockSize
}

// EffectiveRopeTheta returns the flat rope_theta if set, else the nested
// rope_parameters.rope_theta, else 10000.0.
func (c *DFly2Config) EffectiveRopeTheta() float64 {
	if c == nil {
		return 10000.0
	}
	if c.RopeTheta != nil {
		return *c.RopeTheta
	}
	if c.RopeParameters != nil && c.RopeParameters.RopeTheta != nil {
		return *c.RopeParameters.RopeTheta
	}
	return 10000.0
}

// UsesKVShare reports whether the drafter reuses target KV latents directly
// (zero standalone draft KV cache).
func (c *DFly2Config) UsesKVShare() bool {
	if c == nil || c.TargetKVLayers == nil {
		return false
	}
	return c.TargetKVLayers.IsList || c.TargetKVLayers.Single != nil
}

// UsesIndexShare reports whether the drafter reuses target DSA indexer top-k
// positions.
func (c *DFly2Config) UsesIndexShare() bool {
	if c == nil || c.TargetIndexLayer == nil || c.TargetIndexTopK == nil {
		return false
	}
	return c.TargetIndexLayer.IsList || c.TargetIndexLayer.Single != nil
}

// TargetKVLayerFor returns the paired target layer index for draftLayer, if any.
func (c *DFly2Config) TargetKVLayerFor(draftLayer int) (int, bool) {
	if c == nil || draftLayer < 0 || draftLayer >= c.NumHiddenLayers {
		return 0, false
	}
	resolved := c.TargetKVLayers.Resolve(c.NumHiddenLayers)
	if len(resolved) <= draftLayer || resolved[draftLayer] == nil {
		return 0, false
	}
	return *resolved[draftLayer], true
}

// TargetIndexLayerFor returns the paired target indexer layer for draftLayer, if any.
func (c *DFly2Config) TargetIndexLayerFor(draftLayer int) (int, bool) {
	if c == nil || draftLayer < 0 || draftLayer >= c.NumHiddenLayers {
		return 0, false
	}
	resolved := c.TargetIndexLayer.Resolve(c.NumHiddenLayers)
	if len(resolved) <= draftLayer || resolved[draftLayer] == nil {
		return 0, false
	}
	return *resolved[draftLayer], true
}

// ContextWindowFor returns the context_local_window for draftLayer, if set.
func (c *DFly2Config) ContextWindowFor(draftLayer int) (int, bool) {
	if c == nil || draftLayer < 0 || draftLayer >= c.NumHiddenLayers {
		return 0, false
	}
	resolved := c.ContextLocalWindow.Resolve(c.NumHiddenLayers)
	if len(resolved) <= draftLayer || resolved[draftLayer] == nil {
		return 0, false
	}
	return *resolved[draftLayer], true
}

// ResolvedTargetLayerIDs returns target_layer_ids or computes uniformly spaced
// layer IDs matching AngelSpec's build_target_layer_ids.
func (c *DFly2Config) ResolvedTargetLayerIDs() []int {
	if c == nil {
		return nil
	}
	if len(c.TargetLayerIDs) > 0 {
		return slices.Clone(c.TargetLayerIDs)
	}
	n := c.NumTargetLayers
	if n <= 0 {
		return nil
	}
	if n == 1 {
		return []int{c.TargetNumHiddenLayers / 2}
	}
	start := 1
	end := c.TargetNumHiddenLayers - 3
	span := end - start
	ids := make([]int, n)
	for i := 0; i < n; i++ {
		ids[i] = int(math.Round(float64(start) + float64(i*span)/float64(n-1)))
	}
	return ids
}

// Validate enforces DFly2 geometry, layer-pairing, and KV/index-share rules.
func (c *DFly2Config) Validate() error {
	if c == nil {
		return errors.New("dfly2: nil config")
	}
	if c.HiddenSize <= 0 || c.NumHiddenLayers <= 0 || c.NumAttentionHeads <= 0 || c.VocabSize <= 0 {
		return fmt.Errorf("dfly2: invalid core dimensions hidden=%d layers=%d heads=%d vocab=%d", c.HiddenSize, c.NumHiddenLayers, c.NumAttentionHeads, c.VocabSize)
	}
	if c.MaskTokenID < 0 || c.MaskTokenID >= c.VocabSize {
		return fmt.Errorf("dfly2: mask_token_id %d out of range [0,%d)", c.MaskTokenID, c.VocabSize)
	}
	if c.RMSNormEps <= 0 || math.IsNaN(c.RMSNormEps) || math.IsInf(c.RMSNormEps, 0) {
		return fmt.Errorf("dfly2: rms_norm_eps must be positive and finite, got %g", c.RMSNormEps)
	}
	if c.BlockSize < 0 {
		return fmt.Errorf("dfly2: block_size must be positive, got %d", c.BlockSize)
	}
	if c.EffectiveRopeTheta() <= 0 || math.IsNaN(c.EffectiveRopeTheta()) || math.IsInf(c.EffectiveRopeTheta(), 0) {
		return fmt.Errorf("dfly2: rope_theta must be positive and finite")
	}
	if (c.TargetIndexLayer != nil && (c.TargetIndexLayer.IsList || c.TargetIndexLayer.Single != nil)) != (c.TargetIndexTopK != nil) {
		return errors.New("dfly2: target_index_layer and target_index_topk must be set together")
	}
	if c.TargetIndexTopK != nil && *c.TargetIndexTopK <= 0 {
		return fmt.Errorf("dfly2: target_index_topk must be positive, got %d", *c.TargetIndexTopK)
	}

	windows := c.ContextLocalWindow.Resolve(c.NumHiddenLayers)
	if c.ContextLocalWindow != nil && c.ContextLocalWindow.IsList && len(windows) != c.NumHiddenLayers {
		return fmt.Errorf("dfly2: context_local_window lists %d windows for %d draft layers", len(windows), c.NumHiddenLayers)
	}
	for i, w := range windows {
		if w != nil && *w < 1 {
			return fmt.Errorf("dfly2: context_local_window[%d] must be >= 1, got %d", i, *w)
		}
	}

	captured := c.ResolvedTargetLayerIDs()
	if err := c.validateTargetLayerField("target_index_layer", c.TargetIndexLayer, captured, true); err != nil {
		return err
	}
	if c.UsesIndexShare() && c.TargetIndexLayer.IsList {
		idxLayers := c.TargetIndexLayer.Resolve(c.NumHiddenLayers)
		anySet := false
		for i, l := range idxLayers {
			if l != nil {
				anySet = true
				continue
			}
			if len(windows) == 0 || windows[i] == nil {
				return fmt.Errorf("dfly2: draft layer %d has neither target_index_layer nor context_local_window", i)
			}
		}
		if !anySet {
			return errors.New("dfly2: target_index_layer names no target layer")
		}
	}

	if err := c.validateTargetLayerField("target_kv_layers", c.TargetKVLayers, captured, false); err != nil {
		return err
	}
	if c.UsesKVShare() {
		switch c.AttentionType {
		case "mla", "glm53_mla", "dsv41_mla":
		default:
			return fmt.Errorf("dfly2: target_kv_layers requires MLA attention_type, got %q", c.AttentionType)
		}
		if c.IndexTopK != nil {
			return errors.New("dfly2: target_kv_layers forbids drafter-side index_topk")
		}
	}
	return nil
}

func (c *DFly2Config) validateTargetLayerField(name string, field *DFly2LayerInts, captured []int, allowNilElement bool) error {
	if field == nil || (!field.IsList && field.Single == nil) {
		return nil
	}
	resolved := field.Resolve(c.NumHiddenLayers)
	if field.IsList && len(resolved) != c.NumHiddenLayers {
		return fmt.Errorf("dfly2: %s lists %d target layers for %d draft layers", name, len(resolved), c.NumHiddenLayers)
	}
	lastID := c.TargetNumHiddenLayers - 1
	for i, layer := range resolved {
		if layer == nil {
			if allowNilElement && field.IsList {
				continue
			}
			return fmt.Errorf("dfly2: %s[%d] must be a positive target layer", name, i)
		}
		if *layer < 1 {
			return fmt.Errorf("dfly2: %s[%d] must be >= 1, got %d", name, i, *layer)
		}
		inputID := *layer - 1
		if len(captured) > 0 && !slices.Contains(captured, inputID) {
			return fmt.Errorf("dfly2: %s=%d reads target_layer_id %d, which is not in target_layer_ids %v", name, *layer, inputID, captured)
		}
		if c.TargetNumHiddenLayers > 0 && inputID >= lastID {
			return fmt.Errorf("dfly2: %s=%d reads target_layer_id %d >= last layer %d", name, *layer, inputID, lastID)
		}
	}
	return nil
}
