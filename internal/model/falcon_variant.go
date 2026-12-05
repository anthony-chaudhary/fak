package model

type FalconVariant string

const (
	FalconMultiQuery     FalconVariant = "multi_query"
	FalconNewDecoderArch FalconVariant = "new_decoder_architecture"
	FalconRW             FalconVariant = "rw"
)

type UnsupportedFalconVariantError struct {
	// Variant is the detected, unimplemented Falcon architecture.
	Variant FalconVariant
	// Arch is the checkpoint's declared model_type (cfg.ModelType), "" if absent.
	Arch                 string
	Witness              string
	NumHeads, NumKVHeads int
}

func (e *UnsupportedFalconVariantError) Error() string {
	arch := e.Arch
	if arch == "" {
		arch = "<unknown>"
	}
	head := "model: unsupported Falcon variant " + string(e.Variant) + " (model_type " + arch + "): "
	supported := " The only implemented Falcon variant is Falcon-7B (multi_query=true, num_kv_heads=1," +
		" one shared input_layernorm, CONTIGUOUS [q|k|v] fused qkv, RoPE) — witnessed by" +
		" TestFalconCPUNumericOracle. Use that variant, or a backend that implements this one."
	switch e.Variant {
	case FalconNewDecoderArch:
		return head + "the checkpoint carries the per-layer two-LayerNorm block (witness tensor " + e.Witness +
			"), which only new_decoder_architecture=true ships (Falcon-40B / 180B)." +
			" HF FalconAttention._split_heads lays that variant's fused self_attention.query_key_value out" +
			" INTERLEAVED PER KV GROUP ([g q-heads | 1 k-head | 1 v-head] repeated num_kv_heads times)," +
			" while fak's loader cuts it into three CONTIGUOUS axis-0 ranges q|k|v." +
			" Both layouts hold (num_heads+2*num_kv_heads)*head_dim rows (here num_heads=" + itoa(e.NumHeads) +
			", num_kv_heads=" + itoa(e.NumKVHeads) + "), so splitFusedProjections' row-count guard cannot tell them" +
			" apart and the load would otherwise succeed and decode wrong; fak maps no ln_attn/ln_mlp either, so" +
			" the forward would then panic on a missing canonical input_layernorm mid-request." + supported
	case FalconRW:
		return head + "num_kv_heads == num_attention_heads (" + itoa(e.NumKVHeads) +
			") on a checkpoint with a fused " + e.Witness +
			", i.e. neither multi_query=true nor new_decoder_architecture=true (Falcon-RW-1B / RW-7B)." +
			" HF FalconAttention._split_heads lays that variant out INTERLEAVED PER HEAD" +
			" (num_heads, 3, head_dim), while fak's loader cuts it into three CONTIGUOUS axis-0 ranges q|k|v." +
			" Both layouts hold exactly 3*num_heads*head_dim rows, so splitFusedProjections' row-count guard" +
			" cannot tell them apart: the checkpoint loads clean and decodes wrong with no error at all." +
			" Falcon-RW is also ALiBi rather than RoPE, and HF folds that bias INTO the logits as" +
			" (scores+alibi)*1/sqrt(head_dim) where fak adds the MPT-convention bias AFTER the scale" +
			" (forward.go attnSeq) — a second divergence this refusal contains." + supported
	default:
		return head + "not implemented." + supported
	}
}

func falconFusedQKVSource(cfg Config, man map[string]tensorMeta) (string, bool) {
	for l := 0; l < cfg.NumLayers; l++ {
		name := "transformer.h." + itoa(l) + ".self_attention.query_key_value.weight"
		if _, ok := man[name]; ok {
			return name, true
		}
	}
	return "", false
}

func falconDualBlockNorm(cfg Config, man map[string]tensorMeta) (string, bool) {
	for l := 0; l < cfg.NumLayers; l++ {
		p := "transformer.h." + itoa(l) + "."
		for _, suffix := range []string{"ln_attn.weight", "ln_mlp.weight"} {
			if _, ok := man[p+suffix]; ok {
				return p + suffix, true
			}
		}
	}
	return "", false
}

func refuseUnsupportedFalconVariant(cfg Config, man map[string]tensorMeta) error {
	src, ok := falconFusedQKVSource(cfg, man)
	if !ok {
		return nil // not a fused-qkv Falcon-vocabulary checkpoint — nothing to fence
	}
	if witness, dual := falconDualBlockNorm(cfg, man); dual {
		return &UnsupportedFalconVariantError{
			Variant: FalconNewDecoderArch, Arch: cfg.ModelType, Witness: witness,
			NumHeads: cfg.NumHeads, NumKVHeads: cfg.NumKVHeads,
		}
	}
	if cfg.NumHeads > 1 && cfg.NumKVHeads == cfg.NumHeads {
		return &UnsupportedFalconVariantError{
			Variant: FalconRW, Arch: cfg.ModelType, Witness: src,
			NumHeads: cfg.NumHeads, NumKVHeads: cfg.NumKVHeads,
		}
	}
	return nil
}
