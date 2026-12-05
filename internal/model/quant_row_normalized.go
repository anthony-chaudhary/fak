package model

import (
	"fmt"
	"math"
	"strings"
)

var qwen35RowNormalizedSuffixes = [...]string{
	".linear_attn.in_proj_qkv.weight",
	".linear_attn.in_proj_z.weight",
	".linear_attn.in_proj_a.weight",
	".linear_attn.in_proj_b.weight",
	".self_attn.q_proj.weight",
	".self_attn.k_proj.weight",
}

func Qwen35RowNormalizedProjection(cfg Config, canon string) bool {
	if !cfg.IsQwen35Hybrid() {
		return false
	}
	name, keep := quantSourceTensorName(cfg, canon)
	if !keep || !isQuantWeight(name) || strings.HasPrefix(name, "mtp.") {
		return false
	}
	for _, suffix := range qwen35RowNormalizedSuffixes {
		if strings.HasSuffix(name, suffix) {
			return true
		}
	}
	return false
}

func Qwen38ExactMetalQ8Runtime(cfg Config) bool {
	_, err := qwen38MetalQ8RuntimeNames(cfg)
	return err == nil && cfg.NumLayers == 64
}

func Qwen35MetalQ8DecodeRuntime(cfg Config) bool {
	_, err := qwen38MetalQ8RuntimeNames(cfg)
	return err == nil
}

func (b *QuantBuilder) AddCanonicalRowNormalizedQ4K(canon string, shape []int, raw []byte) error {
	name, err := b.canonicalRowNormalizedTarget(canon, shape, raw, q4kBlockBytes, "Q4_K", false)
	if err != nil {
		return err
	}
	if b.m.q4kw == nil {
		b.m.q4kw = map[string]*q4kTensor{}
	}
	b.m.q4kw[name] = quantizeQ4KFromRaw(raw, shape[0], shape[1])
	return nil
}

func (b *QuantBuilder) AddCanonicalRowNormalizedQ6K(canon string, shape []int, raw []byte) error {
	name, err := b.canonicalRowNormalizedTarget(canon, shape, raw, kindQ6K.blockBytes(), "Q6_K", false)
	if err != nil {
		return err
	}
	if b.m.kqw == nil {
		b.m.kqw = map[string]*kQuantTensor{}
	}
	b.m.kqw[name] = quantizeKQuantFromRaw(raw, shape[0], shape[1], kindQ6K)
	return nil
}

func (b *QuantBuilder) AddCanonicalRowNormalizedQ5K(canon string, shape []int, raw []byte) error {
	name, err := b.canonicalRowNormalizedTarget(canon, shape, raw, kindQ5K.blockBytes(), "Q5_K", false)
	if err != nil {
		return err
	}
	if b.m.kqw == nil {
		b.m.kqw = map[string]*kQuantTensor{}
	}
	owned := makePageAlignedResidentBytes(len(raw))
	copy(owned, raw)
	b.m.kqw[name] = quantizeKQuantFromRaw(owned, shape[0], shape[1], kindQ5K)
	return nil
}

func Qwen35FullAttentionQKProjection(cfg Config, canon string) bool {
	if !Qwen35RowNormalizedProjection(cfg, canon) {
		return false
	}
	name, _ := quantSourceTensorName(cfg, canon)
	return strings.HasSuffix(name, ".self_attn.q_proj.weight") || strings.HasSuffix(name, ".self_attn.k_proj.weight")
}

func Qwen35GDNInProjQKVZProjection(cfg Config, canon string) bool {
	if !Qwen35RowNormalizedProjection(cfg, canon) {
		return false
	}
	name, _ := quantSourceTensorName(cfg, canon)
	return strings.HasSuffix(name, ".linear_attn.in_proj_qkv.weight") || strings.HasSuffix(name, ".linear_attn.in_proj_z.weight")
}

func (b *QuantBuilder) AddCanonicalRowNormalizedDeviceQK(canon string, shape []int, raw []byte, quant string) error {
	if b == nil || b.m == nil {
		return fmt.Errorf("model: nil QuantBuilder")
	}
	if !Qwen35FullAttentionQKProjection(b.m.Cfg, canon) && !Qwen35GDNInProjQKVZProjection(b.m.Cfg, canon) {
		return fmt.Errorf("model: device row-normalized tensor %q is not a Qwen3.5 full-attention q/k or GDN qkv/z projection", canon)
	}
	if quant == "Q4_K" {
		name, err := b.canonicalRowNormalizedTarget(canon, shape, raw, q4kBlockBytes, quant, true)
		if err != nil {
			return err
		}
		if b.m.q4kw == nil {
			b.m.q4kw = map[string]*q4kTensor{}
		}
		b.m.q4kw[name] = quantizeQ4KFromRaw(raw, shape[0], shape[1])
		return nil
	}
	desc, ok := LookupQuantDescriptorByName(quant)
	if !ok || desc.BlockWeights() != qkK {
		return fmt.Errorf("model: device q/k row-normalized tensor %s has unsupported quant %s", canon, quant)
	}
	name, err := b.canonicalRowNormalizedTarget(canon, shape, raw, desc.BlockBytes(), quant, true)
	if err != nil {
		return err
	}
	if b.m.kqw == nil {
		b.m.kqw = map[string]*kQuantTensor{}
	}
	b.m.kqw[name] = quantizeKQuantFromRaw(raw, shape[0], shape[1], desc.Kind())
	return nil
}

func (b *QuantBuilder) canonicalRowNormalizedTarget(canon string, shape []int, raw []byte, blockBytes int, label string, allowExactQwen38 bool) (string, error) {
	if b == nil || b.m == nil {
		return "", fmt.Errorf("model: nil QuantBuilder")
	}
	cfg := b.m.Cfg
	if !Qwen35RowNormalizedProjection(cfg, canon) {
		return "", fmt.Errorf("model: canonical row-normalized %s tensor %q is not a Qwen3.5 row-permuted projection", label, canon)
	}
	if !allowExactQwen38 && Qwen38ExactMetalQ8Runtime(cfg) {
		return "", fmt.Errorf("model: canonical row-normalized %s tensor %q refused: the exact Qwen3.8 Metal runtime requires it in the Q8 store", label, canon)
	}
	if len(shape) != 2 || shape[0] <= 0 || shape[1] <= 0 || shape[1]%qkK != 0 {
		return "", fmt.Errorf("model: canonical row-normalized %s tensor %s has invalid shape %v", label, canon, shape)
	}
	rowBytes := shape[1] / qkK * blockBytes
	if shape[0] > math.MaxInt/rowBytes || len(raw) != shape[0]*rowBytes {
		return "", fmt.Errorf("model: canonical row-normalized %s tensor %s has %d payload bytes for shape %v", label, canon, len(raw), shape)
	}
	name, ok, err := b.residentQuantTarget(canon, shape)
	if err != nil {
		return "", err
	}
	if !ok {
		return "", fmt.Errorf("model: canonical row-normalized %s tensor %s is not a resident quant target", label, canon)
	}
	if b.m.q4kw[name] != nil || b.m.q8w[name] != nil || b.m.kqw[name] != nil || b.m.q2w[name] != nil {
		return "", fmt.Errorf("model: canonical row-normalized %s tensor %s already has a resident representation", label, name)
	}
	if _, exists := b.m.manifest[name]; exists {
		return "", fmt.Errorf("model: canonical row-normalized %s tensor %s already has a decoded representation", label, name)
	}
	return name, nil
}
