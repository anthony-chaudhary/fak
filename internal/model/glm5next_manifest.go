package model

import (
	"fmt"
	"strings"
)

func ValidateGLM5NextManifest(manifest map[string]tensorMeta) error {
	return validateGLM5NextManifestFor(Config{NumLayers: 45, FirstKDenseReplace: 3}, manifest)
}

func validateGLM5NextManifestFor(cfg Config, manifest map[string]tensorMeta) error {
	if manifest == nil {
		return fmt.Errorf("model: nil GLM5Next manifest")
	}
	layers := cfg.NumLayers
	if layers <= 0 {
		// A zero-valued config means the pinned canonical checkpoint contract.
		layers = 45
	}
	denseCut := cfg.FirstKDenseReplace
	if denseCut <= 0 {
		denseCut = 3
	}

	prefix := "model."
	for k := range manifest {
		if strings.HasPrefix(k, "model.language_model.") {
			prefix = "model.language_model."
			break
		}
	}

	has := func(key string) bool {
		if _, ok := manifest[key]; ok {
			return true
		}
		if strings.HasPrefix(key, "model.language_model.") {
			alt := "model." + strings.TrimPrefix(key, "model.language_model.")
			if _, ok := manifest[alt]; ok {
				return true
			}
		} else if strings.HasPrefix(key, "model.") {
			alt := "model.language_model." + strings.TrimPrefix(key, "model.")
			if _, ok := manifest[alt]; ok {
				return true
			}
		}
		return false
	}

	requiredGlobals := []string{
		"embed_tokens.weight",
		"norm.weight",
	}
	for _, req := range requiredGlobals {
		key := prefix + req
		if !has(key) {
			return fmt.Errorf("model: GLM5Next manifest missing required tensor %s", key)
		}
	}

	for l := 0; l < layers; l++ {
		layerPrefix := fmt.Sprintf("%slayers.%d", prefix, l)
		normKey := layerPrefix + ".input_layernorm.weight"
		if !has(normKey) {
			return fmt.Errorf("model: layer %d missing %s", l, normKey)
		}

		isKDA := l%4 != 3
		if isKDA {
			linearKey := layerPrefix + ".self_attn.linear_attn.in_proj.weight"
			qKey := layerPrefix + ".self_attn.q_proj.weight"
			kConvKey := layerPrefix + ".self_attn.k_conv1d.weight"

			hasLinear := has(linearKey)
			hasUpstreamKDA := has(qKey) && has(kConvKey)
			if !hasLinear && !hasUpstreamKDA {
				return fmt.Errorf("model: KDA layer %d missing %s", l, linearKey)
			}
		} else {
			dsaKey := layerPrefix + ".self_attn.q_proj.weight"
			qaKey := layerPrefix + ".self_attn.q_a_proj.weight"
			qbKey := layerPrefix + ".self_attn.q_b_proj.weight"
			if !has(dsaKey) && !(has(qaKey) && has(qbKey)) {
				return fmt.Errorf("model: DSA layer %d missing %s", l, dsaKey)
			}
		}

		isDense := l < denseCut
		if isDense {
			mlpKey := layerPrefix + ".mlp.gate_proj.weight"
			if !has(mlpKey) {
				return fmt.Errorf("model: dense MLP layer %d missing %s", l, mlpKey)
			}
		} else {
			routerKey := layerPrefix + ".mlp.router.weight"
			expertKey := layerPrefix + ".mlp.experts.0.down_proj.weight"

			hasRouter := has(routerKey)
			hasExpert := has(expertKey)
			if !hasRouter && !hasExpert {
				return fmt.Errorf("model: sparse MoE layer %d missing %s", l, routerKey)
			}
		}
	}

	return nil
}
