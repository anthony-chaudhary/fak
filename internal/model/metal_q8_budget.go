package model

import "fmt"

const metalQ8UploadFraction = 0.90

const metalQ8AliasFraction = 0.97

const metalQ6AliasFraction = 0.97

func q8UploadFits(residentBytes, q8Bytes, deviceTotal int64, forceEnv string) bool {
	switch forceEnv {
	case "1", "on", "ON", "true", "TRUE":
		return true
	case "0", "off", "OFF", "false", "FALSE":
		return false
	}
	if deviceTotal <= 0 {
		return false // device budget unknown — do not risk the additive Q8 copy
	}
	projected := residentBytes + q8Bytes
	return float64(projected) <= metalQ8UploadFraction*float64(deviceTotal)
}

type MetalQ8ResidencyUnavailableError struct{ Reason string }

func (e *MetalQ8ResidencyUnavailableError) Error() string {
	return "model: exact Metal Q8 residency unavailable: " + e.Reason
}

func q6kUploadFits(residentBytes, q6kBytes, deviceTotal int64) bool {
	if deviceTotal <= 0 || q6kBytes <= 0 {
		return false
	}
	return float64(residentBytes+q6kBytes) <= metalQ8UploadFraction*float64(deviceTotal)
}

func q8AliasFits(residentBytes, deviceTotal int64, override string) error {
	if override != "" {
		return &MetalQ8ResidencyUnavailableError{Reason: fmt.Sprintf(
			"FAK_METAL_Q8_UPLOAD=%q override is not admissible for no-copy evidence (unset it to let the alias publish on its own evidence)", override)}
	}
	if deviceTotal <= 0 {
		return &MetalQ8ResidencyUnavailableError{Reason: "device working-set budget is unknown (Metal device memory probe returned 0)"}
	}
	if residentBytes < 0 {
		return &MetalQ8ResidencyUnavailableError{Reason: fmt.Sprintf("resident footprint is negative (%d bytes); refusing no-copy evidence", residentBytes)}
	}
	if limit := metalQ8AliasFraction * float64(deviceTotal); float64(residentBytes) > limit {
		return &MetalQ8ResidencyUnavailableError{Reason: fmt.Sprintf(
			"model owner leaves insufficient activation/KV headroom: resident=%d bytes > %.2f*deviceTotal=%d bytes (%.2f%% of device)",
			residentBytes, metalQ8AliasFraction, int64(limit), 100*float64(residentBytes)/float64(deviceTotal))}
	}
	return nil
}

type MetalQ6ResidencyUnavailableError struct{ Reason string }

func (e *MetalQ6ResidencyUnavailableError) Error() string {
	return "model: Q6_K Metal residency unavailable: " + e.Reason
}

func q6kAliasFits(residentBytes, deviceTotal int64) error {
	if deviceTotal <= 0 {
		return &MetalQ6ResidencyUnavailableError{Reason: "device working-set budget is unknown (Metal device memory probe returned 0)"}
	}
	if residentBytes < 0 {
		return &MetalQ6ResidencyUnavailableError{Reason: fmt.Sprintf("resident footprint is negative (%d bytes); refusing no-copy evidence", residentBytes)}
	}
	if limit := metalQ6AliasFraction * float64(deviceTotal); float64(residentBytes) > limit {
		return &MetalQ6ResidencyUnavailableError{Reason: fmt.Sprintf(
			"model owner leaves insufficient activation/KV headroom: resident=%d bytes > %.2f*deviceTotal=%d bytes (%.2f%% of device)",
			residentBytes, metalQ6AliasFraction, int64(limit), 100*float64(residentBytes)/float64(deviceTotal))}
	}
	return nil
}

func qwen38MetalQ8RuntimeNames(cfg Config) ([]string, error) {
	if !cfg.IsQwen35Hybrid() {
		return nil, &MetalQ8ResidencyUnavailableError{Reason: "runtime is not a Qwen3.5-family hybrid"}
	}
	if cfg.NumLayers != 64 || len(cfg.LayerTypes) != 64 {
		return qwen35CadenceQ8RuntimeNames(cfg)
	}
	names := make([]string, 0, 272)
	linear, full := 0, 0
	for l, kind := range cfg.LayerTypes {
		lp := func(s string) string { return layerName(l, s) }
		switch kind {
		case "linear_attention":
			linear++
			for _, suffix := range []string{
				"linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight",
				"linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight",
				"linear_attn.out_proj.weight",
			} {
				names = append(names, lp(suffix))
			}
		case "full_attention":
			full++
			names = append(names, lp("self_attn.q_proj.weight"), lp("self_attn.k_proj.weight"))
		default:
			return nil, &MetalQ8ResidencyUnavailableError{Reason: fmt.Sprintf("layer %d has unexpected type %q", l, kind)}
		}
	}
	if linear != 48 || full != 16 || len(names) != 272 {
		return nil, &MetalQ8ResidencyUnavailableError{Reason: fmt.Sprintf("runtime Q8 topology is %d linear/%d full/%d projections, want 48/16/272", linear, full, len(names))}
	}
	return names, nil
}

func buildAllOrNothing[T any](names []string, build func(string) (T, error), release func(T)) ([]T, error) {
	items := make([]T, 0, len(names))
	for _, name := range names {
		item, err := build(name)
		if err != nil {
			for i := len(items) - 1; i >= 0; i-- {
				release(items[i])
			}
			return nil, err
		}
		items = append(items, item)
	}
	return items, nil
}

func qwen35CadenceQ8RuntimeNames(cfg Config) ([]string, error) {
	k := cfg.FullAttentionInterval
	if k < 2 || cfg.NumLayers <= 0 || cfg.NumLayers > 64 || len(cfg.LayerTypes) != cfg.NumLayers || cfg.NumLayers%k != 0 {
		return nil, &MetalQ8ResidencyUnavailableError{Reason: "runtime is not the exact 64-layer Qwen3.8 hybrid or a declared-cadence Qwen3.5-family hybrid"}
	}
	if cfg.LinearKeyHeadDim != 128 || cfg.LinearValueHeadDim != 128 {
		return nil, &MetalQ8ResidencyUnavailableError{Reason: fmt.Sprintf("linear-attention head dims %d/%d are not the proven 128/128 GDN geometry", cfg.LinearKeyHeadDim, cfg.LinearValueHeadDim)}
	}
	names := make([]string, 0, 5*cfg.NumLayers)
	for l, kind := range cfg.LayerTypes {
		lp := func(s string) string { return layerName(l, s) }
		want := "linear_attention"
		if (l+1)%k == 0 {
			want = "full_attention"
		}
		if kind != want {
			return nil, &MetalQ8ResidencyUnavailableError{Reason: fmt.Sprintf("layer %d has type %q, cadence %d wants %q", l, kind, k, want)}
		}
		if kind == "full_attention" {
			names = append(names, lp("self_attn.q_proj.weight"), lp("self_attn.k_proj.weight"))
			continue
		}
		for _, suffix := range []string{
			"linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight",
			"linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight",
			"linear_attn.out_proj.weight",
		} {
			names = append(names, lp(suffix))
		}
	}
	return names, nil
}
