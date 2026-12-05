package model

import "math"

func qwen35PrefillNormIntoDisjoint(dst, x, w []float32, eps float32, cfg Config) {
	if !qwen35PrefillNormIntoQualification || cfg.LayerNorm || !cfg.NormGain1p {
		copy(dst, rmsnormCfg(x, w, eps, cfg))
		return
	}
	if len(w) < len(x) {
		_ = w[len(w)]
	}
	var ss float32
	for _, v := range x {
		ss += v * v
	}
	inv := float32(1.0 / math.Sqrt(float64(ss/float32(len(x))+eps)))
	for i := range min(len(dst), len(x)) {
		dst[i] = x[i] * inv * (1 + w[i])
	}
}
