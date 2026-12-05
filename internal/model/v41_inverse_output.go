package model

func v41InverseAttentionOutputInPlace(cfg Config, layer, pos int, out []float32, heads, headDim int) {
	cos, sin := v41InverseOutputTable(cfg, layer, pos)
	for h := 0; h < heads; h++ {
		applyRopeTailInterleaved(out[h*headDim:(h+1)*headDim], cos, sin, cfg.QKRopeHeadDim)
	}
}

func v41InverseOutputTable(cfg Config, layer, pos int) (cos, conjSin []float32) {
	cos, conjSin = v41RopeTableForLayer(cfg, layer, pos)
	for j := range conjSin {
		conjSin[j] = -conjSin[j]
	}
	return cos, conjSin
}

func v41InverseAttentionOutputDevice(cfg Config, layer, pos int, out []float32, heads, headDim int, rotate v41InverseOutputRoPEFunc) ([]float32, error) {
	cos, conjSin := v41InverseOutputTable(cfg, layer, pos)
	rotated, err := rotate(layer, out, cos, conjSin, heads, headDim, cfg.QKRopeHeadDim)
	if err == nil && len(rotated) != len(out) {
		err = errV41TailRoPEResult
	}
	if err != nil {
		return nil, v41RoPEPublicationErr(layer, err)
	}
	return rotated, nil
}

func v41AttentionOutputForProjection(cfg Config, layer, pos int, out []float32, heads, headDim int) ([]float32, error) {
	return v41RotatedOutputForProjection(cfg, layer, pos, out, heads, headDim, nil)
}

func v41RotatedOutputForProjection(cfg Config, layer, pos int, out []float32, heads, headDim int, ops *v41DeviceGatherOps) ([]float32, error) {
	rotate := ops.inverseOutputFunc()
	full, err := v41ForwardGeometry(cfg)
	if err != nil {
		return nil, err
	}
	if !full {
		if rotate == nil {
			v41InverseAttentionOutputInPlace(cfg, layer, pos, out, heads, headDim)
			return out, nil
		}
		rotated, err := v41InverseAttentionOutputDevice(cfg, layer, pos, out, heads, headDim, rotate)
		if err != nil {
			return nil, err
		}
		copy(out, rotated)
		return out, nil
	}
	width, ok := checkedMulInt(heads, headDim)
	if !ok || heads <= 0 || headDim <= 0 || len(out) != width || cfg.QKRopeHeadDim <= 0 || cfg.QKRopeHeadDim%2 != 0 || cfg.QKRopeHeadDim > headDim {
		return nil, v41RoPEPublicationErr(layer, errV41TailRoPEResult)
	}
	publish := ops.bf16PublishFunc()
	staged, err := v41RoPEBF16Publish(layer, v41InverseOutputInputSite, out, publish)
	if err != nil {
		return nil, err
	}
	if rotate == nil {
		v41InverseAttentionOutputInPlace(cfg, layer, pos, staged, heads, headDim)
	} else if staged, err = v41InverseAttentionOutputDevice(cfg, layer, pos, staged, heads, headDim, rotate); err != nil {
		return nil, err
	}
	return v41RoPEBF16Publish(layer, v41InverseOutputOutputSite, staged, publish)
}

func v41RoPEBF16Publish(layer int, site string, values []float32, publish v41BF16BoundaryFunc) ([]float32, error) {
	out, err := v41PublishBF16(layer, site, values, publish, func(values []float32) ([]float32, error) {
		return v41RoPEBF16Copy(layer, values)
	})
	if err != nil && publish != nil {
		// The host copy already returns the typed RoPE refusal.
		err = v41RoPEPublicationErr(layer, err)
	}
	return out, err
}
