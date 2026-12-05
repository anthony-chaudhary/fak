package model

func v41PrefillMHCPostBF16On(device *v41MHCDevice, layer int, x []float32, streams [][]float32, mix v41MHCMix, rows int) ([][]float32, error) {
	return v41PrefillMHCPostBF16WithReuse(device, layer, x, streams, mix, rows, false)
}

func v41PrefillMHCPostBF16Owned(device *v41MHCDevice, layer int, x []float32, streams [][]float32, mix v41MHCMix, rows int) ([][]float32, error) {
	return v41PrefillMHCPostBF16WithReuse(device, layer, x, streams, mix, rows, true)
}

func v41PrefillMHCPostBF16WithReuse(device *v41MHCDevice, layer int, x []float32, streams [][]float32, mix v41MHCMix, rows int, owned bool) ([][]float32, error) {
	width := len(x)
	work, workOK := checkedMulInt(width, 20) // four destinations, four sources plus post
	if device != nil || rows <= 1 || !workOK || width == 0 || len(streams) != 4 || len(mix.post) != 4 || len(mix.comb) != 16 {
		return v41MHCPostBF16On(device, layer, x, streams, mix)
	}
	for _, stream := range streams {
		if len(stream) != width {
			// Preserve the old input-rounding-vs-shape-error precedence too.
			return v41MHCPostBF16On(device, layer, x, streams, mix)
		}
	}
	row, err := v41MHCBF16(layer, x)
	if err != nil {
		return nil, err
	}
	next := streams
	if !owned {
		next = make([][]float32, 4)
		for dst := range next {
			next[dst] = make([]float32, width)
		}
	}
	parForRange(width, work, func(lo, hi int) {
		for d := lo; d < hi; d++ {
			var column [4]float32
			for dst := 0; dst < 4; dst++ {
				var value float32
				for src := 0; src < 4; src++ {
					value += float32(mix.comb[src*4+dst] * streams[src][d])
				}
				value += float32(mix.post[dst] * row[d])
				column[dst] = value
			}
			for dst := range column {
				next[dst][d] = column[dst]
			}
		}
	})
	for h := range next {
		next[h], err = v41MHCBF16Into(layer, next[h], next[h])
		if err != nil {
			return nil, err
		}
	}
	return next, nil
}
