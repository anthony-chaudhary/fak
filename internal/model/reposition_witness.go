package model

import "math"

func (c *KVCache) MaxRepositionResidual() float64 {
	if c == nil || c.cfg.NumLayers == 0 || len(c.pos) == 0 {
		return 0
	}
	if c.cfg.usesMLAMoELayout() {
		return 0
	}
	w := c.kvStride()
	hd, nKV := c.cfg.HeadDim, c.cfg.NumKVHeads
	var mx float64
	for i := 0; i < len(c.pos); i++ {
		for l := 0; l < c.cfg.NumLayers; l++ {
			if c.cfg.Alibi {
				for x := i * w; x < (i+1)*w; x++ {
					if d := math.Abs(float64(c.K[l][x] - c.Kraw[l][x])); d > mx {
						mx = d
					}
				}
				continue
			}
			cos, sin := ropeRowForLayer(c.cfg, l, i)
			for h := 0; h < nKV; h++ {
				want := append([]float32(nil), c.Kraw[l][i*w+h*hd:i*w+(h+1)*hd]...)
				applyRopeRow(want, cos, sin)
				got := c.K[l][i*w+h*hd : i*w+(h+1)*hd]
				for j := range want {
					if d := math.Abs(float64(want[j] - got[j])); d > mx {
						mx = d
					}
				}
			}
		}
	}
	return mx
}
