package model

import (
	"errors"
	"fmt"
)

var errV41TopologyIndexCrossesKV = errors.New("index source segment crosses a kv source boundary")

func v41ValidateSharedTopology(c Config, d41 *DeepSeekV41Config) error {
	if d41 == nil || len(d41.KVSourceLayerIDs) == 0 {
		return nil
	}
	cfg := c
	cfg.DeepSeekV41 = d41
	roles := v41AttentionRoles(cfg)
	kvOwner := func(p V41AttentionPlan) int {
		if p.KVSourceLayer < 0 {
			return p.Layer
		}
		return p.KVSourceLayer
	}
	for l := 0; l < cfg.NumLayers; l++ {
		if v41CompressRatioAt(cfg, l) == 0 {
			continue
		}
		plan, err := v41AttentionPlanFor(cfg, l, roles)
		if err != nil || plan.IndexSourceLayer < 0 || plan.IndexSourceLayer == l {
			continue
		}
		src, err := v41AttentionPlanFor(cfg, plan.IndexSourceLayer, roles)
		if err != nil {
			continue
		}
		if own, srcOwn := kvOwner(plan), kvOwner(src); srcOwn != own {
			return fmt.Errorf("%w: %w: layer %d reads index source %d, whose kv stream is layer %d, but attends layer %d's",
				ErrV41ConfigAdmission, errV41TopologyIndexCrossesKV, l, plan.IndexSourceLayer, srcOwn, own)
		}
	}
	return nil
}
