package model

import (
	"fmt"
	"sort"
)

type KimiK31RouterConfig struct {
	Experts     int
	TopK        int
	RouteScale  float32
	Renormalize bool
	GroupCount  int
	TopKGroup   int
}

type KimiK31RoutePick struct {
	Expert int
	Weight float32
}

var ErrKimiK31RouterShape = fmt.Errorf("model: kimi-k31 router shape mismatch")

func RouteKimiK31MoE(logits, correctionBias []float32, cfg KimiK31RouterConfig) ([]KimiK31RoutePick, error) {
	if cfg.Experts <= 0 || cfg.TopK <= 0 || cfg.TopK > cfg.Experts {
		return nil, fmt.Errorf("%w: geometry experts=%d topk=%d", ErrKimiK31RouterShape, cfg.Experts, cfg.TopK)
	}
	if cfg.GroupCount < 1 {
		return nil, fmt.Errorf("%w: group count %d must be >= 1", ErrKimiK31RouterShape, cfg.GroupCount)
	}
	if len(logits) != cfg.Experts {
		return nil, fmt.Errorf("%w: logits width %d != experts %d", ErrKimiK31RouterShape, len(logits), cfg.Experts)
	}
	if len(correctionBias) != 0 && len(correctionBias) != cfg.Experts {
		return nil, fmt.Errorf("%w: correction bias width %d != experts %d", ErrKimiK31RouterShape, len(correctionBias), cfg.Experts)
	}

	type candidate struct {
		expert    int
		score     float32 // unbiased sigmoid(logit) — the weight
		selection float32 // score + bias — the ranking key
	}
	cands := make([]candidate, cfg.Experts)
	for i, z := range logits {
		if !finite32(z) {
			return nil, fmt.Errorf("%w: non-finite logit at expert %d", ErrKimiK31RouterShape, i)
		}
		score := kdaSigmoid(z)
		sel := score
		if len(correctionBias) != 0 {
			b := correctionBias[i]
			if !finite32(b) {
				return nil, fmt.Errorf("%w: non-finite correction bias at expert %d", ErrKimiK31RouterShape, i)
			}
			sel += b
		}
		if !finite32(score) || !finite32(sel) {
			return nil, fmt.Errorf("%w: non-finite score at expert %d", ErrKimiK31RouterShape, i)
		}
		cands[i] = candidate{expert: i, score: score, selection: sel}
	}

	if cfg.GroupCount > 1 {
		return nil, fmt.Errorf("%w: grouped routing (group_count %d) is not implemented", ErrKimiK31RouterShape, cfg.GroupCount)
	}
	sort.SliceStable(cands, func(a, b int) bool {
		if cands[a].selection != cands[b].selection { // NaN compares unequal: it sorts last.
			return cands[a].selection > cands[b].selection
		}
		return cands[a].expert < cands[b].expert
	})

	picks := make([]KimiK31RoutePick, cfg.TopK)
	var sum float32
	for i := 0; i < cfg.TopK; i++ {
		picks[i] = KimiK31RoutePick{Expert: cands[i].expert, Weight: cands[i].score}
		sum += cands[i].score
	}
	if !finite32(sum) || sum <= 0 {
		return nil, fmt.Errorf("%w: selected weight sum must be finite and positive, got %g", ErrKimiK31RouterShape, sum)
	}
	for i := range picks {
		w := picks[i].Weight
		if cfg.Renormalize {
			w /= sum
		}
		w *= cfg.RouteScale
		if !finite32(w) {
			return nil, fmt.Errorf("%w: non-finite weight for expert %d", ErrKimiK31RouterShape, picks[i].Expert)
		}
		picks[i].Weight = w
	}
	return picks, nil
}
