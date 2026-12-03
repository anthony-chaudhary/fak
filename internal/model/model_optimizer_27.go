package model

import (
	"fmt"
	"math"
)

// MoEActivation selects the gated activation between W13 and W2.
type MoEActivation string

const (
	MoEActSiLU MoEActivation = "silu"
	MoEActGELU MoEActivation = "gelu"
)

// FusedMoEConfig describes the tensor and tiling contract for grouped MoE execution.
type FusedMoEConfig struct {
	NumTokens       int
	HiddenDim       int
	IntermediateDim int
	NumExperts      int
	TopK            int
	BlockSizeM      int
	Activation      MoEActivation
}

// FusedMoEPlan holds the expert-grouped token permutation and block-aligned tile schedule.
type FusedMoEPlan struct {
	Config              FusedMoEConfig
	NumExpanded         int
	SortedTokenIDs      []int
	ExpertIDs           []int
	NumTokensPostPadded int
	ExpertCounts        []int
	ExpertOffsets       []int
}

// BuildFusedMoEPlan groups top-k token slots by expert and pads each expert's
// tile span to multiples of BlockSizeM (sentinel -1 for padded slots).
func BuildFusedMoEPlan(topkIDs [][]int, cfg FusedMoEConfig) (*FusedMoEPlan, error) {
	if cfg.NumTokens <= 0 || cfg.HiddenDim <= 0 || cfg.IntermediateDim <= 0 ||
		cfg.NumExperts <= 0 || cfg.TopK <= 0 || cfg.BlockSizeM <= 0 {
		return nil, fmt.Errorf("model: invalid FusedMoEConfig %+v", cfg)
	}
	if cfg.Activation == "" {
		cfg.Activation = MoEActSiLU
	}
	if cfg.Activation != MoEActSiLU && cfg.Activation != MoEActGELU {
		return nil, fmt.Errorf("model: unsupported MoE activation %q", cfg.Activation)
	}
	if len(topkIDs) != cfg.NumTokens {
		return nil, fmt.Errorf("model: topkIDs rows=%d want %d", len(topkIDs), cfg.NumTokens)
	}

	buckets := make([][]int, cfg.NumExperts)
	counts := make([]int, cfg.NumExperts)
	for t := 0; t < cfg.NumTokens; t++ {
		if len(topkIDs[t]) != cfg.TopK {
			return nil, fmt.Errorf("model: topkIDs[%d] len=%d want %d", t, len(topkIDs[t]), cfg.TopK)
		}
		for k := 0; k < cfg.TopK; k++ {
			e := topkIDs[t][k]
			if e < 0 || e >= cfg.NumExperts {
				return nil, fmt.Errorf("model: expert id %d out of range [0,%d)", e, cfg.NumExperts)
			}
			slot := t*cfg.TopK + k
			buckets[e] = append(buckets[e], slot)
			counts[e]++
		}
	}

	offsets := make([]int, cfg.NumExperts)
	totalPadded := 0
	for e := 0; e < cfg.NumExperts; e++ {
		offsets[e] = totalPadded
		if counts[e] == 0 {
			continue
		}
		blocks := (counts[e] + cfg.BlockSizeM - 1) / cfg.BlockSizeM
		totalPadded += blocks * cfg.BlockSizeM
	}

	sorted := make([]int, totalPadded)
	for i := range sorted {
		sorted[i] = -1
	}
	numBlocks := totalPadded / cfg.BlockSizeM
	expertIDs := make([]int, numBlocks)

	for e := 0; e < cfg.NumExperts; e++ {
		if counts[e] == 0 {
			continue
		}
		copy(sorted[offsets[e]:], buckets[e])
		blocks := (counts[e] + cfg.BlockSizeM - 1) / cfg.BlockSizeM
		startBlock := offsets[e] / cfg.BlockSizeM
		for b := 0; b < blocks; b++ {
			expertIDs[startBlock+b] = e
		}
	}

	return &FusedMoEPlan{
		Config:              cfg,
		NumExpanded:         cfg.NumTokens * cfg.TopK,
		SortedTokenIDs:      sorted,
		ExpertIDs:           expertIDs,
		NumTokensPostPadded: totalPadded,
		ExpertCounts:        counts,
		ExpertOffsets:       offsets,
	}, nil
}

// ExecuteFusedMoEPlan runs the grouped-GEMM MoE forward pass (W13 -> activation -> W2)
// over a precomputed FusedMoEPlan and accumulates top-k weighted outputs per token.
// w13 layout: [NumExperts, 2*IntermediateDim, HiddenDim]
// w2  layout: [NumExperts, HiddenDim, IntermediateDim]
func ExecuteFusedMoEPlan(plan *FusedMoEPlan, hidden []float32, topkWeights [][]float32, w13, w2 []float32) ([]float32, error) {
	if plan == nil {
		return nil, fmt.Errorf("model: nil FusedMoEPlan")
	}
	cfg := plan.Config
	if len(hidden) != cfg.NumTokens*cfg.HiddenDim {
		return nil, fmt.Errorf("model: hidden len=%d want %d", len(hidden), cfg.NumTokens*cfg.HiddenDim)
	}
	if len(topkWeights) != cfg.NumTokens {
		return nil, fmt.Errorf("model: topkWeights rows=%d want %d", len(topkWeights), cfg.NumTokens)
	}
	wantW13 := cfg.NumExperts * 2 * cfg.IntermediateDim * cfg.HiddenDim
	wantW2 := cfg.NumExperts * cfg.HiddenDim * cfg.IntermediateDim
	if len(w13) != wantW13 || len(w2) != wantW2 {
		return nil, fmt.Errorf("model: weight shape mismatch w13=%d (want %d) w2=%d (want %d)", len(w13), wantW13, len(w2), wantW2)
	}

	out := make([]float32, cfg.NumTokens*cfg.HiddenDim)
	inter := make([]float64, cfg.IntermediateDim)
	w13Stride := 2 * cfg.IntermediateDim * cfg.HiddenDim
	w2Stride := cfg.HiddenDim * cfg.IntermediateDim

	for b, expert := range plan.ExpertIDs {
		base := b * cfg.BlockSizeM
		w13Base := expert * w13Stride
		w2Base := expert * w2Stride
		for m := 0; m < cfg.BlockSizeM; m++ {
			slot := plan.SortedTokenIDs[base+m]
			if slot < 0 {
				continue
			}
			tok := slot / cfg.TopK
			k := slot % cfg.TopK
			if len(topkWeights[tok]) != cfg.TopK {
				return nil, fmt.Errorf("model: topkWeights[%d] len=%d want %d", tok, len(topkWeights[tok]), cfg.TopK)
			}
			weight := float64(topkWeights[tok][k])
			tokIn := hidden[tok*cfg.HiddenDim : (tok+1)*cfg.HiddenDim]

			for j := 0; j < cfg.IntermediateDim; j++ {
				var gate, up float64
				gateRow := w13Base + j*cfg.HiddenDim
				upRow := w13Base + (cfg.IntermediateDim+j)*cfg.HiddenDim
				for h := 0; h < cfg.HiddenDim; h++ {
					x := float64(tokIn[h])
					gate += x * float64(w13[gateRow+h])
					up += x * float64(w13[upRow+h])
				}
				inter[j] = applyMoEAct(gate, cfg.Activation) * up
			}

			tokOut := out[tok*cfg.HiddenDim : (tok+1)*cfg.HiddenDim]
			for h := 0; h < cfg.HiddenDim; h++ {
				var acc float64
				w2Row := w2Base + h*cfg.IntermediateDim
				for j := 0; j < cfg.IntermediateDim; j++ {
					acc += inter[j] * float64(w2[w2Row+j])
				}
				tokOut[h] += float32(acc * weight)
			}
		}
	}
	return out, nil
}

func applyMoEAct(x float64, act MoEActivation) float64 {
	if act == MoEActGELU {
		return 0.5 * x * (1.0 + math.Erf(x/math.Sqrt2))
	}
	return x / (1.0 + math.Exp(-x))
}
