package model

import (
	"errors"
	"math"
	"sort"
)

var (
	// ErrMoEImportanceInvalidConfig refuses invalid expert count, top-k, or blend weight.
	ErrMoEImportanceInvalidConfig = errors.New("model: invalid moe expert importance config")
	// ErrMoEImportanceShapeMismatch refuses router logits or expert indices outside configured bounds.
	ErrMoEImportanceShapeMismatch = errors.New("model: moe expert importance shape mismatch")
	// ErrMoEImportancePruneCount refuses a removal count outside [0, numExperts].
	ErrMoEImportancePruneCount = errors.New("model: moe expert prune count out of range")
)

// MoEExpertImportanceConfig controls how accumulated router softmax mass
// and routed activation magnitudes are combined into a per-expert importance score.
type MoEExpertImportanceConfig struct {
	// SoftmaxWeight blends normalized router softmax mass [0..1] against
	// normalized routed activation energy (1 - SoftmaxWeight).
	// Default (when <= 0 and UseDefaultBlend is false, or via DefaultMoEExpertImportanceConfig) is 0.5.
	SoftmaxWeight float64
}

// DefaultMoEExpertImportanceConfig returns a balanced 50/50 blend between
// accumulated router softmax mass and routed activation energy.
func DefaultMoEExpertImportanceConfig() MoEExpertImportanceConfig {
	return MoEExpertImportanceConfig{SoftmaxWeight: 0.5}
}

// MoEExpertStats holds the accumulated calibration statistics for one MoE expert.
type MoEExpertStats struct {
	ExpertIndex       int
	SoftmaxMass       float64
	RoutedTokens      int64
	ActivationL2Sum   float64
	ActivationSamples int64
}

// MoEExpertImportanceTracker accumulates router softmax probabilities and
// routed activation statistics across calibration tokens to rank MoE experts
// for removal.
type MoEExpertImportanceTracker struct {
	numExperts int
	topK       int
	cfg        MoEExpertImportanceConfig
	tokens     int64
	stats      []MoEExpertStats
}

// NewMoEExpertImportanceTracker constructs an importance tracker for an MoE layer
// with numExperts experts and topK active experts per token.
func NewMoEExpertImportanceTracker(numExperts, topK int, cfg MoEExpertImportanceConfig) (*MoEExpertImportanceTracker, error) {
	if numExperts <= 0 || topK <= 0 || topK > numExperts {
		return nil, ErrMoEImportanceInvalidConfig
	}
	if math.IsNaN(cfg.SoftmaxWeight) || math.IsInf(cfg.SoftmaxWeight, 0) || cfg.SoftmaxWeight < 0 || cfg.SoftmaxWeight > 1 {
		return nil, ErrMoEImportanceInvalidConfig
	}
	stats := make([]MoEExpertStats, numExperts)
	for i := range stats {
		stats[i].ExpertIndex = i
	}
	return &MoEExpertImportanceTracker{
		numExperts: numExperts,
		topK:       topK,
		cfg:        cfg,
		stats:      stats,
	}, nil
}

// ObserveRouterLogits accumulates softmax probability mass across all experts
// for one token and increments RoutedTokens for the top-k selected experts.
func (t *MoEExpertImportanceTracker) ObserveRouterLogits(logits []float64) ([]int, error) {
	if len(logits) != t.numExperts {
		return nil, ErrMoEImportanceShapeMismatch
	}
	probs := stableSoftmax64(logits)
	for i, p := range probs {
		t.stats[i].SoftmaxMass += p
	}
	selected := topKIndices64(probs, t.topK)
	for _, idx := range selected {
		t.stats[idx].RoutedTokens++
	}
	t.tokens++
	return selected, nil
}

// ObserveRoutedActivation records the L2 norm of an expert's output activation
// for a routed token.
func (t *MoEExpertImportanceTracker) ObserveRoutedActivation(expert int, activation []float64) error {
	if expert < 0 || expert >= t.numExperts {
		return ErrMoEImportanceShapeMismatch
	}
	var sumSq float64
	for _, v := range activation {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return ErrMoEImportanceShapeMismatch
		}
		sumSq += v * v
	}
	t.stats[expert].ActivationL2Sum += math.Sqrt(sumSq)
	t.stats[expert].ActivationSamples++
	return nil
}

// ObserveToken records both router logits and any routed expert activations
// for a single calibration token.
func (t *MoEExpertImportanceTracker) ObserveToken(logits []float64, routedActivations map[int][]float64) error {
	if _, err := t.ObserveRouterLogits(logits); err != nil {
		return err
	}
	for expert, act := range routedActivations {
		if err := t.ObserveRoutedActivation(expert, act); err != nil {
			return err
		}
	}
	return nil
}

// Stats returns a copy of the per-expert accumulated statistics.
func (t *MoEExpertImportanceTracker) Stats() []MoEExpertStats {
	out := make([]MoEExpertStats, len(t.stats))
	copy(out, t.stats)
	return out
}

// Scores returns the combined importance score for each expert in [0, 1].
// Both accumulated router softmax mass and accumulated routed activation L2 norm
// are normalized by their respective layer maxima so neither scale dominates.
func (t *MoEExpertImportanceTracker) Scores() []float64 {
	scores := make([]float64, t.numExperts)
	var maxMass, maxAct float64
	for i := range t.stats {
		if t.stats[i].SoftmaxMass > maxMass {
			maxMass = t.stats[i].SoftmaxMass
		}
		if t.stats[i].ActivationL2Sum > maxAct {
			maxAct = t.stats[i].ActivationL2Sum
		}
	}
	wMass := t.cfg.SoftmaxWeight
	wAct := 1.0 - wMass
	for i := range t.stats {
		var normMass, normAct float64
		if maxMass > 0 {
			normMass = t.stats[i].SoftmaxMass / maxMass
		}
		if maxAct > 0 {
			normAct = t.stats[i].ActivationL2Sum / maxAct
		}
		scores[i] = wMass*normMass + wAct*normAct
	}
	return scores
}

// RankForRemoval returns pruneCount expert indices ordered from least important
// to most important. Ties are broken deterministically by lower expert index.
func (t *MoEExpertImportanceTracker) RankForRemoval(pruneCount int) ([]int, error) {
	if pruneCount < 0 || pruneCount > t.numExperts {
		return nil, ErrMoEImportancePruneCount
	}
	scores := t.Scores()
	order := make([]int, t.numExperts)
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(i, j int) bool {
		si, sj := scores[order[i]], scores[order[j]]
		if si != sj {
			return si < sj
		}
		return order[i] < order[j]
	})
	return order[:pruneCount], nil
}

// PruneMask returns a keep-mask of length numExperts where false marks the
// pruneCount least-important experts for removal.
func (t *MoEExpertImportanceTracker) PruneMask(pruneCount int) ([]bool, error) {
	remove, err := t.RankForRemoval(pruneCount)
	if err != nil {
		return nil, err
	}
	keep := make([]bool, t.numExperts)
	for i := range keep {
		keep[i] = true
	}
	for _, idx := range remove {
		keep[idx] = false
	}
	return keep, nil
}

func stableSoftmax64(logits []float64) []float64 {
	maxVal := logits[0]
	for _, v := range logits[1:] {
		if v > maxVal {
			maxVal = v
		}
	}
	probs := make([]float64, len(logits))
	var sum float64
	for i, v := range logits {
		e := math.Exp(v - maxVal)
		probs[i] = e
		sum += e
	}
	if sum > 0 {
		inv := 1.0 / sum
		for i := range probs {
			probs[i] *= inv
		}
	}
	return probs
}

func topKIndices64(vals []float64, k int) []int {
	idx := make([]int, len(vals))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(i, j int) bool {
		if vals[idx[i]] != vals[idx[j]] {
			return vals[idx[i]] > vals[idx[j]]
		}
		return idx[i] < idx[j]
	})
	return idx[:k]
}
