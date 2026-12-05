package model

import (
	"fmt"
	"math"
	"sort"
)

type v4RouteError struct {
	Field  string
	Reason string
}

func (e *v4RouteError) Error() string {
	return fmt.Sprintf("model: DeepSeek V4 route %s: %s", e.Field, e.Reason)
}

func v4ScoredRoute(logits, correctionBias []float32, topK int, routeScale float32) ([]routePick, error) {
	if len(logits) == 0 {
		return nil, &v4RouteError{Field: "logits", Reason: "empty"}
	}
	if len(correctionBias) != 0 && len(correctionBias) != len(logits) {
		return nil, &v4RouteError{Field: "correction_bias", Reason: fmt.Sprintf("width %d does not match logits width %d", len(correctionBias), len(logits))}
	}
	if topK <= 0 || topK > len(logits) {
		return nil, &v4RouteError{Field: "top_k", Reason: fmt.Sprintf("%d outside [1,%d]", topK, len(logits))}
	}
	if !finite32(routeScale) || routeScale <= 0 {
		return nil, &v4RouteError{Field: "route_scale", Reason: fmt.Sprintf("must be finite and positive, got %g", routeScale)}
	}

	raw := make([]float32, len(logits))
	choice := make([]float32, len(logits))
	for i, z := range logits {
		if !finite32(z) {
			return nil, &v4RouteError{Field: "logits", Reason: fmt.Sprintf("non-finite value at expert %d", i)}
		}
		// max(z,0)+log1p(exp(-abs(z))) is softplus without overflow.
		zf := float64(z)
		softplus := math.Max(zf, 0) + math.Log1p(math.Exp(-math.Abs(zf)))
		score := float32(math.Sqrt(softplus))
		if !finite32(score) {
			return nil, &v4RouteError{Field: "logits", Reason: fmt.Sprintf("non-finite score at expert %d", i)}
		}
		raw[i] = score
		choice[i] = score
		if len(correctionBias) != 0 {
			bias := correctionBias[i]
			if !finite32(bias) {
				return nil, &v4RouteError{Field: "correction_bias", Reason: fmt.Sprintf("non-finite value at expert %d", i)}
			}
			choice[i] += bias
			if !finite32(choice[i]) {
				return nil, &v4RouteError{Field: "selection_score", Reason: fmt.Sprintf("non-finite value at expert %d", i)}
			}
		}
	}

	indices := v4TopKIndices(choice, topK)

	picks := make([]routePick, topK)
	var sum float32
	for i := 0; i < topK; i++ {
		expert := indices[i]
		picks[i] = routePick{expert: expert, weight: raw[expert]}
		sum += raw[expert]
	}
	if !finite32(sum) || sum <= 0 {
		return nil, &v4RouteError{Field: "normalization", Reason: fmt.Sprintf("selected score sum must be finite and positive, got %g", sum)}
	}
	for i := range picks {
		picks[i].weight = picks[i].weight / sum * routeScale
		if !finite32(picks[i].weight) {
			return nil, &v4RouteError{Field: "weight", Reason: fmt.Sprintf("non-finite result for expert %d", picks[i].expert)}
		}
	}
	return picks, nil
}

var v4BitonicTopK bool

func SetV4BitonicTopK(on bool) { v4BitonicTopK = on }

func v4BitonicTopKEnabled() bool { return v4BitonicTopK }

func v4TopKIndices(choice []float32, k int) []int {
	ref := func() []int {
		indices := make([]int, len(choice))
		for i := range indices {
			indices[i] = i
		}
		sort.SliceStable(indices, func(i, j int) bool {
			return choice[indices[i]] > choice[indices[j]]
		})
		return indices
	}
	if k <= 0 || k > len(choice) {
		return ref()
	}
	if !v4BitonicTopKEnabled() {
		return ref()
	}
	indices := v4PartialTopKIndices(choice, k)
	if len(indices) != k {
		return ref()
	}
	for _, idx := range indices {
		if idx < 0 || idx >= len(choice) {
			return ref()
		}
	}
	return indices
}

func finite32(v float32) bool {
	return math.Float32bits(v)&0x7f800000 != 0x7f800000
}

func Finite32(v float32) bool { return finite32(v) }

// v4HashRouteUnsupported gives the first three V4 layers an explicit refusal
// until the pinned tid2eid table is connected to the live token path.
func v4HashRouteUnsupported(layer int) error {
	return &v4RouteError{Field: "hash_layer", Reason: fmt.Sprintf("layer %d requires token-to-expert tid2eid routing", layer)}
}
