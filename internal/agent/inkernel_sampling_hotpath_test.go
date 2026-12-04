package agent

import (
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
)

func TestHotPathSamplingGreedyLowestFiniteLogit(t *testing.T) {
	logits := []float32{float32(math.Inf(-1)), -math.MaxFloat32, -math.MaxFloat32}
	var workspace samplerWorkspace
	if got := sampleLogitsCoinWS(logits, 0, 0, 0, 0, &workspace); got != 1 || workspace.nonFinite {
		t.Fatalf("got token %d, non-finite %t, want first selectable token 1", got, workspace.nonFinite)
	}
}

func TestHotPathSamplingTopKOneArgmaxDistribution(t *testing.T) {
	previous := samplerArgmaxPredicateEnabled
	t.Cleanup(func() { samplerArgmaxPredicateEnabled = previous })
	samplerArgmaxPredicateEnabled = true

	for _, test := range []struct {
		name  string
		prime bool
	}{
		{name: "fresh"},
		{name: "reused", prime: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			var workspace samplerWorkspace
			if test.prime {
				_, err := sampleLogitsWithPenaltyDistributionWS([]float32{4, 2, 0}, 1, 0, 0, 0, nil, 0, 0, nil, &workspace)
				if err != nil {
					t.Fatal(err)
				}
			}
			row, err := sampleLogitsWithPenaltyDistributionWS([]float32{0, 2}, 1, 0, 1, 0, nil, 0, 0, nil, &workspace)
			if err != nil {
				t.Fatal(err)
			}
			if row.Mass != 1 || len(row.Weights) != 2 || row.Weights[0] != 0 || row.Weights[1] != 1 {
				t.Fatalf("got mass %g and weights %v, want mass 1 and weights [0 1]", row.Mass, row.Weights)
			}
		})
	}
}

func TestHotPathSamplingOpposingBiasAndPenaltyPreserveLogit(t *testing.T) {
	logits := []float32{1e-8, 5e-9}
	bias := model.LogitBias{0: 2}
	var workspace samplerWorkspace
	got := sampleLogitsWithPenaltyCoinWS(logits, 0, 0, 0, bias, 0, 2, []int32{1, 0}, 0, &workspace)
	if got != 0 || workspace.nonFinite {
		t.Fatalf("got token %d, non-finite %t, want token 0 after the score adjustments cancel", got, workspace.nonFinite)
	}
}
