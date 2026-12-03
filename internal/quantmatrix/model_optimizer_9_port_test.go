package quantmatrix

import (
	"math"
	"testing"
)

func TestModelOptimizer9ClampMonotonicMidpath(t *testing.T) {
	// Unsorted samples with a slight non-monotonic dip at 0.75 and negative noise at 0.0.
	raw := []MidpathSample{
		{Alpha: 0.75, Loss: 0.35},
		{Alpha: 0.0, Loss: -0.02},
		{Alpha: 0.50, Loss: 0.40},
		{Alpha: 1.0, Loss: 0.80},
		{Alpha: 0.25, Loss: 0.10},
	}
	clamped, err := ClampMonotonicMidpath(raw)
	if err != nil {
		t.Fatalf("ClampMonotonicMidpath failed: %v", err)
	}
	if len(clamped) != 5 {
		t.Fatalf("expected 5 samples, got %d", len(clamped))
	}
	if clamped[0].Loss != 0 {
		t.Fatalf("expected negative loss clamped to 0, got %v", clamped[0].Loss)
	}
	// At alpha=0.75, loss must be clamped up to 0.40 (from alpha=0.50).
	if math.Abs(clamped[3].Loss-0.40) > 1e-12 {
		t.Fatalf("expected monotonic clamp to 0.40 at alpha=0.75, got %v", clamped[3].Loss)
	}
}

func TestModelOptimizer9FlatZeroStillScoresMidpath(t *testing.T) {
	// Flat KL at alpha=0, positive damage at interior midpath points.
	samples := []MidpathSample{
		{Alpha: 0.0, Loss: 0.0},
		{Alpha: 0.25, Loss: 0.05},
		{Alpha: 0.50, Loss: 0.20},
		{Alpha: 0.75, Loss: 0.45},
		{Alpha: 1.0, Loss: 0.80},
	}
	score, _, err := ScoreShapleyMidpath(samples)
	if err != nil {
		t.Fatalf("ScoreShapleyMidpath failed: %v", err)
	}
	if score <= 0.25 || score >= 0.30 {
		t.Fatalf("expected trapezoidal midpath integral ~0.275, got %v", score)
	}
}

func TestModelOptimizer9RankAndBudgetAllocation(t *testing.T) {
	// Sensitive layer 0 vs insensitive layer 1 under 6-bit average budget.
	layer0, err := RankFormatsByShapley([]FormatCandidateInput{
		{
			Format:        "INT4",
			BitsPerWeight: 4,
			Samples:       []MidpathSample{{0, 0}, {0.5, 0.8}, {1.0, 1.6}},
		},
		{
			Format:        "FP8",
			BitsPerWeight: 8,
			Samples:       []MidpathSample{{0, 0}, {0.5, 0.05}, {1.0, 0.1}},
		},
	})
	if err != nil {
		t.Fatalf("RankFormatsByShapley layer 0 failed: %v", err)
	}
	layer1, err := RankFormatsByShapley([]FormatCandidateInput{
		{
			Format:        "INT4",
			BitsPerWeight: 4,
			Samples:       []MidpathSample{{0, 0}, {0.5, 0.04}, {1.0, 0.08}},
		},
		{
			Format:        "FP8",
			BitsPerWeight: 8,
			Samples:       []MidpathSample{{0, 0}, {0.5, 0.01}, {1.0, 0.02}},
		},
	})
	if err != nil {
		t.Fatalf("RankFormatsByShapley layer 1 failed: %v", err)
	}

	chosen, totalScore, err := AllocateFormatsUnderBudget([][]FormatCandidateScore{layer0, layer1}, 6.0)
	if err != nil {
		t.Fatalf("AllocateFormatsUnderBudget failed: %v", err)
	}
	if layer0[chosen[0]].Format != "FP8" || layer1[chosen[1]].Format != "INT4" {
		t.Fatalf("expected FP8 for sensitive layer 0 and INT4 for layer 1, got %s and %s",
			layer0[chosen[0]].Format, layer1[chosen[1]].Format)
	}
	if totalScore >= 0.2 {
		t.Fatalf("expected low total score after allocating FP8 to sensitive layer, got %v", totalScore)
	}
}
