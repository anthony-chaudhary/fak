package quantmatrix

import (
	"math"
	"testing"
)

func TestModelOptimizer2CodebookChoiceSearch(t *testing.T) {
	// Two groups of size 2; correlated off-diagonal Hessian couples groups.
	weights := []float64{1.8, -1.7, 0.4, 0.5}
	hessian := []float64{
		4.0, 0.5, 1.2, 0.0,
		0.5, 4.0, 0.0, 0.8,
		1.2, 0.0, 2.0, 0.3,
		0.0, 0.8, 0.3, 2.0,
	}
	codebook := [][]float64{
		{1.0, -1.0},
		{1.0, 1.0},
		{0.25, 0.25},
		{-1.0, 1.0},
	}

	res, err := GGMLCodebookChoiceSearch(weights, hessian, codebook, 2, 2)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(res.Indices) != 2 {
		t.Fatalf("expected 2 group indices, got %d", len(res.Indices))
	}
	if res.Indices[0] != 0 || res.Indices[1] != 2 {
		t.Fatalf("expected indices [0, 2], got %v", res.Indices)
	}
	if res.FinalLoss > res.InitialLoss+1e-12 {
		t.Fatalf("expected refinement not to worsen loss: initial=%v final=%v", res.InitialLoss, res.FinalLoss)
	}
	if math.Abs(res.Scale-1.75) > 0.3 {
		t.Fatalf("expected refined scale near 1.75, got %v", res.Scale)
	}
}

func TestModelOptimizer2Validation(t *testing.T) {
	codebook := [][]float64{{1, -1}}
	if _, err := GGMLCodebookChoiceSearch(nil, nil, codebook, 2, 2); err == nil {
		t.Fatal("expected error for empty weights")
	}
	if _, err := GGMLCodebookChoiceSearch([]float64{1, 2, 3}, make([]float64, 9), codebook, 2, 2); err == nil {
		t.Fatal("expected error for non-divisible groupSize")
	}
	if _, err := GGMLCodebookChoiceSearch([]float64{1, 2}, []float64{1, 0, 0}, codebook, 2, 2); err == nil {
		t.Fatal("expected error for bad hessian length")
	}
	if _, err := GGMLCodebookChoiceSearch([]float64{1, 2}, []float64{1, 0, 0, 1}, [][]float64{{1}}, 2, 2); err == nil {
		t.Fatal("expected error for bad codebook entry length")
	}
}
