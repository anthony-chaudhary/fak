package quantmatrix

import (
	"math"
	"testing"
)

func TestModelOptIMatrixSecondMoment(t *testing.T) {
	t.Parallel()

	acc, err := NewIMatrixAccumulator(4)
	if err != nil {
		t.Fatalf("NewIMatrixAccumulator error: %v", err)
	}
	if err := acc.Observe([]float64{
		10, 0.1, 0.1, 0.1,
		10, 0.1, 0.1, 0.1,
	}); err != nil {
		t.Fatalf("Observe error: %v", err)
	}
	imp := acc.SecondMoment()
	if math.Abs(imp[0]-100.0) > 1e-9 || math.Abs(imp[1]-0.01) > 1e-9 {
		t.Fatalf("unexpected importance: %v", imp)
	}

	// Column 0 has small weight 0.35 but huge importance (100); column 3 is an unimportant outlier (10.0).
	weights := []float64{0.35, 0.2, 0.1, 10.0}
	deqImp, scaleImp, err := QuantizeWithIMatrix(weights, imp, 4, 40)
	if err != nil {
		t.Fatalf("QuantizeWithIMatrix error: %v", err)
	}
	deqUnif, _, err := QuantizeWithIMatrix(weights, []float64{1, 1, 1, 1}, 4, 40)
	if err != nil {
		t.Fatalf("QuantizeWithIMatrix uniform error: %v", err)
	}
	errImp := math.Abs(deqImp[0] - weights[0])
	errUnif := math.Abs(deqUnif[0] - weights[0])
	if errImp > errUnif+1e-9 || scaleImp <= 0 {
		t.Fatalf("expected imatrix to preserve high-importance col 0 at least as well: imp=%v unif=%v", errImp, errUnif)
	}
}
