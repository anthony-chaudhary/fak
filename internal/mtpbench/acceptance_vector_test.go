package mtpbench

import (
	"errors"
	"math"
	"testing"
)

func TestB13AcceptanceVectorInvariantAndSummary(t *testing.T) {
	t.Run("valid_arbitrary_depth_vector", func(t *testing.T) {
		vec := AcceptanceVector{
			AcceptLengths: []int{4, 2, 7, 1, 5},
			EmittedTokens: 19,
			MaxDepth:      8,
		}
		sum, err := SummarizeAcceptanceVector(vec)
		if err != nil {
			t.Fatalf("SummarizeAcceptanceVector failed: %v", err)
		}
		if sum.Cycles != 5 || sum.EmittedTokens != 19 {
			t.Fatalf("summary = %+v, want Cycles=5 EmittedTokens=19", sum)
		}
		if math.Abs(sum.Mean-3.8) > 1e-9 {
			t.Fatalf("Mean = %v, want 3.8", sum.Mean)
		}
		if sum.Min != 1 || sum.Max != 7 {
			t.Fatalf("Min/Max = %d/%d, want 1/7", sum.Min, sum.Max)
		}
		if sum.Histogram[7] != 1 || sum.Histogram[4] != 1 {
			t.Fatalf("unexpected histogram: %+v", sum.Histogram)
		}
	})

	t.Run("rejects_sum_mismatch", func(t *testing.T) {
		vec := AcceptanceVector{
			AcceptLengths: []int{3, 3, 2},
			EmittedTokens: 9,
		}
		err := vec.Validate()
		if !errors.Is(err, ErrAcceptanceSumMismatch) {
			t.Fatalf("err = %v, want ErrAcceptanceSumMismatch", err)
		}
	})

	t.Run("rejects_empty_and_out_of_bounds", func(t *testing.T) {
		if err := (AcceptanceVector{}).Validate(); !errors.Is(err, ErrEmptyAcceptanceVector) {
			t.Fatalf("empty err = %v, want ErrEmptyAcceptanceVector", err)
		}
		neg := AcceptanceVector{AcceptLengths: []int{2, -1}, EmittedTokens: 1}
		if err := neg.Validate(); !errors.Is(err, ErrInvalidAcceptanceLength) {
			t.Fatalf("negative err = %v, want ErrInvalidAcceptanceLength", err)
		}
		over := AcceptanceVector{AcceptLengths: []int{2, 5}, EmittedTokens: 7, MaxDepth: 4}
		if err := over.Validate(); !errors.Is(err, ErrInvalidAcceptanceLength) {
			t.Fatalf("over-depth err = %v, want ErrInvalidAcceptanceLength", err)
		}
	})

	t.Run("tracker_records_and_seals", func(t *testing.T) {
		tr, err := NewAcceptanceTracker(0)
		if err != nil {
			t.Fatalf("NewAcceptanceTracker failed: %v", err)
		}
		for _, n := range []int{1, 5, 3} {
			if err := tr.RecordCycle(n); err != nil {
				t.Fatalf("RecordCycle(%d) failed: %v", n, err)
			}
		}
		vec, err := tr.Vector()
		if err != nil {
			t.Fatalf("Vector failed: %v", err)
		}
		if vec.EmittedTokens != 9 || len(vec.AcceptLengths) != 3 {
			t.Fatalf("vec = %+v, want EmittedTokens=9 len=3", vec)
		}
	})
}
