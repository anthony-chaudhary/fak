package quantmatrix

import "testing"

func TestModelOptNMMagnitudePatternSearch(t *testing.T) {
	t.Parallel()

	weights := []float64{
		0.1, -3.0, 0.2, 2.0,
		5.0, 0.5, -4.0, -0.1,
	}
	masked, keep, err := SearchNMMagnitudeMask(weights, 2, 4)
	if err != nil {
		t.Fatalf("SearchNMMagnitudeMask error: %v", err)
	}
	wantKeep := []bool{
		false, true, false, true,
		true, false, true, false,
	}
	for i := range wantKeep {
		if keep[i] != wantKeep[i] {
			t.Fatalf("keep[%d] = %v, want %v (keep=%v)", i, keep[i], wantKeep[i], keep)
		}
		if keep[i] && masked[i] != weights[i] {
			t.Fatalf("masked[%d] = %v, want %v", i, masked[i], weights[i])
		}
		if !keep[i] && masked[i] != 0 {
			t.Fatalf("masked[%d] = %v, want 0", i, masked[i])
		}
	}
	if _, _, err := SearchNMMagnitudeMask(weights, 5, 4); err == nil {
		t.Fatal("expected error for N > M")
	}
}
