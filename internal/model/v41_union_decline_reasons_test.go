package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// fak-test:runtime fast est=20ms lane=default
func TestV41UnionSupportDeclineClassifiesEachRefusal(t *testing.T) {
	cases := []struct {
		name  string
		env   string
		dtype compute.Dtype
		rows  int
		want  v41UnionDecline
	}{
		{"env_off", "", compute.IQ2_XXS, 2, v41UnionDeclineEnvOff},
		{"dtype", "on", compute.Q4_K, 2, v41UnionDeclineDtype},
		{"iq1m_admitted", "on", compute.IQ1_M, 2, v41UnionDeclineNilBackend},
		{"iq2xs_admitted", "on", compute.IQ2_XS, 2, v41UnionDeclineNilBackend},
		{"rows_zero", "on", compute.IQ2_XXS, 0, v41UnionDeclineRowsOutOfRange},
		{"rows_over_ceiling", "on", compute.IQ2_XXS, v41GroupedMaxRows + 1, v41UnionDeclineRowsOutOfRange},
		{"nil_backend", "on", compute.IQ2_XXS, 2, v41UnionDeclineNilBackend},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			t.Setenv("FAK_CUDA_V41_GROUPED_UNION", c.env)
			if got := v41UnionSupportDecline(c.dtype, c.rows); got != c.want {
				t.Fatalf("decline=%d want=%d", got, c.want)
			}
		})
	}
}

// fak-test:runtime fast est=20ms lane=default
func TestV41UnionDeclinedCountsExactlyOneReason(t *testing.T) {
	before := v41GroupedPathSnapshot()
	if v41UnionDeclined(true, v41UnionDeclineCurrentNeChunkStart) {
		t.Fatal("declined helper must return false")
	}
	after := v41GroupedPathSnapshot()
	var total int64
	for key := range after {
		if len(key) > len("union_decline_") && key[:len("union_decline_")] == "union_decline_" {
			total += after[key] - before[key]
		}
	}
	if total != 1 || after["union_decline_current_ne_chunkstart"]-before["union_decline_current_ne_chunkstart"] != 1 {
		t.Fatalf("decline delta total=%d, want exactly one current_ne_chunkstart", total)
	}
	if v41UnionDeclined(false, v41UnionDeclineTilePresent) {
		t.Fatal("non-union decline must return false")
	}
	if d := v41GroupedPathSnapshot()["union_decline_tile_present"] - before["union_decline_tile_present"]; d != 0 {
		t.Fatalf("non-union decline counted: %d", d)
	}
}
