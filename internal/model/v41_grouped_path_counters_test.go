package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func v41GroupedPathDelta(before, after map[string]int64, key string) int64 {
	return after[key] - before[key]
}

// fak-test:runtime fast est=500ms lane=default
func TestV41GroupedPathCountersEngageUnionArm(t *testing.T) {
	const H, I = 256, 256
	m := &Model{Cfg: Config{HiddenSize: H, MoEIntermediateSize: I}}
	a, b, c := v41UnionExpert(t, H, I, 0x4101), v41UnionExpert(t, H, I, 0x4201), v41UnionExpert(t, H, I, 0x4301)
	var triples [][3]compute.Tensor
	for range 8 {
		triples = append(triples, a)
	}
	for range 4 {
		triples = append(triples, b)
	}
	triples = append(triples, c)
	n := len(triples)
	inputs := make([][]float32, n)
	weights := make([]float32, n)
	for r := range inputs {
		inputs[r] = make([]float32, H)
		for i := range inputs[r] {
			inputs[r][i] = float32((r*31+i*7)%13-6) / 16
		}
		weights[r] = float32(r+1) / 8
	}

	before := v41GroupedPathSnapshot()
	present := newV41UnionGroupWitness(true)
	v41UnionRun(t, present, m, triples, inputs, weights)
	after := v41GroupedPathSnapshot()

	if d := v41GroupedPathDelta(before, after, "union_projections"); d != 6 {
		t.Fatalf("union_projections delta=%d, want 6", d)
	}
	if d := v41GroupedPathDelta(before, after, "union_chunks"); d != 2 {
		t.Fatalf("union_chunks delta=%d, want 2", d)
	}
	if d := v41GroupedPathDelta(before, after, "union_decline_rows_lt2"); d != 1 {
		t.Fatalf("union_decline_rows_lt2 delta=%d, want 1 (singleton tail)", d)
	}
	if d := v41GroupedPathDelta(before, after, "per_row_matmul"); d != 3 {
		t.Fatalf("per_row_matmul delta=%d, want 3 (singleton tail gate/up/down)", d)
	}
	if d := v41GroupedPathDelta(before, after, "historical_chunks"); d != 0 {
		t.Fatalf("historical_chunks delta=%d, want 0 on the union arm", d)
	}
}

// fak-test:runtime fast est=500ms lane=default
func TestV41GroupedPathCountersRecordEnvOffDecline(t *testing.T) {
	t.Setenv("FAK_CUDA_V41_GROUPED_UNION", "")
	const H, I = 256, 256
	m := &Model{Cfg: Config{HiddenSize: H, MoEIntermediateSize: I}}
	a := v41UnionExpert(t, H, I, 0x4101)
	triples := make([][3]compute.Tensor, 8)
	inputs := make([][]float32, len(triples))
	weights := make([]float32, len(triples))
	for r := range triples {
		triples[r] = a
		inputs[r] = make([]float32, H)
		for i := range inputs[r] {
			inputs[r][i] = float32((r*31+i*7)%13-6) / 16
		}
		weights[r] = 0.25
	}

	before := v41GroupedPathSnapshot()
	v41UnionRun(t, newV41UnionGroupWitness(false), m, triples, inputs, weights)
	after := v41GroupedPathSnapshot()

	if d := v41GroupedPathDelta(before, after, "union_projections"); d != 0 {
		t.Fatalf("union_projections delta=%d with the arm unsupported, want 0", d)
	}
	if d := v41GroupedPathDelta(before, after, "union_decline_env_off"); d == 0 {
		t.Fatalf("union_decline_env_off delta=0, want a recorded decline with the env gate off")
	}
}
