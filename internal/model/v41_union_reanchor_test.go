package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41UnionRunTriples builds one triple per run with a distinct expert per run, so adjacent
// runs never share weight handles. Each row gets its own input key and a distinct input.
func v41UnionRunTriples(t *testing.T, H, I int, runs []int) ([][3]compute.Tensor, [][]float32, []float32) {
	t.Helper()
	var triples [][3]compute.Tensor
	for k, n := range runs {
		e := v41UnionExpert(t, H, I, 0x5100+k*16)
		for range n {
			triples = append(triples, e)
		}
	}
	inputs := make([][]float32, len(triples))
	weights := make([]float32, len(triples))
	for r := range inputs {
		inputs[r] = make([]float32, H)
		for i := range inputs[r] {
			inputs[r][i] = float32((r*29+i*11)%17-8) / 16
		}
		weights[r] = float32(r+1) / 8
	}
	return triples, inputs, weights
}

// fak-test:runtime fast est=800ms lane=default
func TestGroupedUnionOffersMidChunkRuns(t *testing.T) {
	const H, I = 256, 256
	m := &Model{Cfg: Config{HiddenSize: H, MoEIntermediateSize: I}}
	// Runs of 2, 3, 5 and 9: each run is offered at its own start, so none declines as
	// current_ne_chunkstart. Remainders: 3 -> 2+1, 5 -> 4+1, 9 -> 8+1.
	triples, inputs, weights := v41UnionRunTriples(t, H, I, []int{2, 3, 5, 9})
	want := v41UnionRun(t, newV41GroupedCohortWitness(), m, triples, inputs, weights)

	before := v41GroupedPathSnapshot()
	present := newV41UnionGroupWitness(true)
	got := v41UnionRun(t, present, m, triples, inputs, weights)
	after := v41GroupedPathSnapshot()

	if d := after["union_decline_current_ne_chunkstart"] - before["union_decline_current_ne_chunkstart"]; d != 0 {
		t.Fatalf("current_ne_chunkstart declines=%d, want 0", d)
	}
	// Union chunks: 2 (run 2), 2 (run 3), 4 (run 5), 8 (run 9) -> four chunks, one grouped
	// projection per weight each.
	if d := after["union_chunks"] - before["union_chunks"]; d != 4 {
		t.Fatalf("union chunks=%d, want 4", d)
	}
	if present.totalProjects() != 12 {
		t.Fatalf("grouped projections=%d, want 12 (four chunks x gate/up/down)", present.totalProjects())
	}
	for r := range got {
		if !v41SameBits(got[r], want[r]) {
			t.Fatalf("row %d differs bitwise from union-off", r)
		}
	}
}

// A run of three gives union 2 and a rows_lt2 singleton; the next run must still be offered.
// fak-test:runtime fast est=500ms lane=default
func TestGroupedUnionRemainderDoesNotPoisonRun(t *testing.T) {
	const H, I = 256, 256
	m := &Model{Cfg: Config{HiddenSize: H, MoEIntermediateSize: I}}
	triples, inputs, weights := v41UnionRunTriples(t, H, I, []int{3, 3})
	want := v41UnionRun(t, newV41GroupedCohortWitness(), m, triples, inputs, weights)

	before := v41GroupedPathSnapshot()
	present := newV41UnionGroupWitness(true)
	got := v41UnionRun(t, present, m, triples, inputs, weights)
	after := v41GroupedPathSnapshot()

	if d := after["union_chunks"] - before["union_chunks"]; d != 2 {
		t.Fatalf("union chunks=%d, want 2 (one per run of three)", d)
	}
	if d := after["union_decline_current_ne_chunkstart"] - before["union_decline_current_ne_chunkstart"]; d != 0 {
		t.Fatalf("current_ne_chunkstart declines=%d, want 0", d)
	}
	if d := after["union_decline_rows_lt2"] - before["union_decline_rows_lt2"]; d != 2 {
		t.Fatalf("rows_lt2 singletons=%d, want 2", d)
	}
	for r := range got {
		if !v41SameBits(got[r], want[r]) {
			t.Fatalf("row %d differs bitwise from union-off", r)
		}
	}
}

// A run-scoped decline (dtype, here: env on with a backend that refuses the grouped
// projections) is counted once per run, touches no state, and leaves the output equal to
// the per-row arm. Rows after the declined run head are not re-probed.
// fak-test:runtime fast est=500ms lane=default
func TestGroupedUnionDeclineAtomic(t *testing.T) {
	t.Setenv("FAK_CUDA_V41_GROUPED_UNION", "on")
	const H, I = 256, 256
	m := &Model{Cfg: Config{HiddenSize: H, MoEIntermediateSize: I}}
	triples, inputs, weights := v41UnionRunTriples(t, H, I, []int{5, 3})
	want := v41UnionRun(t, newV41GroupedCohortWitness(), m, triples, inputs, weights)

	before := v41GroupedPathSnapshot()
	declined := newV41UnionGroupWitness(false)
	got := v41UnionRun(t, declined, m, triples, inputs, weights)
	after := v41GroupedPathSnapshot()

	if declined.totalProjects() != 0 || declined.gathers != 0 {
		t.Fatalf("declined union made calls: projects=%d gathers=%d, want 0/0", declined.totalProjects(), declined.gathers)
	}
	if d := after["union_decline_dtype"] - before["union_decline_dtype"]; d != 2 {
		t.Fatalf("dtype declines=%d, want 2 (one per run, not per row)", d)
	}
	if d := after["union_decline_current_ne_chunkstart"] - before["union_decline_current_ne_chunkstart"]; d != 0 {
		t.Fatalf("current_ne_chunkstart declines=%d, want 0", d)
	}
	if d := after["union_chunks"] - before["union_chunks"]; d != 0 {
		t.Fatalf("union chunks=%d after a declined run, want 0", d)
	}
	for r := range got {
		if !v41SameBits(got[r], want[r]) {
			t.Fatalf("row %d differs bitwise from union-off after decline", r)
		}
	}
}

// Decode outputs are byte-equal between union on (host numerics) and off for every tile
// width the remainder logic produces: 8 (run of 9), 4 (run of 5), 2 (run of 2 and 3).
// fak-test:runtime fast est=800ms lane=default
func TestGroupedUnionBitIdentityVsOff(t *testing.T) {
	const H, I = 256, 256
	m := &Model{Cfg: Config{HiddenSize: H, MoEIntermediateSize: I}}
	triples, inputs, weights := v41UnionRunTriples(t, H, I, []int{9, 5, 3, 2, 1})
	off := v41UnionRun(t, newV41GroupedCohortWitness(), m, triples, inputs, weights)
	on := v41UnionRun(t, newV41UnionGroupWitness(true), m, triples, inputs, weights)
	if len(on) != len(off) {
		t.Fatalf("returned %d rows, want %d", len(on), len(off))
	}
	for r := range on {
		if !v41SameBits(on[r], off[r]) {
			t.Fatalf("row %d differs bitwise between union on and off", r)
		}
	}
}
