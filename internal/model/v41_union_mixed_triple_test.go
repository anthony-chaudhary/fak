package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41MixedGroupWitness admits a chosen i-quant dtype set for the grouped projection. Its
// projection is the union witness's per-row MatMul loop, so a grouped projection and a per-row
// projection both reduce exactly as the control arm's MatMul, bit for bit.
type v41MixedGroupWitness struct {
	*v41UnionGroupWitness
	admit map[compute.Dtype]bool
}

func (b *v41MixedGroupWitness) V41RoutedExpertGroupAvailable(dtype compute.Dtype, rows int) bool {
	return b.admit[dtype] && rows >= 2 && rows <= 8
}

// v41MixedKinds maps each i-quant dtype under test to its kQuant kind for raw byte generation.
var v41MixedKinds = map[compute.Dtype]kQuantKind{
	compute.IQ2_XXS: kindIQ2XXS,
	compute.IQ2_XS:  kindIQ2XS,
	compute.IQ1_M:   kindIQ1M,
}

// v41MixedProjection builds one native i-quant weight of dtype dt with shape [out,in].
func v41MixedProjection(dt compute.Dtype, out, in int, seed uint64) compute.Tensor {
	return compute.NewRawIQ(compute.Default(), dt, []int{out, in}, makeIQ12Raw(v41MixedKinds[dt], out, in, seed))
}

// v41MixedExpert builds one expert whose gate, up and down projections carry the given dtypes.
func v41MixedExpert(H, I int, dts [3]compute.Dtype, seed uint64) [3]compute.Tensor {
	return [3]compute.Tensor{
		v41MixedProjection(dts[0], I, H, seed),
		v41MixedProjection(dts[1], I, H, seed+1),
		v41MixedProjection(dts[2], H, I, seed+2),
	}
}

// v41MixedRows returns n identical-triple rows plus their inputs and weights.
func v41MixedRows(triple [3]compute.Tensor, n, H int) ([][3]compute.Tensor, [][]float32, []float32) {
	triples := make([][3]compute.Tensor, n)
	inputs := make([][]float32, n)
	weights := make([]float32, n)
	for r := range triples {
		triples[r] = triple
		inputs[r] = make([]float32, H)
		for i := range inputs[r] {
			inputs[r][i] = float32((r*29+i*11)%15-7) / 16
		}
		weights[r] = float32(r+1) / 8
	}
	return triples, inputs, weights
}

// projectionCounters snapshots the union per-projection counters and the grouped totals.
func projectionCounters() map[string]int64 {
	return v41GroupedPathSnapshot()
}

// Mixed triples stay bit-identical to the per-row arm for every admission pattern: all three
// grouped, one projection per row, and none admitted (the chunk declines and runs per row).
// fak-test:runtime fast est=500ms lane=default
func TestV41UnionMixedTripleBitIdenticalPerProjection(t *testing.T) {
	const H, I = 256, 256
	m := &Model{Cfg: Config{HiddenSize: H, MoEIntermediateSize: I}}
	mixed := v41MixedExpert(H, I, [3]compute.Dtype{compute.IQ2_XXS, compute.IQ1_M, compute.IQ2_XS}, 0x5101)
	admits := map[string]map[compute.Dtype]bool{
		"all":          {compute.IQ2_XXS: true, compute.IQ2_XS: true, compute.IQ1_M: true},
		"iq1m_per_row": {compute.IQ2_XXS: true, compute.IQ2_XS: true},
		"none":         {},
	}
	for name, admit := range admits {
		for _, n := range []int{2, 4, 8} {
			triples, inputs, weights := v41MixedRows(mixed, n, H)
			control := newV41GroupedCohortWitness()
			want := v41UnionRun(t, control, m, triples, inputs, weights)

			present := &v41MixedGroupWitness{v41UnionGroupWitness: newV41UnionGroupWitness(true), admit: admit}
			got := v41UnionRun(t, present, m, triples, inputs, weights)
			if len(got) != len(want) {
				t.Fatalf("%s rows=%d: returned %d rows, want %d", name, n, len(got), len(want))
			}
			for r := range got {
				if !v41SameBits(got[r], want[r]) {
					t.Fatalf("%s rows=%d: row %d differs bitwise from the per-row arm", name, n, r)
				}
			}
		}
	}
}

// Each per-row projection increments its own union counter exactly once per chunk, and the
// grouped projections count through union_projections as before.
// fak-test:runtime fast est=300ms lane=default
func TestV41UnionPerProjectionCountersAttributeEachFallback(t *testing.T) {
	const H, I = 256, 256
	m := &Model{Cfg: Config{HiddenSize: H, MoEIntermediateSize: I}}
	cases := []struct {
		name    string
		triple  [3]compute.Dtype
		admit   map[compute.Dtype]bool
		perRow  string
		grouped int64
	}{
		{"gate_per_row", [3]compute.Dtype{compute.IQ1_M, compute.IQ2_XXS, compute.IQ2_XXS}, map[compute.Dtype]bool{compute.IQ2_XXS: true}, "gate", 2},
		{"up_per_row", [3]compute.Dtype{compute.IQ2_XXS, compute.IQ1_M, compute.IQ2_XXS}, map[compute.Dtype]bool{compute.IQ2_XXS: true}, "up", 2},
		{"down_per_row", [3]compute.Dtype{compute.IQ2_XXS, compute.IQ2_XXS, compute.IQ1_M}, map[compute.Dtype]bool{compute.IQ2_XXS: true}, "down", 2},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			triple := v41MixedExpert(H, I, c.triple, 0x5201)
			triples, inputs, weights := v41MixedRows(triple, 8, H)
			before := projectionCounters()
			present := &v41MixedGroupWitness{v41UnionGroupWitness: newV41UnionGroupWitness(true), admit: c.admit}
			v41UnionRun(t, present, m, triples, inputs, weights)
			after := projectionCounters()
			for _, kind := range []string{"gate", "up", "down"} {
				key := "union_projection_per_row_" + kind
				want := int64(0)
				if kind == c.perRow {
					want = 1
				}
				if d := after[key] - before[key]; d != want {
					t.Fatalf("%s delta=%d, want %d", key, d, want)
				}
			}
			if d := after["union_projections"] - before["union_projections"]; d != c.grouped {
				t.Fatalf("union_projections delta=%d, want %d (grouped projections only)", d, c.grouped)
			}
		})
	}
}

// A chunk whose three projections are all refused declines before any upload, dispatch or
// record: no grouped projection runs, no union chunk is counted, and the output matches the
// per-row arm bit for bit.
// fak-test:runtime fast est=300ms lane=default
func TestV41UnionDeclinedChunkTouchesNothing(t *testing.T) {
	const H, I = 256, 256
	m := &Model{Cfg: Config{HiddenSize: H, MoEIntermediateSize: I}}
	triple := v41MixedExpert(H, I, [3]compute.Dtype{compute.IQ1_M, compute.IQ2_XS, compute.IQ1_M}, 0x5301)
	triples, inputs, weights := v41MixedRows(triple, 8, H)
	want := v41UnionRun(t, newV41GroupedCohortWitness(), m, triples, inputs, weights)

	before := projectionCounters()
	present := &v41MixedGroupWitness{v41UnionGroupWitness: newV41UnionGroupWitness(true), admit: map[compute.Dtype]bool{}}
	got := v41UnionRun(t, present, m, triples, inputs, weights)
	after := projectionCounters()
	if p := present.totalProjects(); p != 0 {
		t.Fatalf("declined chunk ran %d grouped projections", p)
	}
	if d := after["union_chunks"] - before["union_chunks"]; d != 0 {
		t.Fatalf("declined chunk counted as a union chunk: delta=%d", d)
	}
	for _, kind := range []string{"gate", "up", "down"} {
		if d := after["union_projection_per_row_"+kind] - before["union_projection_per_row_"+kind]; d != 0 {
			t.Fatalf("declined chunk counted a per-row %s projection: delta=%d", kind, d)
		}
	}
	for r := range got {
		if !v41SameBits(got[r], want[r]) {
			t.Fatalf("row %d differs bitwise after decline", r)
		}
	}
}
