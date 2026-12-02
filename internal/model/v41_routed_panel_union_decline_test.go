package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41UnionNoPanelBackend exposes only the cohort, status, row-log and grouped interfaces.
// Its method set lacks the four V4.1 panel interfaces, so the union arm must decline with
// no_swiglu_panel and the cohort must produce the per-row bits.
type v41UnionNoPanelBackend struct {
	compute.Backend
	compute.V41DeferredStatusBackend
	compute.V41RoutedExpertGroupBackend
	compute.V41RowLogBackend
}

// fak-test:runtime fast est=300ms lane=default
func TestV41RoutedExpertGroupUnionDeclinesWithoutPanelInterfaces(t *testing.T) {
	const H, I = 256, 256
	m := &Model{Cfg: Config{HiddenSize: H, MoEIntermediateSize: I}}
	a := v41UnionExpert(t, H, I, 0x4701)
	triples := [][3]compute.Tensor{a, a, a, a}
	inputs := make([][]float32, len(triples))
	weights := make([]float32, len(triples))
	for r := range inputs {
		inputs[r] = make([]float32, H)
		for i := range inputs[r] {
			inputs[r][i] = float32((r*17+i*5)%11-5) / 8
		}
		weights[r] = float32(r+1) / 4
	}

	want := v41UnionRun(t, newV41GroupedCohortWitness(), m, triples, inputs, weights)

	present := newV41UnionGroupWitness(true)
	hidden := v41UnionNoPanelBackend{Backend: present, V41DeferredStatusBackend: present,
		V41RoutedExpertGroupBackend: present, V41RowLogBackend: present}
	before := v41GroupedPathSnapshot()["union_decline_no_swiglu_panel"]
	got := v41UnionRun(t, hidden, m, triples, inputs, weights)
	after := v41GroupedPathSnapshot()["union_decline_no_swiglu_panel"]

	if after <= before {
		t.Fatalf("union_decline_no_swiglu_panel did not advance (before=%d after=%d)", before, after)
	}
	if present.totalProjects() != 0 {
		t.Fatalf("declined union arm issued %d grouped projections, want 0", present.totalProjects())
	}
	if len(got) != len(want) {
		t.Fatalf("returned %d rows, want %d", len(got), len(want))
	}
	for r := range got {
		if !v41SameBits(got[r], want[r]) {
			t.Fatalf("row %d differs bitwise from the control arm after decline", r)
		}
	}
}
