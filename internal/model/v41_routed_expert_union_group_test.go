package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41UnionGroupWitness adds the grouped-union capability to the grouped cohort witness.
// Project loops the CPU reference MatMul one row at a time, so each row's output equals the
// per-row arm bit for bit, while the counters record one call per (weight, projection).
// Gather delegates to the witness row-log gather. Supported=false keeps the interface
// present but declines admission, which must leave the cohort on the per-row arm.
type v41UnionGroupWitness struct {
	*v41GroupedCohortWitness
	supported bool
	projects  map[compute.Buffer]int
	gathers   int
}

func newV41UnionGroupWitness(supported bool) *v41UnionGroupWitness {
	return &v41UnionGroupWitness{v41GroupedCohortWitness: newV41GroupedCohortWitness(), supported: supported, projects: map[compute.Buffer]int{}}
}

func (b *v41UnionGroupWitness) V41RoutedExpertGroupAvailable(dtype compute.Dtype, rows int) bool {
	return b.supported && dtype == compute.Q4_K && rows >= 2 && rows <= 8
}

func (b *v41UnionGroupWitness) V41RoutedExpertGroupProject(w, x compute.Tensor, rows int) (compute.Tensor, error) {
	b.projects[w.Buf()]++
	be := b.v41HalSeamBackend.Backend
	in := append([]float32(nil), be.Read(x)...)
	width := len(in) / rows
	out := make([]float32, 0, rows*w.Shape[0])
	for r := 0; r < rows; r++ {
		row := be.Upload(compute.NewF32(compute.Default(), []int{width}, in[r*width:(r+1)*width]), compute.F32)
		y := be.MatMul(w, row)
		out = append(out, be.Read(y)...)
		be.Free(y)
		be.Free(row)
	}
	return be.Upload(compute.NewF32(compute.Default(), []int{rows, w.Shape[0]}, out), compute.F32), nil
}

func (b *v41UnionGroupWitness) V41RoutedExpertGroupGather(spans []compute.V41RowSpan, width int) (compute.Tensor, error) {
	b.gathers++
	return b.V41RowLogGather(spans, width)
}

func (b *v41UnionGroupWitness) totalProjects() int {
	n := 0
	for _, c := range b.projects {
		n += c
	}
	return n
}

// v41UnionExpert builds one expert's gate/up/down handles, each a distinct live buffer.
func v41UnionExpert(t *testing.T, H, I, seed int) [3]compute.Tensor {
	return [3]compute.Tensor{
		compute.NewQ4K(compute.Default(), []int{I, H}, buildRawQ4K(t, I, H, seed)),
		compute.NewQ4K(compute.Default(), []int{I, H}, buildRawQ4K(t, I, H, seed+1)),
		compute.NewQ4K(compute.Default(), []int{H, I}, buildRawQ4K(t, H, I, seed+2)),
	}
}

// v41UnionRun drives the cohort with union options: one triple and one input key per row.
func v41UnionRun[B interface {
	compute.Backend
	compute.V41DeferredStatusBackend
}](t *testing.T, be B, m *Model, triples [][3]compute.Tensor, inputs [][]float32, weights []float32) [][]float32 {
	t.Helper()
	s := &Session{M: m, Backend: be}
	opts := &v41ExpertCohortOptions{triples: triples, inputKeys: make([]int, len(triples))}
	for i := range opts.inputKeys {
		opts.inputKeys[i] = i
	}
	var stage string
	var failed bool
	got, err := s.v41RunExpertCohortSelected(be, triples[0][0], triples[0][1], triples[0][2], inputs, weights, 2, 0, &stage, &failed, opts)
	if err != nil || failed {
		t.Fatalf("union cohort rows=%d: err=%v failed=%t", len(triples), err, failed)
	}
	return got
}

// Scenario: eight rows on expert A, four on expert B, one singleton on expert C.
// fak-test:runtime fast est=500ms lane=default
func TestV41RoutedExpertGroupUnionBitIdenticalToPerRowArm(t *testing.T) {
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

	// Absent interface: the union arm declines and every row takes the per-row path.
	control := newV41GroupedCohortWitness()
	want := v41UnionRun(t, control, m, triples, inputs, weights)

	present := newV41UnionGroupWitness(true)
	got := v41UnionRun(t, present, m, triples, inputs, weights)

	if len(got) != len(want) {
		t.Fatalf("returned %d rows, want %d", len(got), len(want))
	}
	for r := range got {
		if !v41SameBits(got[r], want[r]) {
			t.Fatalf("row %d differs bitwise from the per-row arm", r)
		}
	}
	// Non-vacuity: the union arm engaged for the 8- and 4-row runs (3 projections each).
	if p := present.totalProjects(); p != 6 {
		t.Fatalf("group projections=%d, want 6 (two runs x gate/up/down)", p)
	}
	// The singleton tail keeps the scalar kernel: gate, up and down, one MatMul each.
	if len(present.matmulInputs) != 3 {
		t.Fatalf("scalar MatMul count=%d on the union arm, want 3 (singleton tail only)", len(present.matmulInputs))
	}
}

// A run of eight rows sharing one expert is one grouped chunk: one projection per weight.
// fak-test:runtime fast est=300ms lane=default
func TestV41RoutedExpertGroupUnionProjectsOncePerRun(t *testing.T) {
	const H, I = 256, 256
	m := &Model{Cfg: Config{HiddenSize: H, MoEIntermediateSize: I}}
	a := v41UnionExpert(t, H, I, 0x4401)
	triples := make([][3]compute.Tensor, 8)
	inputs := make([][]float32, 8)
	weights := make([]float32, 8)
	for r := range triples {
		triples[r] = a
		inputs[r] = make([]float32, H)
		for i := range inputs[r] {
			inputs[r][i] = float32((r*17+i*5)%11-5) / 16
		}
		weights[r] = float32(r+1) / 8
	}
	present := newV41UnionGroupWitness(true)
	v41UnionRun(t, present, m, triples, inputs, weights)
	if len(present.projects) != 3 || present.totalProjects() != 3 {
		t.Fatalf("projections=%v, want exactly one call for each of gate, up and down", present.projects)
	}
	for _, w := range a {
		if present.projects[w.Buf()] != 1 {
			t.Fatalf("weight projected %d times, want 1", present.projects[w.Buf()])
		}
	}
	if len(present.matmulInputs) != 0 {
		t.Fatalf("per-row MatMul ran %d times on the grouped arm, want 0", len(present.matmulInputs))
	}
}

// When the capability declines, the union arm must make no group calls and match the control.
// fak-test:runtime fast est=300ms lane=default
func TestV41RoutedExpertGroupUnionUnsupportedMakesNoGroupCalls(t *testing.T) {
	const H, I = 256, 256
	m := &Model{Cfg: Config{HiddenSize: H, MoEIntermediateSize: I}}
	a, b := v41UnionExpert(t, H, I, 0x4501), v41UnionExpert(t, H, I, 0x4601)
	triples := [][3]compute.Tensor{a, a, a, a, b, b, b, b}
	inputs := make([][]float32, len(triples))
	weights := make([]float32, len(triples))
	for r := range inputs {
		inputs[r] = make([]float32, H)
		for i := range inputs[r] {
			inputs[r][i] = float32((r*13+i*3)%9-4) / 16
		}
		weights[r] = float32(r+1) / 8
	}
	want := v41UnionRun(t, newV41GroupedCohortWitness(), m, triples, inputs, weights)

	declined := newV41UnionGroupWitness(false)
	got := v41UnionRun(t, declined, m, triples, inputs, weights)
	if declined.totalProjects() != 0 || declined.gathers != 0 {
		t.Fatalf("declined group made calls: projects=%d gathers=%d, want 0/0", declined.totalProjects(), declined.gathers)
	}
	for r := range got {
		if !v41SameBits(got[r], want[r]) {
			t.Fatalf("row %d differs bitwise from the per-row arm", r)
		}
	}
}
