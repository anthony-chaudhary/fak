package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41PrefillUnionQ2Witness admits the union arm for an all-Q2_K expert. The pinned slate pairs
// Q2_K gate/up with Q3_K down, which the union arm declines by design, so the fixture below
// makes all three projections Q2_K and the witness admits that dtype only.
type v41PrefillUnionQ2Witness struct {
	*v41UnionGroupWitness
}

func (b *v41PrefillUnionQ2Witness) V41RoutedExpertGroupAvailable(dtype compute.Dtype, rows int) bool {
	return dtype == compute.Q2_K && rows >= 2 && rows <= 8
}

// v41PrefillUnionFixture pins layer 0 expert 0 to all-Q2_K gate/up/down handles.
func v41PrefillUnionFixture(t *testing.T) *Model {
	t.Helper()
	m := v41PinnedSlateFixture(t, false)
	H, I := m.Cfg.HiddenSize, m.Cfg.MoEIntermediateSize
	down := layerName(0, "ffn.experts.0.w2.weight")
	m.kqw[down] = q2kFixtureTensor(H, I, 0x41c1)
	delete(m.manifest, down)
	return m
}

// v41PrefillUnionInputs builds BF16-widened cold-prefill rows; admission declines any other rows.
func v41PrefillUnionInputs(H, tokens int) [][]float32 {
	in := make([][]float32, tokens)
	for tok := range in {
		in[tok] = make([]float32, H)
		for i := range in[tok] {
			in[tok][i] = v41RoundBF16(float32((tok*31+i*7)%13-6) / 16)
		}
	}
	return in
}

// v41PrefillUnionPicks routes every token to expert 0 with a distinct pick weight.
func v41PrefillUnionPicks(tokens int) [][]routePick {
	picks := make([][]routePick, tokens)
	for tok := range picks {
		picks[tok] = []routePick{{expert: 0, weight: float32(tok+1) / 64}}
	}
	return picks
}

// v41PrefillUnionContract drives the real cold-prefill contraction through a session on b.
func v41PrefillUnionContract(t *testing.T, m *Model, b compute.Backend, inputs [][]float32, picks [][]routePick) [][]float32 {
	t.Helper()
	s, err := m.NewBackendSessionChecked(b)
	if err != nil {
		t.Fatal(err)
	}
	scope := s.beginBackendExecution()
	defer scope.finish()
	defer s.closeBackendOwned()
	out := make([][]float32, len(picks))
	st := &v41ForwardState{callbackOwner: s}
	if err := m.v41ContractRoutedGrouped(0, inputs, picks, &v41ProjScratch{}, m.Cfg, out, st); err != nil {
		t.Fatalf("cold-prefill contraction: %v", err)
	}
	return out
}

// Env on: a 32-row same-expert cold cohort runs grouped projections and every row matches the
// historical per-row arm bit for bit. Env off: the grouped arm never engages.
// fak-test:runtime fast est=2s lane=default
func TestV41PrefillUnionBitIdenticalToHistoricalArm(t *testing.T) {
	const tokens = 32
	m := v41PrefillUnionFixture(t)
	inputs, picks := v41PrefillUnionInputs(m.Cfg.HiddenSize, tokens), v41PrefillUnionPicks(tokens)

	t.Setenv("FAK_CUDA_V41_GROUPED_UNION", "")
	offBackend := &v41PrefillUnionQ2Witness{newV41UnionGroupWitness(true)}
	before := v41GroupedPathSnapshot()
	want := v41PrefillUnionContract(t, m, offBackend, inputs, picks)
	after := v41GroupedPathSnapshot()
	if d := v41GroupedPathDelta(before, after, "union_projections"); d != 0 {
		t.Fatalf("union_projections delta=%d with env off, want 0", d)
	}

	// Union alone does not engage the cohort: its arm dispatches the device SwiGLU and BF16
	// publish seams, so both must be opted in explicitly.
	t.Setenv("FAK_CUDA_V41_GROUPED_UNION", "on")
	t.Setenv("FAK_CUDA_V41_BF16_PUBLISH", "on")
	t.Setenv("FAK_CUDA_V41_ROUTED_SWIGLU", "on")
	onBackend := &v41PrefillUnionQ2Witness{newV41UnionGroupWitness(true)}
	before = v41GroupedPathSnapshot()
	got := v41PrefillUnionContract(t, m, onBackend, inputs, picks)
	after = v41GroupedPathSnapshot()
	if d := v41GroupedPathDelta(before, after, "union_projections"); d <= 0 {
		t.Fatalf("union_projections delta=%d with env on, want > 0", d)
	}
	if len(got) != len(want) {
		t.Fatalf("returned %d rows, want %d", len(got), len(want))
	}
	for r := range got {
		if !v41SameBits(got[r], want[r]) {
			t.Fatalf("row %d differs bitwise from the historical per-row arm", r)
		}
	}
}

// Regression pin: a handoff never combines with union options in the cohort runner.
// fak-test:runtime fast est=100ms lane=default
func TestV41RunExpertCohortRejectsHandoffWithOptions(t *testing.T) {
	m := &Model{Cfg: Config{HiddenSize: 4, MoEIntermediateSize: 4}}
	s := &Session{M: m}
	var stage string
	var failed bool
	inputs := [][]float32{make([]float32, 4), make([]float32, 4)}
	_, err := s.v41RunExpertCohortInputs(nil, compute.Tensor{}, compute.Tensor{}, compute.Tensor{}, inputs, []float32{1, 1}, 0, 0, &stage, &failed, &v41ExpertCohortOptions{}, &v41RoutedOutputHandoff{}, nil)
	if err != errV41ExpertResult {
		t.Fatalf("handoff with options err=%v, want errV41ExpertResult", err)
	}
}
