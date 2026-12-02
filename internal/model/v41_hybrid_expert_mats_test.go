package model

import (
	"errors"
	"math"
	"math/rand"
	"reflect"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute/hostiq"
)

// v41_hybrid_expert_mats_test.go: witnesses for the production host expert matrix provider
// (ticket ds41-hybrid-serve-20261202, lane P2 fix W1). The routed expert bytes come from the
// model's own store, not from a test matrix table. The pinned-slate fixture keeps its Engram,
// attention and router; only its routed experts are re-stored as the GGUF IQ formats the host
// kernel admits (gate IQ2_XXS, up IQ2_XS, down IQ1_M), so the host path computes real experts.

// v41HybridKQuantKind maps a hostiq format to the resident k-quant kind that carries its bytes.
func v41HybridKQuantKind(t *testing.T, f hostiq.Format) kQuantKind {
	t.Helper()
	switch f {
	case hostiq.IQ2XXS:
		return kindIQ2XXS
	case hostiq.IQ2XS:
		return kindIQ2XS
	case hostiq.IQ1M:
		return kindIQ1M
	}
	t.Fatalf("no k-quant kind for format %v", f)
	return 0
}

// v41HybridIQSlate is the pinned-slate fixture with every routed expert projection stored in
// the resident k-quant store as an admitted IQ format. Gate is IQ2_XXS, up is IQ2_XS and down
// is IQ1_M, so the witness covers all three formats in one decode.
func v41HybridIQSlate(t *testing.T) *Model {
	t.Helper()
	m := v41PinnedSlateFixture(t, false)
	rng := rand.New(rand.NewSource(0x1b2c))
	H, I := m.Cfg.HiddenSize, m.Cfg.MoEIntermediateSize
	put := func(name string, f hostiq.Format, rows, cols int) {
		mt := hostiqRandMatrix(rng, f, rows, cols)
		m.kqw[name] = &kQuantTensor{
			out: rows, in: cols, nblk: cols / hostiq.BlockWeights,
			kind: v41HybridKQuantKind(t, f), raw: mt.Raw,
		}
	}
	for l := 0; l < m.Cfg.NumLayers; l++ {
		for e := 0; e < m.Cfg.NumExperts; e++ {
			stem := "ffn.experts." + itoa(e)
			put(layerName(l, stem+".w1.weight"), hostiq.IQ2XXS, I, H)
			put(layerName(l, stem+".w3.weight"), hostiq.IQ2XS, I, H)
			put(layerName(l, stem+".w2.weight"), hostiq.IQ1M, H, I)
		}
	}
	return m
}

// v41HybridIQDecode runs a greedy decode on a fresh IQ slate with every layer host-placed. The
// kernel is the production one (ref=false) or the scalar q8-contract reference over the same
// provider (ref=true). It returns the logits and the model.
func v41HybridIQDecode(t *testing.T, steps int, ref bool) ([][]float32, *Model) {
	t.Helper()
	m := v41HybridIQSlate(t)
	var kern v41HostQ8ExpertKernel
	if ref {
		kern = v41HybridE2ERefKernel{mats: m.v41HybridExpertMats(), limit: float32(m.Cfg.SwigluLimit)}
	} else {
		kern = m.v41HybridHostKernel()
	}
	m.v41Hybrid = newV41HybridServeState(*v41HybridE2EAllHost(m.Cfg.NumLayers), kern)
	s := m.NewSession()
	defer s.Close()
	return v41RoutedLayerSteps(t, s, []int{1, 2, 3}, steps), m
}

// TestV41HybridExpertMatsAliasResidentBytes: the provider's matrices alias the model's own
// expert bytes at the expert's offset. Nothing is copied, so the host kernel reads the same
// memory the loader holds.
// fak-test:justify why=contract when=changed:internal/model/**
// fak-test:runtime fast est=1s lane=default
func TestV41HybridExpertMatsAliasResidentBytes(t *testing.T) {
	m := v41HybridIQSlate(t)
	gate, up, down, err := m.v41HybridExpertMats()(1, 2)
	if err != nil {
		t.Fatal(err)
	}
	stem := "ffn.experts.2"
	for i, pair := range []struct {
		mt   hostiq.Matrix
		name string
	}{
		{gate, layerName(1, stem+".w1.weight")},
		{up, layerName(1, stem+".w3.weight")},
		{down, layerName(1, stem+".w2.weight")},
	} {
		qt := m.kqw[pair.name]
		if len(pair.mt.Raw) != len(qt.raw) || &pair.mt.Raw[0] != &qt.raw[0] {
			t.Fatalf("matrix %d does not alias the resident bytes of %s", i, pair.name)
		}
	}
	if gate.Format != hostiq.IQ2XXS || up.Format != hostiq.IQ2XS || down.Format != hostiq.IQ1M {
		t.Fatalf("formats gate=%v up=%v down=%v, want IQ2_XXS IQ2_XS IQ1_M", gate.Format, up.Format, down.Format)
	}
}

// TestV41HybridExpertMatsRefusesNonIQFormat: the pinned slate's native Q2_K and Q3_K experts are
// not a hostiq format. The provider refuses them with the typed routing error rather than
// reading the bytes as IQ blocks.
// fak-test:justify why=contract when=changed:internal/model/**
// fak-test:runtime fast est=1s lane=default
func TestV41HybridExpertMatsRefusesNonIQFormat(t *testing.T) {
	m := v41PinnedSlateFixture(t, false)
	_, _, _, err := m.v41HybridExpertMats()(0, 0)
	if !errors.Is(err, ErrV41HybridRouting) {
		t.Fatalf("Q2_K/Q3_K expert err=%v, want ErrV41HybridRouting", err)
	}
}

// TestV41HybridServeProviderMatchesReference: the production host kernel, fed by the model's own
// expert bytes, decodes every layer on the host path. host_layer_calls moves, no layer falls
// back to no_host_kernel, and the decode is bit-identical to the scalar q8-contract reference
// over the same provider.
// fak-test:justify why=contract when=changed:internal/model/**
// fak-test:runtime fast est=3s lane=default
func TestV41HybridServeProviderMatchesReference(t *testing.T) {
	const steps = 4
	t.Setenv(V41StaticPlacementEnvVar, "1")

	hostBase := v41HybridE2EHostCalls()
	noKernelBase := v41HybridCounter(v41HybridVarFallback + v41HybridReasonNoKernel)
	got, _ := v41HybridIQDecode(t, steps, false)
	if d := v41HybridE2EHostCalls() - hostBase; d <= 0 {
		t.Fatalf("host_layer_calls delta=%d, the host path did not run", d)
	}
	if d := v41HybridCounter(v41HybridVarFallback+v41HybridReasonNoKernel) - noKernelBase; d != 0 {
		t.Fatalf("fallback_no_host_kernel delta=%d, the provider must supply every host layer", d)
	}

	ref, _ := v41HybridIQDecode(t, steps, true)
	if !reflect.DeepEqual(got, ref) {
		t.Fatal("provider-backed host decode differs from the scalar q8-contract reference")
	}
	for i, step := range got {
		for j, v := range step {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("step %d logit %d is not finite", i, j)
			}
		}
	}
}
