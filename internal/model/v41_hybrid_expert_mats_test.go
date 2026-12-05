package model

import (
	"errors"
	"math"
	"math/rand"
	"reflect"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute/hostiq"
)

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

// fak-test:justify why=contract when=changed:internal/model/**
// fak-test:runtime fast est=1s lane=default
func TestV41HybridExpertMatsRefusesNonIQFormat(t *testing.T) {
	m := v41PinnedSlateFixture(t, false)
	_, _, _, err := m.v41HybridExpertMats()(0, 0)
	if !errors.Is(err, ErrV41HybridRouting) {
		t.Fatalf("Q2_K/Q3_K expert err=%v, want ErrV41HybridRouting", err)
	}
}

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
