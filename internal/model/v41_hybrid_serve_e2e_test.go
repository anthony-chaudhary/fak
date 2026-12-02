package model

import (
	"errors"
	"math"
	"math/rand"
	"reflect"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute/hostiq"
)

// v41_hybrid_serve_e2e_test.go: end-to-end witnesses for the static hybrid placement decode
// path (ticket ds41-hybrid-serve-20261202, lane P3). Everything runs on the CPU pinned-slate
// fixture; no device is needed. The expert matrices are deterministic IQ2_XXS hostiq
// matrices, so the host path is exercised with real q8-contract arithmetic.

// v41HybridE2EMatrices returns deterministic hostiq expert matrices keyed by (layer, expert).
// The same seed gives the same weights, so two fixture builds see identical experts.
func v41HybridE2EMatrices(t *testing.T, m *Model) v41HostExpertMatsFunc {
	t.Helper()
	rng := rand.New(rand.NewSource(0x5e4f))
	H, I := m.Cfg.HiddenSize, m.Cfg.MoEIntermediateSize
	type trio struct{ g, u, d hostiq.Matrix }
	table := map[[2]int]trio{}
	for l := 0; l < m.Cfg.NumLayers; l++ {
		for e := 0; e < m.Cfg.NumExperts; e++ {
			table[[2]int{l, e}] = trio{
				g: hostiqRandMatrix(rng, hostiq.IQ2XXS, I, H),
				u: hostiqRandMatrix(rng, hostiq.IQ2XXS, I, H),
				d: hostiqRandMatrix(rng, hostiq.IQ2XXS, H, I),
			}
		}
	}
	return func(layer, expert int) (hostiq.Matrix, hostiq.Matrix, hostiq.Matrix, error) {
		tr, ok := table[[2]int{layer, expert}]
		if !ok {
			return hostiq.Matrix{}, hostiq.Matrix{}, hostiq.Matrix{}, errors.New("no host expert for layer/expert")
		}
		return tr.g, tr.u, tr.d, nil
	}
}

// v41HybridE2ERefKernel is an independent host reference for one routed expert. It uses the
// scalar hostiq row reference (RefQ8KRow) for every projection, not the pooled MulMatIDQ8
// kernel, so the comparison covers the kernel's integer math, the SwiGLU clamp, and the
// intermediate quantization. The input row is the production q8 contract row.
type v41HybridE2ERefKernel struct {
	mats  v41HostExpertMatsFunc
	limit float32
}

func (k v41HybridE2ERefKernel) ExpertForwardQ8(layer, expert int, x v41Q8Row) ([]float32, error) {
	gate, up, down, err := k.mats(layer, expert)
	if err != nil {
		return nil, err
	}
	qx, err := v41HybridQ8Blocks(x)
	if err != nil {
		return nil, err
	}
	ffn := gate.Rows
	rowDot := func(m hostiq.Matrix, r int, q []hostiq.Q8KBlock) float32 {
		rb := m.RowBytes()
		return hostiq.RefQ8KRow(m.Format, m.Raw[r*rb:(r+1)*rb], q)
	}
	h1 := make([]float32, ffn)
	for r := range h1 {
		g := rowDot(gate, r, qx)
		u := rowDot(up, r, qx)
		h1[r] = hostiq.SwiGLUClamped(g, u, k.limit)
	}
	qa, err := hostiq.QuantizeTokens(h1, 1, ffn)
	if err != nil {
		return nil, err
	}
	y := make([]float32, down.Rows)
	for r := range y {
		y[r] = rowDot(down, r, qa)
	}
	return y, nil
}

// v41HybridE2EDecode builds a fresh fixture, installs the placement and kernel when given,
// and runs a greedy decode. It returns the per-step logits and the model.
func v41HybridE2EDecode(t *testing.T, placement *V41StaticPlacementOutcome, kern func(*Model) v41HostQ8ExpertKernel, steps int) ([][]float32, *Model) {
	t.Helper()
	m := v41PinnedSlateFixture(t, false)
	if placement != nil {
		m.v41Hybrid = newV41HybridServeState(*placement, kern(m))
	}
	s := m.NewSession()
	defer s.Close()
	return v41RoutedLayerSteps(t, s, []int{1, 2, 3}, steps), m
}

func v41HybridE2EHostCalls() int64 {
	return v41HybridCounter(v41HybridVarHostCalls)
}

func v41HybridE2EFallbacks() int64 {
	return v41HybridCounter(v41HybridVarFallback+v41HybridReasonNoPlace) +
		v41HybridCounter(v41HybridVarFallback+v41HybridReasonNoKernel) +
		v41HybridCounter(v41HybridVarFallback+v41HybridReasonHostErr)
}

func v41HybridE2EAllHost(layers int) *V41StaticPlacementOutcome {
	p := &V41StaticPlacementOutcome{}
	for l := 0; l < layers; l++ {
		p.HostLayers = append(p.HostLayers, l)
	}
	return p
}

// TestV41HybridServeDecodeHostLayersMatchReference: with every layer forced host-placed, the
// 4-step greedy decode through the hostiq kernel is bit-identical to the same decode through
// the independent scalar reference kernel, the host path ran on every layer, and no fallback
// was taken. The hybrid output must also differ from the flag-off route, which proves the host
// path changes the decode rather than silently falling back.
// fak-test:justify why=contract when=changed:internal/model/**
// fak-test:runtime fast est=2s lane=default
func TestV41HybridServeDecodeHostLayersMatchReference(t *testing.T) {
	const steps = 4
	layers := 3

	// Flag-off control: the existing route, no hybrid state.
	t.Setenv(V41StaticPlacementEnvVar, "")
	control, _ := v41HybridE2EDecode(t, nil, nil, steps)
	t.Setenv(V41StaticPlacementEnvVar, "1")

	placement := v41HybridE2EAllHost(layers)
	fallbacks := v41HybridE2EFallbacks()
	hostBase := v41HybridE2EHostCalls()
	deviceBase := v41HybridCounter(v41HybridVarDeviceQ8)

	got, m := v41HybridE2EDecode(t, placement, func(m *Model) v41HostQ8ExpertKernel {
		return &hostiqExpertQ8Kernel{mats: v41HybridE2EMatrices(t, m), swigluLimit: float32(m.Cfg.SwigluLimit)}
	}, steps)
	if m.v41Hybrid == nil {
		t.Fatal("hybrid state not installed")
	}
	if d := v41HybridE2EHostCalls() - hostBase; d <= 0 {
		t.Fatalf("host_layer_calls delta=%d, host path did not run", d)
	}
	if d := v41HybridE2EFallbacks() - fallbacks; d != 0 {
		t.Fatalf("fallback delta=%d, every host layer must take the host path", d)
	}
	if d := v41HybridCounter(v41HybridVarDeviceQ8) - deviceBase; d != 0 {
		t.Fatalf("device_q8_calls delta=%d, device q8 dispatch is not wired", d)
	}

	ref, _ := v41HybridE2EDecode(t, placement, func(m *Model) v41HostQ8ExpertKernel {
		return v41HybridE2ERefKernel{mats: v41HybridE2EMatrices(t, m), limit: float32(m.Cfg.SwigluLimit)}
	}, steps)
	if !reflect.DeepEqual(got, ref) {
		t.Fatal("hybrid host decode differs from the scalar q8-contract reference")
	}
	if reflect.DeepEqual(got, control) {
		t.Fatal("hybrid host decode equals the flag-off route; the host path did not change the output")
	}
	for i, step := range got {
		for j, v := range step {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("step %d logit %d is not finite", i, j)
			}
		}
	}
}

// TestV41HybridServeMixedPlacementKeepsDeviceRoute: device-placed layers fall through to the
// existing route while host-placed layers take the q8 host path. The mixed decode is
// bit-identical to the same placement evaluated by the scalar reference kernel.
// fak-test:justify why=contract when=changed:internal/model/**
// fak-test:runtime fast est=1s lane=default
func TestV41HybridServeMixedPlacementKeepsDeviceRoute(t *testing.T) {
	t.Setenv(V41StaticPlacementEnvVar, "1")
	const steps = 3
	placement := &V41StaticPlacementOutcome{DeviceLayers: []int{1}, HostLayers: []int{0, 2}}

	hostBase := v41HybridE2EHostCalls()
	got, _ := v41HybridE2EDecode(t, placement, func(m *Model) v41HostQ8ExpertKernel {
		return &hostiqExpertQ8Kernel{mats: v41HybridE2EMatrices(t, m), swigluLimit: float32(m.Cfg.SwigluLimit)}
	}, steps)
	if d := v41HybridE2EHostCalls() - hostBase; d <= 0 {
		t.Fatalf("host_layer_calls delta=%d on a mixed placement with host layers", d)
	}
	ref, _ := v41HybridE2EDecode(t, placement, func(m *Model) v41HostQ8ExpertKernel {
		return v41HybridE2ERefKernel{mats: v41HybridE2EMatrices(t, m), limit: float32(m.Cfg.SwigluLimit)}
	}, steps)
	if !reflect.DeepEqual(got, ref) {
		t.Fatal("mixed placement decode differs from the scalar reference")
	}
}

// TestV41HybridServeFlagUnsetIsTrunk: with FAK_V41_STATIC_PLACEMENT unset, a decode is
// bit-identical whether or not hybrid state is installed, and no hybrid counter moves. With
// the flag set but no placement loaded, the decode also equals trunk and every layer counts as
// fallback_no_placement.
// fak-test:justify why=contract when=changed:internal/model/**
// fak-test:runtime fast est=2s lane=default
func TestV41HybridServeFlagUnsetIsTrunk(t *testing.T) {
	const steps = 4
	t.Setenv(V41StaticPlacementEnvVar, "")
	trunk, _ := v41HybridE2EDecode(t, nil, nil, steps)

	hostBase := v41HybridE2EHostCalls()
	fallbackBase := v41HybridCounter(v41HybridVarFallback + v41HybridReasonNoPlace)
	withState, _ := v41HybridE2EDecode(t, v41HybridE2EAllHost(3), func(m *Model) v41HostQ8ExpertKernel {
		return &hostiqExpertQ8Kernel{mats: v41HybridE2EMatrices(t, m), swigluLimit: float32(m.Cfg.SwigluLimit)}
	}, steps)
	if !reflect.DeepEqual(trunk, withState) {
		t.Fatal("flag unset with hybrid state installed changed the decode")
	}
	if d := v41HybridE2EHostCalls() - hostBase; d != 0 {
		t.Fatalf("flag unset moved host_layer_calls by %d", d)
	}
	if d := v41HybridCounter(v41HybridVarFallback+v41HybridReasonNoPlace) - fallbackBase; d != 0 {
		t.Fatalf("flag unset moved fallback_no_placement by %d", d)
	}

	t.Setenv(V41StaticPlacementEnvVar, "1")
	noState, _ := v41HybridE2EDecode(t, nil, nil, steps)
	if !reflect.DeepEqual(trunk, noState) {
		t.Fatal("flag set without a placement changed the decode")
	}
}
