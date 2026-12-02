package model

import (
	"errors"
	"testing"
)

// fakeV41DeviceQ8 is a CPU stand-in for the device dispatcher. It records every call and
// returns Rows*Hidden sums filled with the sum of pick weights, so tests can see the layer
// went through one dispatch and got its output back.
type fakeV41DeviceQ8 struct {
	calls []v41DeviceQ8Call
	err   error
}

func (f *fakeV41DeviceQ8) DispatchRoutedQ8(call v41DeviceQ8Call) ([]float32, error) {
	f.calls = append(f.calls, call)
	if f.err != nil {
		return nil, f.err
	}
	var w float32
	for _, p := range call.Picks {
		w += p.Weight
	}
	out := make([]float32, call.Rows*call.Hidden)
	for i := range out {
		out[i] = w
	}
	return out, nil
}

func TestV41DeviceQ8RefusalDecision(t *testing.T) {
	ok := v41DeviceQ8Call{Rows: 2, K: 3, Hidden: 512,
		Picks: make([]v41HybridPick, 6), X: make([]float32, 1024)}
	if r := v41DeviceQ8Refusal(true, ok); r != "" {
		t.Fatalf("two-row call refused: %q", r)
	}
	cases := []struct {
		name  string
		bound bool
		call  v41DeviceQ8Call
		want  string
	}{
		{"unbound", false, ok, v41HybridReasonNoDispatcher},
		{"no picks", true, v41DeviceQ8Call{Rows: 1, K: 0, Hidden: 512}, v41HybridReasonNoPicks},
		{"hidden not block multiple", true, v41DeviceQ8Call{Rows: 1, K: 1, Hidden: 300,
			Picks: make([]v41HybridPick, 1), X: make([]float32, 300)}, v41HybridReasonHidden},
		{"short X", true, v41DeviceQ8Call{Rows: 1, K: 1, Hidden: 512,
			Picks: make([]v41HybridPick, 1), X: make([]float32, 256)}, v41HybridReasonBadShape},
		{"nan weight", true, v41DeviceQ8Call{Rows: 1, K: 1, Hidden: 512,
			Picks: []v41HybridPick{{Expert: 1, Weight: float32(0) / float32(zeroF32())}}, X: make([]float32, 512)}, v41HybridReasonNonFinite},
	}
	for _, c := range cases {
		if got := v41DeviceQ8Refusal(c.bound, c.call); got != c.want {
			t.Errorf("%s: reason=%q want %q", c.name, got, c.want)
		}
	}
}

// zeroF32 returns zero through a function so the NaN in the nan-weight case is not constant-folded away.
func zeroF32() float32 { return 0 }

func TestV41HybridDeviceRoutedGateCountersAndError(t *testing.T) {
	const dim = 512
	t.Setenv(V41StaticPlacementEnvVar, "1")
	t.Setenv(V41Q8ContractEnvVar, "1")
	hidden := make([]float32, dim)
	picks := []routePick{{expert: 3, weight: 0.25}, {expert: 9, weight: 0.5}}
	placement := V41StaticPlacementOutcome{DeviceLayers: []int{0}, HostLayers: []int{5}}

	m := &Model{}
	m.Cfg.HiddenSize = dim
	// No state installed: nothing handled, no panic.
	if _, handled, _ := m.v41HybridDeviceRouted(0, hidden, picks); handled {
		t.Fatal("nil hybrid state must not handle the layer")
	}
	m.v41Hybrid = newV41HybridServeState(placement, nil)

	// Host-placed layer belongs to the host hook: not handled here, not counted here.
	if _, handled, _ := m.v41HybridDeviceRouted(5, hidden, picks); handled {
		t.Fatal("host layer must not take the device route")
	}

	// Device layer, no dispatcher bound: counted fallback, existing route kept.
	noDisp := v41HybridCounter(v41HybridVarFallback + v41HybridReasonNoDispatcher)
	if _, handled, _ := m.v41HybridDeviceRouted(0, hidden, picks); handled {
		t.Fatal("unbound dispatcher must fall back")
	}
	if got := v41HybridCounter(v41HybridVarFallback+v41HybridReasonNoDispatcher) - noDisp; got != 1 {
		t.Fatalf("fallback_no_device_dispatcher delta=%d want 1", got)
	}

	// Bound: one dispatch for all picks of the layer, output returned, counter advances.
	fake := &fakeV41DeviceQ8{}
	m.bindV41DeviceQ8(fake)
	dev := v41HybridCounter(v41HybridVarDeviceQ8)
	out, handled, err := m.v41HybridDeviceRouted(0, hidden, picks)
	if err != nil || !handled {
		t.Fatalf("device route handled=%v err=%v", handled, err)
	}
	if len(fake.calls) != 1 || fake.calls[0].K != 2 || fake.calls[0].Layer != 0 || fake.calls[0].Rows != 1 {
		t.Fatalf("dispatch calls=%+v want one call K=2 layer=0 rows=1", fake.calls)
	}
	if len(out) != dim || out[0] != 0.75 {
		t.Fatalf("output width=%d out[0]=%v want %d and 0.75", len(out), out[0], dim)
	}
	if got := v41HybridCounter(v41HybridVarDeviceQ8) - dev; got != 1 {
		t.Fatalf("device_q8_calls delta=%d want 1", got)
	}

	// A non-finite weight is refused before the dispatcher sees it.
	bad := []routePick{{expert: 1, weight: float32(zeroF32() / zeroF32())}}
	if _, handled, _ := m.v41HybridDeviceRouted(0, hidden, bad); handled || len(fake.calls) != 1 {
		t.Fatalf("nonfinite weight reached the dispatcher handled=%v calls=%d", handled, len(fake.calls))
	}

	// A dispatch error is returned, not swallowed.
	fake.err = errors.New("device lost")
	if _, handled, err := m.v41HybridDeviceRouted(0, hidden, picks); !handled || !errors.Is(err, ErrV41HybridRouting) {
		t.Fatalf("dispatch error handled=%v err=%v want handled and ErrV41HybridRouting", handled, err)
	}

	// Flag off: nothing handled even with a dispatcher bound.
	t.Setenv(V41Q8ContractEnvVar, "")
	fake.err = nil
	if _, handled, _ := m.v41HybridDeviceRouted(0, hidden, picks); handled {
		t.Fatal("q8 contract off must not take the device route")
	}
}
