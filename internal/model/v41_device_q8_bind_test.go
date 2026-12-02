package model

import "testing"

// TestV41DeviceQ8BindLayersRoutesByResidency drives the binding with a fake dispatcher. Device
// layer 0 is fully pinned and takes the device route; device layer 2 has a non-resident projection
// and keeps the existing route with a counted reason; host layer 5 never takes the device route.
func TestV41DeviceQ8BindLayersRoutesByResidency(t *testing.T) {
	const dim = 512
	t.Setenv(V41StaticPlacementEnvVar, "1")
	t.Setenv(V41Q8ContractEnvVar, "1")
	hidden := make([]float32, dim)
	picks := []routePick{{expert: 3, weight: 0.25}, {expert: 9, weight: 0.5}}
	placement := V41StaticPlacementOutcome{DeviceLayers: []int{0, 2}, HostLayers: []int{5}}

	m := &Model{}
	m.Cfg.HiddenSize = dim
	m.v41Hybrid = newV41HybridServeState(placement, nil)

	resident := map[string]bool{"l0.gate": true, "l0.up": true, "l0.down": true, "l2.gate": true}
	keys := map[int][]string{
		0: {"l0.gate", "l0.up", "l0.down"},
		2: {"l2.gate", "l2.up"},
	}
	fake := &fakeV41DeviceQ8{}
	missing := m.bindV41DeviceQ8Layers(fake, func(k string) bool { return resident[k] }, keys)
	if len(missing) != 1 || missing[2] != "l2.up" {
		t.Fatalf("missing=%v want only layer 2 with first missing key l2.up", missing)
	}

	// Fully pinned device layer: one dispatch, output returned.
	out, handled, err := m.v41HybridDeviceRouted(0, hidden, picks)
	if err != nil || !handled || len(fake.calls) != 1 || out[0] != 0.75 {
		t.Fatalf("layer 0 handled=%v err=%v calls=%d out0=%v", handled, err, len(fake.calls), out[0])
	}

	// Partially pinned device layer: existing route, counted reason, no dispatch.
	before := v41HybridCounter(v41HybridVarFallback + v41HybridReasonUnpinned)
	if _, handled, _ := m.v41HybridDeviceRouted(2, hidden, picks); handled || len(fake.calls) != 1 {
		t.Fatalf("layer 2 handled=%v calls=%d want unhandled and no new dispatch", handled, len(fake.calls))
	}
	if got := v41HybridCounter(v41HybridVarFallback+v41HybridReasonUnpinned) - before; got != 1 {
		t.Fatalf("fallback_device_expert_unpinned delta=%d want 1", got)
	}

	// Host-placed layer: never the device route.
	if _, handled, _ := m.v41HybridDeviceRouted(5, hidden, picks); handled || len(fake.calls) != 1 {
		t.Fatalf("host layer 5 handled=%v calls=%d", handled, len(fake.calls))
	}

	// Nil dispatcher clears the binding: device layer 0 counts no_device_dispatcher.
	if missing := m.bindV41DeviceQ8Layers(nil, func(k string) bool { return resident[k] }, keys); len(missing) != 1 {
		t.Fatalf("rebind missing=%v", missing)
	}
	noDisp := v41HybridCounter(v41HybridVarFallback + v41HybridReasonNoDispatcher)
	if _, handled, _ := m.v41HybridDeviceRouted(0, hidden, picks); handled {
		t.Fatal("nil dispatcher must not handle layer 0")
	}
	if got := v41HybridCounter(v41HybridVarFallback+v41HybridReasonNoDispatcher) - noDisp; got != 1 {
		t.Fatalf("fallback_no_device_dispatcher delta=%d want 1", got)
	}
}

func TestV41DeviceLayerResidencyEmptyWhenFullyPinned(t *testing.T) {
	all := func(string) bool { return true }
	if got := v41DeviceLayerResidency(all, map[int][]string{0: {"a"}, 1: {"b", "c"}}); len(got) != 0 {
		t.Fatalf("fully pinned layers reported missing: %v", got)
	}
	if got := v41DeviceLayerResidency(nil, map[int][]string{0: {"a"}}); got[0] != "a" {
		t.Fatalf("nil predicate must report every key missing, got %v", got)
	}
}
