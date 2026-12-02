package model

import (
	"fmt"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// TestV41Q8KeysByLayerOrderAndShape pins the keysByLayer layout the residency bind reads: every
// device layer lists 3 keys per expert, experts in order, gate/up/down within an expert.
func TestV41Q8KeysByLayerOrderAndShape(t *testing.T) {
	keyOf := func(l, e, p int) string { return fmt.Sprintf("l%d.e%d.p%d", l, e, p) }
	got := v41Q8KeysByLayer([]int{3, 7}, 2, keyOf)
	if len(got) != 2 {
		t.Fatalf("layers=%d want 2", len(got))
	}
	want := []string{"l3.e0.p0", "l3.e0.p1", "l3.e0.p2", "l3.e1.p0", "l3.e1.p1", "l3.e1.p2"}
	if fmt.Sprint(got[3]) != fmt.Sprint(want) {
		t.Fatalf("layer 3 keys=%v want %v", got[3], want)
	}
	if len(got[7]) != 6 || got[7][5] != "l7.e1.p2" {
		t.Fatalf("layer 7 keys=%v", got[7])
	}
	if empty := v41Q8KeysByLayer(nil, 4, keyOf); len(empty) != 0 {
		t.Fatalf("no device layers must give an empty map, got %v", empty)
	}
}

// TestV41Q8FormatOfAdmitsOnlyDecodedFormats maps the three device formats to their fmt codes and
// refuses every other k-quant kind, so the device path never reads bytes the kernel cannot decode.
func TestV41Q8FormatOfAdmitsOnlyDecodedFormats(t *testing.T) {
	cases := []struct {
		kind kQuantKind
		code int
		ok   bool
	}{
		{kindIQ2XXS, 0, true},
		{kindIQ2XS, 1, true},
		{kindIQ1M, 2, true},
	}
	for _, tc := range cases {
		code, ok := v41Q8FormatOf(tc.kind)
		if ok != tc.ok || code != tc.code {
			t.Fatalf("kind %d: code=%d ok=%v want %d %v", tc.kind, code, ok, tc.code, tc.ok)
		}
	}
	if _, ok := v41Q8FormatOf(kQuantKind(250)); ok {
		t.Fatal("an unknown kind must be refused")
	}
}

// TestV41Q8KeysFeedResidencyBindOnCPU is the CPU wiring check for the device binding. Keys come
// from v41Q8KeysByLayer; a single non-resident projection of layer 1 skips that layer with the
// counted unpinned reason, while fully pinned layer 0 takes the device dispatch.
func TestV41Q8KeysFeedResidencyBindOnCPU(t *testing.T) {
	const dim = 512
	t.Setenv(V41StaticPlacementEnvVar, "1")
	t.Setenv(V41Q8ContractEnvVar, "1")
	placement := V41StaticPlacementOutcome{DeviceLayers: []int{0, 1}}
	m := &Model{}
	m.Cfg.HiddenSize = dim
	m.v41Hybrid = newV41HybridServeState(placement, nil)

	keyOf := func(l, e, p int) string { return fmt.Sprintf("l%d.e%d.p%d", l, e, p) }
	keys := v41Q8KeysByLayer(placement.DeviceLayers, 2, keyOf)
	resident := func(k string) bool { return k != "l1.e1.p2" }

	fake := &fakeV41DeviceQ8{}
	missing := m.bindV41DeviceQ8Layers(fake, resident, keys)
	if len(missing) != 1 || missing[1] != "l1.e1.p2" {
		t.Fatalf("missing=%v want only layer 1 keyed by l1.e1.p2", missing)
	}
	picks := []routePick{{expert: 0, weight: 0.5}, {expert: 1, weight: 0.25}}
	hidden := make([]float32, dim)
	if out, handled, err := m.v41HybridDeviceRouted(0, hidden, picks); err != nil || !handled || len(fake.calls) != 1 || out[0] != 0.75 {
		t.Fatalf("layer 0 handled=%v err=%v calls=%d", handled, err, len(fake.calls))
	}
	before := v41HybridCounter(v41HybridVarFallback + v41HybridReasonUnpinned)
	if _, handled, _ := m.v41HybridDeviceRouted(1, hidden, picks); handled || len(fake.calls) != 1 {
		t.Fatalf("layer 1 handled=%v calls=%d want unhandled", handled, len(fake.calls))
	}
	if got := v41HybridCounter(v41HybridVarFallback+v41HybridReasonUnpinned) - before; got != 1 {
		t.Fatalf("fallback_device_expert_unpinned delta=%d want 1", got)
	}
}

// TestV41InstallDeviceQ8IsOffWithoutContractFlag checks the install hook is inert unless
// FAK_V41_Q8_CONTRACT=1: no dispatcher is bound, and no ring or backend is touched.
func TestV41InstallDeviceQ8IsOffWithoutContractFlag(t *testing.T) {
	t.Setenv(V41Q8ContractEnvVar, "")
	m := &Model{}
	m.Cfg.HiddenSize = 512
	m.v41Hybrid = newV41HybridServeState(V41StaticPlacementOutcome{DeviceLayers: []int{0}}, nil)
	if err := m.v41InstallDeviceQ8(nil, nil, V41StaticPlacementOutcome{DeviceLayers: []int{0}}); err != nil {
		t.Fatalf("flag unset must be a no-op, got %v", err)
	}
	if m.v41Hybrid.device != nil {
		t.Fatal("flag unset must not bind a device dispatcher")
	}
}

// TestV41InstallDeviceQ8FailsClosedWithoutRing checks that a contract-flagged install refuses to
// bind when the device ring is missing, rather than leaving a device layer unpinned and unchecked.
func TestV41InstallDeviceQ8FailsClosedWithoutRing(t *testing.T) {
	t.Setenv(V41Q8ContractEnvVar, "1")
	m := &Model{}
	m.Cfg.HiddenSize = 512
	m.Cfg.NumExperts = 2
	m.v41Hybrid = newV41HybridServeState(V41StaticPlacementOutcome{DeviceLayers: []int{0}}, nil)
	if err := m.v41InstallDeviceQ8(nil, nil, V41StaticPlacementOutcome{DeviceLayers: []int{0}}); err == nil {
		t.Fatal("a contract install without a device ring must fail closed")
	}
	if m.v41Hybrid.device != nil {
		t.Fatal("a refused install must not bind a device dispatcher")
	}
}

// TestV41NewDeviceQ8BinderProductionWiring verifies that the V4.1 device q8 stager
// path constructs a valid MoEExpertBinder with an ExpertRefillSource and releases it
// cleanly via v41ReleaseDeviceQ8.
func TestV41NewDeviceQ8BinderProductionWiring(t *testing.T) {
	m := &Model{}
	m.Cfg.HiddenSize = 512
	m.Cfg.NumLayers = 4
	m.Cfg.NumExperts = 8
	m.Cfg.FirstKDenseReplace = 1
	m.Cfg.DeepSeekV41 = &DeepSeekV41Config{}

	placement := V41StaticPlacementOutcome{
		DeviceLayers:      []int{1, 2},
		HostLayers:        []int{3},
		DeviceRoutedBytes: 16 << 20,
	}
	m.v41Hybrid = newV41HybridServeState(placement, nil)

	binder, err := v41NewDeviceQ8Binder(m, compute.Default(), placement.DeviceLayers, placement.DeviceRoutedBytes)
	if err != nil {
		t.Fatalf("v41NewDeviceQ8Binder: %v", err)
	}
	if binder.Family() != MoEFamilyDeepSeek {
		t.Fatalf("binder.Family() = %q, want %q", binder.Family(), MoEFamilyDeepSeek)
	}
	rs := binder.RefillSource()
	if rs == nil || rs.Tier() != compute.ExpertRefillTierUVAH2D {
		t.Fatalf("binder.RefillSource() = %v, want non-nil %q", rs, compute.ExpertRefillTierUVAH2D)
	}
	if sizing := binder.Sizing(); sizing.NumMoELayers != 3 || sizing.FullLayers != 2 {
		t.Fatalf("unexpected sizing: %+v", sizing)
	}

	m.v41Hybrid.binder = binder
	m.v41ReleaseDeviceQ8()
	if m.v41Hybrid.binder != nil {
		t.Fatal("v41ReleaseDeviceQ8 must clear hybrid binder")
	}
}
