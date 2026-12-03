package model

import (
	"bytes"
	"errors"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

// hotFakeKernel is a host q8 expert kernel with a per-expert output that depends on the q8 row, so
// the pick order and the expert identity both change the float sum. calls counts evaluations.
type hotFakeKernel struct {
	dim   int
	calls int
	err   error
}

func (k *hotFakeKernel) ExpertForwardQ8(layer, expert int, x v41Q8Row) ([]float32, error) {
	k.calls++
	if k.err != nil {
		return nil, k.err
	}
	return hotFakeY(layer, expert, x, k.dim), nil
}

// hotFakeY is the reference expert output: a deterministic float function of (layer, expert) and the
// q8 row. The scale terms keep the result non-trivially rounded, so reordering the combine would show.
func hotFakeY(layer, expert int, x v41Q8Row, dim int) []float32 {
	y := make([]float32, dim)
	for i := range y {
		q := float32(x.Quants[i])
		s := x.Scales[i/v41Q8BlockSize]
		y[i] = float32(layer*7+expert+1)*q*s*0.37 + float32(x.Quants[(i+1)%dim])*0.011 + float32(i%5)*0.173
	}
	return y
}

// hotFakeDevice evaluates a routed call the way the device q8 kernel contracts: for each row, the
// K picks are combined in k order as acc = acc + float32(w*y). It records the calls it received.
type hotFakeDevice struct {
	dim   int
	calls []v41DeviceQ8Call
	err   error
	short bool
}

func (d *hotFakeDevice) DispatchRoutedQ8(call v41DeviceQ8Call) ([]float32, error) {
	d.calls = append(d.calls, call)
	if d.err != nil {
		return nil, d.err
	}
	out := make([]float32, call.Rows*call.Hidden)
	for r := 0; r < call.Rows; r++ {
		xq, err := v41QuantizeRowQ8(call.X[r*call.Hidden : (r+1)*call.Hidden])
		if err != nil {
			return nil, err
		}
		for k := 0; k < call.K; k++ {
			p := call.Picks[r*call.K+k]
			y := hotFakeY(call.Layer, p.Expert, xq, d.dim)
			v41HybridAccumulate(out[r*call.Hidden:(r+1)*call.Hidden], p.Weight, y)
		}
	}
	if d.short && len(out) > 0 {
		out = out[:len(out)-1]
	}
	return out, nil
}

func hotPicks(experts []int, weights []float32) []v41HybridPick {
	out := make([]v41HybridPick, len(experts))
	for i := range experts {
		out[i] = v41HybridPick{Expert: experts[i], Weight: weights[i]}
	}
	return out
}

func hotRandHidden(rng *rand.Rand, n int) []float32 {
	h := make([]float32, n)
	for i := range h {
		h[i] = float32(rng.NormFloat64()) * 0.9
	}
	return h
}

func hotBitsEqual(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// TestV41HotSplitBitIdentityAcrossResidency: the routed sum is bit-identical for every residency
// split of the same picks, and equal to the all-host q8 reference and the all-device reference.
func TestV41HotSplitBitIdentityAcrossResidency(t *testing.T) {
	const dim = 512
	rng := rand.New(rand.NewSource(401))
	hidden := hotRandHidden(rng, dim)
	experts := []int{17, 3, 240, 9, 88, 301}
	weights := []float32{0.31, 0.22, 0.17, 0.12, 0.10, 0.08}
	picks := hotPicks(experts, weights)

	ref, err := V41HybridHostLayerRouted(&hotFakeKernel{dim: dim}, 4, picks, hidden, dim)
	if err != nil {
		t.Fatal(err)
	}
	allDev := &hotFakeDevice{dim: dim}
	devSum, err := allDev.DispatchRoutedQ8(v41DeviceQ8Call{Layer: 4, Rows: 1, K: len(picks), Hidden: dim, Picks: picks, X: hidden})
	if err != nil {
		t.Fatal(err)
	}
	if !hotBitsEqual(devSum, ref) {
		t.Fatal("all-device reference differs from all-host reference")
	}

	subsets := []map[int]bool{
		{},
		{17: true},
		{3: true, 88: true},
		{17: true, 3: true, 240: true, 9: true, 88: true, 301: true},
	}
	for si, sub := range subsets {
		resident := func(layer, expert int) bool { return layer == 4 && sub[expert] }
		dev := &hotFakeDevice{dim: dim}
		got, st, err := v41HotSplitLayerRouted(&hotFakeKernel{dim: dim}, dev, resident, 4, picks, hidden, dim)
		if err != nil {
			t.Fatalf("subset %d: %v", si, err)
		}
		if !hotBitsEqual(got, ref) {
			t.Fatalf("subset %d: split sum differs from all-host reference", si)
		}
		wantDev := 0
		for _, p := range picks {
			if sub[p.Expert] {
				wantDev++
			}
		}
		if st.Device != wantDev || st.Host != len(picks)-wantDev {
			t.Fatalf("subset %d: stats device=%d host=%d, want device=%d host=%d", si, st.Device, st.Host, wantDev, len(picks)-wantDev)
		}
		if wantDev > 0 {
			if len(dev.calls) != 1 || dev.calls[0].K != 1 || dev.calls[0].Rows != wantDev {
				t.Fatalf("subset %d: device call shape %+v", si, dev.calls)
			}
		} else if len(dev.calls) != 0 {
			t.Fatalf("subset %d: device called with no hot picks", si)
		}
	}
}

// TestV41HotSplitPaddingAndNilPaths: padding ids (negative) contribute nothing, a nil device or nil
// hook takes the all-host route bit for bit, and bad inputs fail closed.
func TestV41HotSplitPaddingAndNilPaths(t *testing.T) {
	const dim = 256
	rng := rand.New(rand.NewSource(402))
	hidden := hotRandHidden(rng, dim)
	clean := hotPicks([]int{5, 77, 12}, []float32{0.5, 0.3, 0.2})
	padded := hotPicks([]int{5, -1, 77, -2, 12}, []float32{0.5, 0.9, 0.3, 0.9, 0.2})
	ref, err := V41HybridHostLayerRouted(&hotFakeKernel{dim: dim}, 2, clean, hidden, dim)
	if err != nil {
		t.Fatal(err)
	}
	got, st, err := v41HotSplitLayerRouted(&hotFakeKernel{dim: dim}, nil, nil, 2, padded, hidden, dim)
	if err != nil || !hotBitsEqual(got, ref) || st.Host != 3 {
		t.Fatalf("padded host path: err=%v host=%d equal=%v", err, st.Host, hotBitsEqual(got, ref))
	}
	dev := &hotFakeDevice{dim: dim}
	all := func(int, int) bool { return true }
	got, st, err = v41HotSplitLayerRouted(&hotFakeKernel{dim: dim}, dev, all, 2, padded, hidden, dim)
	if err != nil || !hotBitsEqual(got, ref) || st.Device != 3 || st.Host != 0 {
		t.Fatalf("padded device path: err=%v stats=%+v equal=%v", err, st, hotBitsEqual(got, ref))
	}
	if _, _, err := v41HotSplitLayerRouted(nil, nil, nil, 2, clean, hidden, dim); !errors.Is(err, ErrV41HybridRouting) {
		t.Fatalf("nil kernel: %v", err)
	}
	if _, _, err := v41HotSplitLayerRouted(&hotFakeKernel{dim: dim}, nil, nil, 2, clean, hidden[:dim-1], dim); !errors.Is(err, ErrV41HybridRouting) {
		t.Fatalf("short hidden: %v", err)
	}
	nan := hotPicks([]int{5}, []float32{float32(math.NaN())})
	if _, _, err := v41HotSplitLayerRouted(&hotFakeKernel{dim: dim}, nil, nil, 2, nan, hidden, dim); !errors.Is(err, ErrV41HybridRouting) {
		t.Fatalf("non-finite weight: %v", err)
	}
}

// TestV41HotSplitDeviceFailuresSurface: a device error or a short device output is returned, not
// swallowed, and the host half is still drained (no goroutine is left writing after return).
func TestV41HotSplitDeviceFailuresSurface(t *testing.T) {
	const dim = 256
	rng := rand.New(rand.NewSource(403))
	hidden := hotRandHidden(rng, dim)
	picks := hotPicks([]int{1, 2}, []float32{0.6, 0.4})
	resident := func(_, expert int) bool { return expert == 1 }

	dev := &hotFakeDevice{dim: dim, err: errors.New("device lost")}
	if _, _, err := v41HotSplitLayerRouted(&hotFakeKernel{dim: dim}, dev, resident, 0, picks, hidden, dim); !errors.Is(err, ErrV41HybridRouting) {
		t.Fatalf("device error: %v", err)
	}
	dev = &hotFakeDevice{dim: dim, short: true}
	if _, _, err := v41HotSplitLayerRouted(&hotFakeKernel{dim: dim}, dev, resident, 0, picks, hidden, dim); !errors.Is(err, ErrV41HybridRouting) {
		t.Fatalf("short device output: %v", err)
	}
	host := &hotFakeKernel{dim: dim, err: errors.New("host fault")}
	if _, _, err := v41HotSplitLayerRouted(host, &hotFakeDevice{dim: dim}, resident, 0, picks, hidden, dim); !errors.Is(err, ErrV41HybridRouting) {
		t.Fatalf("host error: %v", err)
	}
}

// TestV41HotResidentSetAndHook: the resident set reports pinned experts and layers, and the hot
// hook on the model splits only layers that have a pin, with the dispatcher bound.
func TestV41HotResidentSetAndHook(t *testing.T) {
	const dim = 256
	set := newV41HotResidentSet([]V41HotExpert{{Layer: 5, Expert: 9, Count: 4}, {Layer: 5, Expert: 9, Count: 4}, {Layer: 6, Expert: 2, Count: 1}})
	if set.size() != 2 || !set.resident(5, 9) || set.resident(5, 2) || !set.hasLayer(6) || set.hasLayer(7) {
		t.Fatalf("resident set wrong: size=%d", set.size())
	}
	var nilSet *v41HotResidentSet
	if nilSet.resident(0, 0) || nilSet.hasLayer(0) || nilSet.size() != 0 {
		t.Fatal("nil resident set must pin nothing")
	}

	rng := rand.New(rand.NewSource(404))
	hidden := hotRandHidden(rng, dim)
	picks := []routePick{{expert: 9, weight: 0.7}, {expert: 4, weight: 0.3}}
	m := &Model{}
	m.Cfg.HiddenSize = dim
	t.Setenv(V41StaticPlacementEnvVar, "1")
	m.v41Hybrid = newV41HybridServeState(V41StaticPlacementOutcome{HostLayers: []int{5, 6}}, &hotFakeKernel{dim: dim})
	m.v41Hybrid.hot = set

	ref, handled, err := m.v41HybridHostRouted(5, hidden, picks)
	if err != nil || !handled {
		t.Fatalf("no-device host route: handled=%v err=%v", handled, err)
	}
	dev := &hotFakeDevice{dim: dim}
	m.bindV41HotDevice(dev)
	got, handled, err := m.v41HybridHostRouted(5, hidden, picks)
	if err != nil || !handled || !hotBitsEqual(got, ref) || len(dev.calls) != 1 {
		t.Fatalf("split host route: handled=%v err=%v calls=%d equal=%v", handled, err, len(dev.calls), hotBitsEqual(got, ref))
	}
	// Layer 6 has a pin for expert 2 only; this call has no pinned expert, so the device is not used.
	before := len(dev.calls)
	if _, _, err := m.v41HybridHostRouted(6, hidden, []routePick{{expert: 4, weight: 1}}); err != nil {
		t.Fatal(err)
	}
	if len(dev.calls) != before {
		t.Fatalf("device called for a layer with no pinned pick")
	}
	// Heat counts both layers, padding skipped.
	m.v41Hybrid.recordHeat(5, []routePick{{expert: -1}, {expert: 3}})
	heat := m.v41Hybrid.heat.Snapshot()
	if len(heat) == 0 {
		t.Fatal("heat not recorded by the decode hook")
	}
	m.bindV41HotDevice(nil)
	if d := m.v41Hybrid.hotDev; d != nil {
		t.Fatal("bind nil must clear the dispatcher")
	}
}

// TestV41ComputeHotResidencyBudget: leftover VRAM after device layers and staging, hottest first,
// exact byte accounting, and the expected host bytes per token before and after the pins.
func TestV41ComputeHotResidencyBudget(t *testing.T) {
	const experts, topK = 8, 2
	// Two host layers of 800 bytes each (100 per expert); device budget leaves 250 bytes.
	placement := V41StaticPlacementOutcome{
		DeviceLayers:      []int{0},
		HostLayers:        []int{1, 2},
		DeviceRoutedBytes: 1000,
		DeviceBudgetBytes: 1250,
	}
	layerBytes := map[int]int64{0: 1000, 1: 800, 2: 800}
	heat := []V41HotExpert{
		{Layer: 1, Expert: 3, Count: 90},
		{Layer: 2, Expert: 5, Count: 80},
		{Layer: 1, Expert: 0, Count: 10},
		{Layer: 0, Expert: 7, Count: 1000}, // device layer: never a candidate
	}
	out, err := ComputeV41HotResidency(V41HotResidencyInput{
		Placement: placement, Heat: heat, LayerBytes: layerBytes, NumExperts: experts, TopK: topK,
	})
	if err != nil {
		t.Fatal(err)
	}
	if out.LeftoverBytes != 250 || out.StagingBytes != 0 {
		t.Fatalf("leftover=%d staging=%d, want 250 and 0", out.LeftoverBytes, out.StagingBytes)
	}
	if !reflect.DeepEqual(out.Pinned, []V41HotExpert{{Layer: 1, Expert: 3, Count: 90}, {Layer: 2, Expert: 5, Count: 80}}) {
		t.Fatalf("pinned = %+v", out.Pinned)
	}
	if out.PinnedBytes != 200 {
		t.Fatalf("pinned bytes %d, want 200", out.PinnedBytes)
	}
	// Before: every host layer sends topK*100 bytes per token on average, 2 layers => 400.
	if out.HostBytesPerTokenBefore != 400 {
		t.Fatalf("before %.3f, want 400", out.HostBytesPerTokenBefore)
	}
	// After: layer 1 pins expert 3 (share 0.9), leaving expert 0 (share 0.1) on the host, 2*100*0.1 = 20.
	// Layer 2 pins its only recorded expert (share 1.0), leaving nothing on the host.
	wantAfter := 2 * 100 * (1 - 0.9)
	if diff := out.HostBytesPerTokenAfter - wantAfter; diff > 1e-9 || diff < -1e-9 {
		t.Fatalf("after %.6f, want %.6f", out.HostBytesPerTokenAfter, wantAfter)
	}
}

// TestV41ComputeHotResidencyStagingAndRefusals: the prefill panel reserves two slots of the largest
// host layer; a too-small leftover pins nothing without error; malformed inputs refuse.
func TestV41ComputeHotResidencyStagingAndRefusals(t *testing.T) {
	placement := V41StaticPlacementOutcome{HostLayers: []int{1, 2}, DeviceBudgetBytes: 1000, DeviceRoutedBytes: 100}
	layerBytes := map[int]int64{1: 800, 2: 400}
	heat := []V41HotExpert{{Layer: 1, Expert: 0, Count: 5}}

	out, err := ComputeV41HotResidency(V41HotResidencyInput{Placement: placement, Heat: heat, LayerBytes: layerBytes, NumExperts: 8, TopK: 2, PrefillPanel: true})
	if err != nil {
		t.Fatal(err)
	}
	// Staging is two slots of the largest host layer (2*800); the negative leftover clamps to zero.
	if out.StagingBytes != 2*800 || out.LeftoverBytes != 0 {
		t.Fatalf("staging %d leftover %d, want 1600 and 0", out.StagingBytes, out.LeftoverBytes)
	}
	if len(out.Pinned) != 0 || out.PinnedBytes != 0 {
		t.Fatalf("pins with no leftover: %+v", out.Pinned)
	}

	big := placement
	big.DeviceBudgetBytes = 10000
	out, err = ComputeV41HotResidency(V41HotResidencyInput{Placement: big, Heat: heat, LayerBytes: layerBytes, NumExperts: 8, TopK: 2, PrefillPanel: true})
	if err != nil {
		t.Fatal(err)
	}
	if out.LeftoverBytes != 10000-100-1600 {
		t.Fatalf("leftover %d, want %d", out.LeftoverBytes, 10000-100-1600)
	}
	if len(out.Pinned) != 1 || out.Pinned[0] != heat[0] {
		t.Fatalf("pinned %+v", out.Pinned)
	}

	// Uniform fallback: no heat for layer 2 means every expert of it has share 1/8.
	if _, err := ComputeV41HotResidency(V41HotResidencyInput{Placement: placement, LayerBytes: layerBytes, NumExperts: 0, TopK: 2}); !errors.Is(err, ErrV41HybridRouting) {
		t.Fatalf("zero experts: %v", err)
	}
	if _, err := ComputeV41HotResidency(V41HotResidencyInput{Placement: placement, LayerBytes: map[int]int64{1: 800}, NumExperts: 8, TopK: 2}); !errors.Is(err, ErrV41HybridRouting) {
		t.Fatalf("missing host layer bytes: %v", err)
	}
	if _, err := ComputeV41HotResidency(V41HotResidencyInput{Placement: placement, LayerBytes: map[int]int64{1: 801, 2: 400}, NumExperts: 8, TopK: 2}); !errors.Is(err, ErrV41HybridRouting) {
		t.Fatalf("uneven expert split: %v", err)
	}
}

// TestV41ExpertHeatRoundTrip: the heat file survives a write, a read and a load into fresh counters;
// a missing file reads as empty; malformed or unversioned documents are refused.
func TestV41ExpertHeatRoundTrip(t *testing.T) {
	h := newV41ExpertHeat()
	h.Record(3, []int{9, 9, 2, -1})
	h.Record(1, []int{0})
	want := []V41HotExpert{{Layer: 1, Expert: 0, Count: 1}, {Layer: 3, Expert: 2, Count: 1}, {Layer: 3, Expert: 9, Count: 2}}
	if got := h.Snapshot(); !reflect.DeepEqual(got, want) {
		t.Fatalf("snapshot %+v", got)
	}

	path := filepath.Join(t.TempDir(), "heat.json")
	if err := writeV41ExpertHeatFile(path, h.Snapshot()); err != nil {
		t.Fatal(err)
	}
	read, err := readV41ExpertHeatFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(read, want) {
		t.Fatalf("read back %+v", read)
	}
	fresh := newV41ExpertHeat()
	if err := fresh.Load(read); err != nil {
		t.Fatal(err)
	}
	if err := fresh.Load(read); err != nil {
		t.Fatal(err)
	}
	if got := fresh.Snapshot(); got[2].Count != 4 {
		t.Fatalf("loaded counts add: %+v", got)
	}

	if missing, err := readV41ExpertHeatFile(filepath.Join(t.TempDir(), "absent.json")); err != nil || missing != nil {
		t.Fatalf("missing file: %+v %v", missing, err)
	}
	for name, doc := range map[string]string{
		"version":  `{"version":2,"records":[]}`,
		"negative": `{"version":1,"records":[{"layer":0,"expert":0,"count":-1}]}`,
		"unknown":  `{"version":1,"records":[],"extra":true}`,
		"trailing": `{"version":1,"records":[]} {}`,
	} {
		if _, err := ReadV41ExpertHeat(strings.NewReader(doc)); !errors.Is(err, ErrV41ExpertHeat) {
			t.Fatalf("%s: %v", name, err)
		}
	}
	if err := fresh.Load([]V41HotExpert{{Layer: 0, Expert: -1, Count: 1}}); !errors.Is(err, ErrV41ExpertHeat) {
		t.Fatalf("negative load: %v", err)
	}
}

// TestV41ExpertHeatFileEnvSeedAndDump: FAK_V41_EXPERT_HEAT_FILE seeds the counters at install and the
// model dump writes the live counts back to the same file.
func TestV41ExpertHeatFileEnvSeedAndDump(t *testing.T) {
	path := filepath.Join(t.TempDir(), "heat.json")
	t.Setenv(V41ExpertHeatFileEnvVar, path)
	seed := newV41ExpertHeat()
	seed.Record(2, []int{4})
	if err := writeV41ExpertHeatFile(path, seed.Snapshot()); err != nil {
		t.Fatal(err)
	}
	h, err := v41ExpertHeatFromEnv()
	if err != nil {
		t.Fatal(err)
	}
	h.Record(2, []int{4, 4})
	m := &Model{}
	m.v41Hybrid = newV41HybridServeState(V41StaticPlacementOutcome{}, nil)
	m.v41Hybrid.heat = h
	if err := m.DumpV41ExpertHeat(); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(raw, []byte(`"count": 3`)) {
		t.Fatalf("dump lacks merged count: %s", raw)
	}
	// Unset env: dump is a no-op and seeding is empty.
	t.Setenv(V41ExpertHeatFileEnvVar, "")
	if err := m.DumpV41ExpertHeat(); err != nil {
		t.Fatal(err)
	}
	empty, err := v41ExpertHeatFromEnv()
	if err != nil || len(empty.Snapshot()) != 0 {
		t.Fatalf("unset env seed: %+v %v", empty.Snapshot(), err)
	}
}

// TestV41ExpertHeatRecordIsNilSafe: a nil counter records nothing and a nil model dumps nothing.
func TestV41ExpertHeatRecordIsNilSafe(t *testing.T) {
	var h *v41ExpertHeat
	h.Record(0, []int{1})
	if h.Snapshot() != nil {
		t.Fatal("nil heat snapshot must be nil")
	}
	var m *Model
	if err := m.DumpV41ExpertHeat(); err != nil {
		t.Fatal(err)
	}
}
