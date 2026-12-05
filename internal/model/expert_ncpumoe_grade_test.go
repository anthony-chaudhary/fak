package model

import (
	"bytes"
	"errors"
	"fmt"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

var ncpumoeLayers = []int{3, 4, 5, 6}

func ncpumoeBytes() []int64 { return []int64{100, 100, 100, 100} }

func ncpumoeRoutedName(layer, expert int) string {
	return fmt.Sprintf("model.layers.%d.mlp.experts.%d.gate_proj.weight", layer, expert)
}

func TestCPUOffloadNCPUMoEAutoPicksMinimalSpill(t *testing.T) {
	p, err := NewGradedExpertSpillPlacement(ncpumoeLayers, ncpumoeBytes(), 50, 250, -1)
	if err != nil {
		t.Fatalf("auto placement: %v", err)
	}
	if p.Fit.SpillLayers != 2 || !p.Fit.Fits {
		t.Fatalf("auto N = %d fits=%v, want N=2 fits=true", p.Fit.SpillLayers, p.Fit.Fits)
	}
	if got := p.SpilledLayerOrdinals(); fmt.Sprint(got) != "[3 4]" {
		t.Fatalf("spilled ordinals = %v, want [3 4] (first two MoE layers)", got)
	}
	if p.RingBytes != 200 {
		t.Fatalf("ring = %d, want 200 (the two resident layers' expert bytes, capped by the 200-byte avail)", p.RingBytes)
	}
}

func TestCPUOffloadNCPUMoEExplicitNSpillsFirstNMoEOrdinals(t *testing.T) {
	p, err := NewGradedExpertSpillPlacement(ncpumoeLayers, ncpumoeBytes(), 50, 250, 2)
	if err != nil {
		t.Fatalf("explicit N=2: %v", err)
	}
	if got := p.SpilledLayerOrdinals(); fmt.Sprint(got) != "[3 4]" {
		t.Fatalf("explicit N=2 spilled %v, want [3 4]", got)
	}
	if _, err := NewGradedExpertSpillPlacement(ncpumoeLayers, ncpumoeBytes(), 50, 250, 1); !errors.Is(err, ErrExpertSpillUnfit) {
		t.Fatalf("explicit N=1 must refuse as unfit (base 50 + 300 resident > 250), got %v", err)
	}
	var rng *ExpertSpillRangeError
	if _, err := NewGradedExpertSpillPlacement(ncpumoeLayers, ncpumoeBytes(), 50, 250, 5); !errors.As(err, &rng) {
		t.Fatalf("explicit N=5 over 4 layers must refuse with *ExpertSpillRangeError, got %v", err)
	}
}

func TestCPUOffloadNCPUMoEZeroSpillsNothingAllSpillsEverything(t *testing.T) {
	zero, err := NewGradedExpertSpillPlacement(ncpumoeLayers, ncpumoeBytes(), 50, 1000, 0)
	if err != nil {
		t.Fatalf("N=0: %v", err)
	}
	if zero.SpilledLayerOrdinals() != nil || zero.Fit.HostSpillBytes != 0 {
		t.Fatalf("N=0 spilled %v (%d host bytes), want nothing", zero.SpilledLayerOrdinals(), zero.Fit.HostSpillBytes)
	}
	if zero.RingBytes != 400 {
		t.Fatalf("N=0 ring = %d, want the full 400 expert bytes it can hold", zero.RingBytes)
	}
	all, err := NewGradedExpertSpillPlacement(ncpumoeLayers, ncpumoeBytes(), 50, 1000, len(ncpumoeLayers))
	if err != nil {
		t.Fatalf("N=all: %v", err)
	}
	if fmt.Sprint(all.SpilledLayerOrdinals()) != "[3 4 5 6]" || all.RingBytes != 0 {
		t.Fatalf("N=all spilled %v ring %d, want every layer and no ring", all.SpilledLayerOrdinals(), all.RingBytes)
	}
}

func TestCPUOffloadNCPUMoEPredicateSpillsExactlyNLayers(t *testing.T) {
	p, err := NewGradedExpertSpillPlacement(ncpumoeLayers, ncpumoeBytes(), 50, 250, 2)
	if err != nil {
		t.Fatalf("placement: %v", err)
	}
	pred := gradedExpertSpillPredicate(p.spilled)
	for _, l := range ncpumoeLayers {
		for e := 0; e < 3; e++ {
			want := l == 3 || l == 4
			if got := pred(ncpumoeRoutedName(l, e)); got != want {
				t.Fatalf("layer %d expert %d on host = %v, want %v", l, e, got, want)
			}
		}
	}
	if pred("model.layers.3.mlp.shared_experts.gate_proj.weight") {
		t.Fatal("the shared expert must stay device-resident even on a spilled layer (#1304)")
	}
	if pred("model.layers.3.self_attn.q_proj.weight") {
		t.Fatal("a dense weight on a spilled layer must not go to host")
	}
}

func TestCPUOffloadNCPUMoEUngradedPlanLeavesSessionUnchanged(t *testing.T) {
	p, err := NewGradedExpertSpillPlacement(ncpumoeLayers, ncpumoeBytes(), 50, 1000, 0)
	if err != nil {
		t.Fatalf("placement: %v", err)
	}
	s := &Session{Backend: compute.Default()}
	s.ApplyExpertSpillPlacement(p)
	if s.expertSpillGraded {
		t.Fatal("an N=0 plan must not mark the session graded")
	}
	if s.expertSpilledTransient(ncpumoeRoutedName(3, 0)) {
		t.Fatal("ungraded session must not route any pick around the ring")
	}
}

func TestCPUOffloadNCPUMoEGradedSessionBypassesRingForSpilled(t *testing.T) {
	p, err := NewGradedExpertSpillPlacement(ncpumoeLayers, ncpumoeBytes(), 50, 250, 2)
	if err != nil {
		t.Fatalf("placement: %v", err)
	}
	s := &Session{Backend: compute.Default()}
	s.ApplyExpertSpillPlacement(p)
	if !s.expertSpillGraded || !s.CPUOffloadExperts {
		t.Fatalf("graded session: graded=%v offload=%v, want both true", s.expertSpillGraded, s.CPUOffloadExperts)
	}
	if !s.expertSpilledTransient(ncpumoeRoutedName(3, 0)) {
		t.Fatal("spilled layer 3 pick must bypass the device ring")
	}
	if s.expertSpilledTransient(ncpumoeRoutedName(5, 0)) {
		t.Fatal("resident layer 5 pick must stay on the device ring")
	}
	bare := &Session{}
	bare.ApplyExpertSpillPlacement(p)
	if bare.expertSpilledTransient(ncpumoeRoutedName(3, 0)) {
		t.Fatal("a session with no backend never takes the transient device path")
	}
}

func TestCPUOffloadNCPUMoEPresolvedPlanIsReusedByPlanner(t *testing.T) {
	p, err := NewGradedExpertSpillPlacement(ncpumoeLayers, ncpumoeBytes(), 50, 250, 2)
	if err != nil {
		t.Fatalf("placement: %v", err)
	}
	m := &Model{}
	m.SetExpertSpillPlacement(p)
	got, ok, err := m.ResolveExpertSpillPlacement(0, -1)
	if err != nil || !ok || got.Fit.SpillLayers != 2 || got.RingBytes != p.RingBytes {
		t.Fatalf("AUTO after presolve = (N=%d ring=%d ok=%v err=%v), want the presolved N=2 ring=%d", got.Fit.SpillLayers, got.RingBytes, ok, err, p.RingBytes)
	}
	if _, _, err := m.ResolveExpertSpillPlacement(0, 1); err == nil {
		t.Fatal("explicit N=1 over a model loaded with N=2 must be refused, not silently re-graded")
	}
}

func TestCPUOffloadNCPUMoERefusesUnfitBase(t *testing.T) {
	if _, err := NewGradedExpertSpillPlacement(ncpumoeLayers, ncpumoeBytes(), 500, 250, -1); !errors.Is(err, ErrExpertSpillUnfit) {
		t.Fatalf("a base larger than the budget must refuse as unfit, got %v", err)
	}
}

func ncpumoeTierFixture(t *testing.T, hostBytes int64) (*ExpertCheckpointTier, int64) {
	t.Helper()
	stride := int64(q4kBlockBytes)
	data := make([]byte, 12*stride)
	for i := range data {
		data[i] = byte(i%251 + 1)
	}
	r := bytes.NewReader(data)
	tier := NewExpertCheckpointTier(hostBytes)
	projs := []string{"gate_proj", "up_proj", "down_proj"}
	var fused []FusedExpertTensor
	for layer := 0; layer < 2; layer++ {
		for p, proj := range projs {
			fused = append(fused, FusedExpertTensor{
				Name: fmt.Sprintf("blk.%d.%s_exps.weight", layer, proj), Layer: layer, Proj: proj,
				Quant: ExpertCheckpointQ4K, Experts: 2, Rows: 1, Cols: qkK,
				Offset: int64(layer*3+p) * 2 * stride,
			})
		}
	}
	if err := tier.AddShard(r, int64(len(data)), fused); err != nil {
		t.Fatalf("index two-layer expert fixture: %v", err)
	}
	return tier, stride
}

func ncpumoeQuantTier(t *testing.T, layers int, quant ExpertCheckpointQuant) *ExpertCheckpointTier {
	t.Helper()
	_, stride, ok := quant.blockGeometry()
	if !ok {
		t.Fatalf("no block geometry for %v", quant)
	}
	data := make([]byte, layers*3*stride)
	tier := NewExpertCheckpointTier(0)
	var fused []FusedExpertTensor
	for layer := 0; layer < layers; layer++ {
		for p, proj := range []string{"gate_proj", "up_proj", "down_proj"} {
			fused = append(fused, FusedExpertTensor{
				Name: fmt.Sprintf("blk.%d.%s_exps.weight", layer, proj), Layer: layer, Proj: proj,
				Quant: quant, Experts: 1, Rows: 1, Cols: qkK, Offset: int64((layer*3 + p) * stride),
			})
		}
	}
	if err := tier.AddShard(bytes.NewReader(data), int64(len(data)), fused); err != nil {
		t.Fatalf("index %v tier: %v", quant, err)
	}
	return tier
}

func TestCPUOffloadTierRetainsOnlySpilledLayers(t *testing.T) {
	tier, stride := ncpumoeTierFixture(t, 1<<20)
	tier.SetRetainedExpertLayers(map[int]bool{0: true})
	if _, err := tier.fault(expertNameArch("", 0, 0, "gate_proj.weight")); err != nil {
		t.Fatalf("fault spilled layer 0: %v", err)
	}
	if _, err := tier.fault(expertNameArch("", 1, 0, "gate_proj.weight")); err != nil {
		t.Fatalf("fault resident layer 1: %v", err)
	}
	if used := tier.pool.Used(); used != stride {
		t.Fatalf("host pool used %d bytes, want exactly one spilled expert (%d): resident layer 1 must not be retained", used, stride)
	}
}

func TestCPUOffloadTierExpertLayerBytesFromIndex(t *testing.T) {
	tier, stride := ncpumoeTierFixture(t, 0)
	layers, bytes := tier.ExpertLayerBytes()
	if fmt.Sprint(layers) != "[0 1]" || len(bytes) != 2 || bytes[0] != 6*stride || bytes[1] != 6*stride {
		t.Fatalf("ExpertLayerBytes = %v %v, want layers [0 1] with %d bytes each", layers, bytes, 6*stride)
	}
}

func TestCPUOffloadNCPUMoEPlanRingMatchesTierDeclared(t *testing.T) {
	tier, stride := ncpumoeTierFixture(t, 0)
	layers, layerBytes := tier.ExpertLayerBytes()
	base := int64(100)
	budget := base + 6*stride + 1 // one spilled layer fits; both resident layers do not
	p, err := NewGradedExpertSpillPlacement(layers, layerBytes, base, budget, -1)
	if err != nil {
		t.Fatalf("placement: %v", err)
	}
	if p.RingBytes <= 0 {
		t.Fatalf("ring = %d, want a positive ring for the resident layer", p.RingBytes)
	}
	if err := tier.SetDeviceRingBudget(p.RingBytes); err != nil {
		t.Fatalf("tier refused the plan's ring: %v", err)
	}
	if got := tier.DeviceRingBudget(); got != p.RingBytes {
		t.Fatalf("tier declared ring %d, plan ring %d: must be equal by construction", got, p.RingBytes)
	}
}

func TestCPUOffloadNCPUMoEResidentPartialSpillIsNotGraded(t *testing.T) {
	p := ExpertSpillPlacement{
		Fit:       ExpertSpillFit{SpillLayers: 1, Fits: true},
		RingBytes: 100,
		spilled:   map[int]bool{3: true},
	}
	s := &Session{Backend: compute.Default()}
	s.ApplyExpertSpillPlacement(p)
	if s.expertSpillGraded {
		t.Fatal("a resident partial spill must not mark the session graded")
	}
	if s.expertSpilledTransient(ncpumoeRoutedName(3, 0)) {
		t.Fatal("a resident partial spill must keep spilled picks on the device ring")
	}
}

func TestCPUOffloadNCPUMoEGradedSeamSkipsRingForSpilledLayer(t *testing.T) {
	if compute.Default().Name() != "cpu-ref" || compute.Default().Caps().DeviceMemory {
		t.Fatal("requires the actual cpu-ref backend; recorder is software evidence only")
	}
	const H, L, E = 256, 3, 1
	m := expertSeamMultiLayerModel(t, H, L, E)
	wb := expertRingWeightBytes(t, m)
	p, err := NewGradedExpertSpillPlacement([]int{0, 1, 2}, []int64{3 * wb, 3 * wb, 3 * wb}, 0, 1<<40, 1)
	if err != nil {
		t.Fatalf("placement: %v", err)
	}
	if got := fmt.Sprint(p.SpilledLayerOrdinals()); got != "[0]" {
		t.Fatalf("spilled ordinals = %s, want [0]", got)
	}
	s, b := gateUpRingSession(m, p.RingBytes)
	s.ApplyExpertSpillPlacement(p)
	x := expertRingTestInput(H)
	run := func(layer int) {
		t.Helper()
		gate, up, down := expertName(layer, 0, "gate_proj.weight"), expertName(layer, 0, "up_proj.weight"), expertName(layer, 0, "down_proj.weight")
		fused, ok := q4kExpertInputHALWithLimitAndBF16(s, gate, up, x, H, H, 0, true, layer)
		if !ok {
			t.Fatalf("gate/up seam declined for layer %d", layer)
		}
		if _, ok := q4kExpertDownHALWithBF16(s, down, fused, H, H, true, layer); !ok {
			t.Fatalf("down seam declined for layer %d", layer)
		}
	}
	ringResidents := func() int {
		if s.expertRing == nil {
			return 0
		}
		return s.expertRing.residentCount()
	}
	run(0)
	if n := ringResidents(); n != 0 {
		t.Fatalf("spilled layer 0 left %d device ring residents, want 0", n)
	}
	run(1)
	if n := ringResidents(); n == 0 {
		t.Fatal("resident layer 1 never reached the device ring")
	}
	s.Close()
	gateUpRingFreedOnce(t, b)
}

func TestCPUOffloadNCPUMoEGradedPrefetchSkipsSpilledLayer(t *testing.T) {
	if compute.Default().Name() != "cpu-ref" || compute.Default().Caps().DeviceMemory {
		t.Fatal("requires the actual cpu-ref backend; recorder is software evidence only")
	}
	const H, L, E = 256, 3, 1
	m := expertSeamMultiLayerModel(t, H, L, E)
	wb := expertRingWeightBytes(t, m)
	p, err := NewGradedExpertSpillPlacement([]int{0, 1, 2}, []int64{3 * wb, 3 * wb, 3 * wb}, 0, 1<<40, 1)
	if err != nil {
		t.Fatalf("placement: %v", err)
	}
	s, b := gateUpRingSession(m, p.RingBytes)
	s.ApplyExpertSpillPlacement(p)
	picks := []routePick{{expert: 0, weight: 1}}
	residents := func() int {
		if s.expertRing == nil {
			return 0
		}
		return s.expertRing.residentCount()
	}
	s.prefetchActivatedExperts(0, picks)
	if n := residents(); n != 0 {
		t.Fatalf("prefetch of spilled layer 0 staged %d ring residents, want 0", n)
	}
	s.prefetchActivatedExperts(1, picks)
	if n := residents(); n == 0 {
		t.Fatal("prefetch of resident layer 1 staged nothing; the skip assertion above is vacuous")
	}
	s.Close()
	gateUpRingFreedOnce(t, b)
}

func TestCPUOffloadNCPUMoEPackedHostGEMVDeclinesSpilledSeam(t *testing.T) {
	if compute.Default().Name() != "cpu-ref" || compute.Default().Caps().DeviceMemory {
		t.Fatal("requires the actual cpu-ref backend; recorder is software evidence only")
	}
	const H, L, E = 256, 3, 1
	m := expertSeamMultiLayerModel(t, H, L, E)
	wb := expertRingWeightBytes(t, m)
	p, err := NewGradedExpertSpillPlacement([]int{0, 1, 2}, []int64{3 * wb, 3 * wb, 3 * wb}, 0, 1<<40, 1)
	if err != nil {
		t.Fatalf("placement: %v", err)
	}
	s, b := gateUpRingSession(m, p.RingBytes)
	s.ApplyExpertSpillPlacement(p)
	x := expertRingTestInput(H)
	seams := func(layer int) (gateUp, down bool) {
		t.Helper()
		gate, up, dn := expertName(layer, 0, "gate_proj.weight"), expertName(layer, 0, "up_proj.weight"), expertName(layer, 0, "down_proj.weight")
		fused, ok := q4kExpertInputHALWithLimitAndBF16(s, gate, up, x, H, H, 0, true, layer)
		if !ok {
			fused = make([]float32, H)
		}
		_, dok := q4kExpertDownHALWithBF16(s, dn, fused, H, H, true, layer)
		return ok, dok
	}
	m.SetHostExpertPackedGEMV(2)
	s.expertHostDecodeStep = true
	m.expertCheckpoint = ncpumoeQuantTier(t, L, ExpertCheckpointQ4K)
	if g, d := seams(0); !g || !d {
		t.Fatalf("packed host GEMV on, Q4_K tier: spilled layer 0 seams declined (gate/up=%v down=%v), want transient upload", g, d)
	}
	s.expertHostDecodeStep = false
	m.expertCheckpoint = ncpumoeQuantTier(t, L, ExpertCheckpointIQ2XXS)
	if g, d := seams(0); !g || !d {
		t.Fatalf("packed host GEMV on, outside decode: spilled layer 0 seams declined (gate/up=%v down=%v), want transient upload", g, d)
	}
	s.expertHostDecodeStep = true
	if g, d := seams(1); !g || !d {
		t.Fatalf("packed host GEMV on: resident layer 1 seams declined (gate/up=%v down=%v), want device", g, d)
	}
	gate := expertName(0, 0, "gate_proj.weight")
	if s.expertSpilledHostCompute(gate) {
		t.Fatal("resident spilled expert selected host compute; the packed plan would decline it")
	}
	manifest, q4k := map[string]tensorMeta{}, map[string]*q4kTensor{}
	for _, suffix := range []string{"gate_proj.weight", "up_proj.weight", "down_proj.weight"} {
		n := expertName(0, 0, suffix)
		if meta, ok := m.manifest[n]; ok {
			manifest[n] = meta
			delete(m.manifest, n)
		}
		q4k[n] = m.q4kw[n]
		delete(m.q4kw, n)
	}
	if !s.expertSpilledHostCompute(gate) {
		t.Fatal("tier-only IQ2_XXS spilled expert in a decode step did not select host compute")
	}
	down := expertName(0, 0, "down_proj.weight")
	m.q4kw[down] = q4k[down]
	if s.expertSpilledHostCompute(gate) {
		t.Fatal("gate selected host compute while its down sibling is resident")
	}
	delete(m.q4kw, down)
	s.expertHostDecodeStep = false
	if s.expertSpilledHostCompute(gate) {
		t.Fatal("host compute selected outside a decode step")
	}
	m.expertCheckpoint = ncpumoeQuantTier(t, L, ExpertCheckpointQ4K)
	s.expertHostDecodeStep = true
	if s.expertSpilledHostCompute(gate) {
		t.Fatal("Q4_K spilled expert selected host compute without a device-order kernel")
	}
	s.expertHostDecodeStep = false
	m.expertCheckpoint = nil
	for n, meta := range manifest {
		m.manifest[n] = meta
	}
	for n, qt := range q4k {
		m.q4kw[n] = qt
	}
	m.ClearHostExpertPackedGEMV()
	if g, d := seams(0); !g || !d {
		t.Fatalf("packed host GEMV off: spilled layer 0 seams declined (gate/up=%v down=%v), want transient upload", g, d)
	}
	s.Close()
	gateUpRingFreedOnce(t, b)
}
