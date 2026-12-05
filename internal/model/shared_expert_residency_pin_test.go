package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func sharedExpertNames(layer int) []string {
	return []string{
		layerName(layer, "mlp.shared_experts.gate_proj.weight"),
		layerName(layer, "mlp.shared_experts.up_proj.weight"),
		layerName(layer, "mlp.shared_experts.down_proj.weight"),
	}
}

func TestSharedExpertIsDevicePinnedAcrossTokens(t *testing.T) {
	path, cfg := writeTinyGLMDsaSafetensorsFixture(t, "F32", true, false, true /*withMoE*/, true /*withSharedExperts*/)
	m, err := LoadSafetensors(path, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensors: %v", err)
	}
	if !m.Cfg.isGLMMoeDsa() || !m.Cfg.IsMoE() || m.Cfg.NSharedExperts == 0 {
		t.Fatalf("fixture is not a glm_moe_dsa MoE model with shared experts (isGLMMoeDsa=%v IsMoE=%v NSharedExperts=%d)",
			m.Cfg.isGLMMoeDsa(), m.Cfg.IsMoE(), m.Cfg.NSharedExperts)
	}
	sharedLayers := []int{0, 1}
	routedNames := []string{
		expertName(0, 0, "gate_proj.weight"),
		expertName(0, 1, "up_proj.weight"),
		expertName(0, 0, "down_proj.weight"),
		expertName(1, 0, "gate_proj.weight"),
		expertName(1, 1, "up_proj.weight"),
		expertName(1, 0, "down_proj.weight"),
	}

	rec := newRecordingBackend(compute.Default())
	s := m.NewBackendSession(rec)
	s.CPUOffloadExperts = true // drives the splitKernel: routed -> host, shared -> device

	prompt := []int{3, 17, 5, 23}
	s.Prefill(prompt)
	seenShared := 0
	for _, l := range sharedLayers {
		for _, name := range sharedExpertNames(l) {
			if !rec.sawName(name) {
				t.Errorf("prefill: shared expert %q never reached the DEVICE backend - it must be device-pinned (#1304)", name)
			} else {
				seenShared++
			}
		}
	}
	if seenShared == 0 {
		t.Fatalf("prefill ran NO shared expert on the device - the name probe is broken (seen=%v)", rec.namesSeen())
	}

	for _, name := range routedNames {
		if rec.sawName(name) {
			t.Errorf("offload-hybrid reached routed expert %q on the DEVICE backend; the routed class must be host-offloaded under --n-cpu-moe", name)
		}
	}
	onHost := s.expertSpillOnHost()
	routedOnHost := 0
	for _, l := range sharedLayers {
		for _, name := range sharedExpertNames(l) {
			if onHost(name) {
				t.Errorf("session placement predicate routed shared expert %q to HOST - it must be device-pinned (#1304)", name)
			}
		}
	}
	for _, name := range routedNames {
		if onHost(name) {
			routedOnHost++
		}
	}
	if routedOnHost == 0 {
		t.Fatalf("no routed expert is host-routed by the session predicate - the split is inert, so the shared-expert assertions would pass vacuously")
	}

	sharedGate := sharedExpertNames(0)[0]
	prevShared := rec.names[sharedGate]
	for step := 0; step < 4; step++ {
		next := []int{11, 7, 29, 2}[step]
		l := s.Step(next)
		if len(l) != cfg.VocabSize {
			t.Fatalf("step %d: logits shape %d, want vocab %d", step, len(l), cfg.VocabSize)
		}
		nowShared := rec.names[sharedGate]
		if nowShared <= prevShared {
			t.Fatalf("step %d: shared expert %q device MatMul count did not increase (%d -> %d) - it is not being run on the device every token",
				step, sharedGate, prevShared, nowShared)
		}
		prevShared = nowShared
		for _, name := range routedNames {
			if rec.sawName(name) {
				t.Fatalf("step %d: routed expert %q reached the DEVICE backend mid-trace - the routed class must stay host-offloaded", step, name)
			}
		}
	}
	t.Logf("shared expert %q ran on the DEVICE on all %d tokens (%d device MatMuls), routed experts stayed host-offloaded (%d routed names predicated to host)",
		sharedGate, 1+4, rec.names[sharedGate], routedOnHost)
}

func TestGradedSpillNeverHostsSharedExpert(t *testing.T) {
	m := expertSpillTestModel([]int{0, 1, 2}, nil, 2, 64)
	moeLayers := m.MoEExpertLayers()
	if len(moeLayers) != 3 {
		t.Fatalf("expertSpillTestModel MoE layers = %v, want [0 1 2]", moeLayers)
	}
	for _, grade := range []int{0, 1, 2, 3} {
		s := &Session{M: m, CPUOffloadExperts: true, ExpertSpillLayers: grade}
		onHost := s.expertSpillOnHost()
		for _, l := range moeLayers {
			for _, name := range sharedExpertNames(l) {
				if onHost(name) {
					t.Errorf("ExpertSpillLayers=%d: onHost(%q) = true, want false - the shared expert is device-pinned on every grade (#1304)", grade, name)
				}
			}
		}
		routedToHost := 0
		for i, l := range moeLayers {
			for _, suffix := range []string{"gate_proj.weight", "up_proj.weight", "down_proj.weight"} {
				name := expertName(l, 0, suffix)
				got := onHost(name)
				want := grade == 0 || i < grade
				if got != want {
					t.Errorf("ExpertSpillLayers=%d: onHost(routed %q) = %v, want %v", grade, name, got, want)
				}
				if got {
					routedToHost++
				}
			}
		}
		if grade > 0 && routedToHost == 0 {
			t.Fatalf("ExpertSpillLayers=%d spilled no routed expert - the graded arm is inert, so the shared-expert assertions are vacuous", grade)
		}
	}
}

func TestSharedExpertStaysOutOfRoutedExpertRing(t *testing.T) {
	const H = 256
	m := expertRingTestModel(t, H, 2)
	sharedName := "model.layers.0.mlp.shared_experts.gate_proj.weight"
	m.q4kw[sharedName] = m.q4kw[expertName(0, 0, "gate_proj.weight")]

	perWeight := expertRingWeightBytes(t, m)
	s := expertRingSession(m, perWeight*6) // budget for exactly two whole routed experts

	s.weightHALQ4K(sharedName, m.q4kw[sharedName])
	if _, ok := s.halW["q4k:"+sharedName]; !ok {
		t.Fatalf("shared expert %q did not take permanent halW residency", sharedName)
	}
	if s.expertRing != nil {
		t.Fatalf("staging the shared expert built a routed-expert ring (resident=%d) - the shared expert must stay out of the bounded ring", s.expertRing.residentCount())
	}

	routed := []string{
		expertName(0, 0, "gate_proj.weight"),
		expertName(0, 0, "up_proj.weight"),
		expertName(0, 0, "down_proj.weight"),
		expertName(0, 1, "gate_proj.weight"),
		expertName(0, 1, "up_proj.weight"),
		expertName(0, 1, "down_proj.weight"),
	}
	for _, name := range routed {
		s.weightHALQ4K(name, m.q4kw[name])
	}
	if s.expertRing == nil {
		t.Fatalf("staging routed experts under a declared budget did not build the ring")
	}
	for _, name := range routed {
		if !s.expertRing.isResident("q4k:" + name) {
			t.Fatalf("routed expert %q did not take bounded ring residency", name)
		}
		if _, ok := s.halW["q4k:"+name]; ok {
			t.Fatalf("routed expert %q ALSO landed in the permanent halW memoizer", name)
		}
	}
	if _, ok := s.halW["q4k:"+sharedName]; !ok {
		t.Fatalf("shared expert %q lost its permanent residency after routed experts entered the ring", sharedName)
	}
	if s.expertRing.isResident("q4k:" + sharedName) {
		t.Fatalf("shared expert %q was admitted to the routed-expert ring after routed staging", sharedName)
	}

	before := s.ExpertRing()
	for token := 0; token < 8; token++ {
		s.weightHALQ4K(sharedName, m.q4kw[sharedName])
	}
	after := s.ExpertRing()
	if after.Evictions != before.Evictions || after.PageIns != before.PageIns || after.Lookups != before.Lookups {
		t.Fatalf("shared-expert staging perturbed the ring ledger: before %+v after %+v", before, after)
	}
	if s.expertRing.isResident("q4k:" + sharedName) {
		t.Fatalf("shared expert %q appeared in the ring after repeated staging", sharedName)
	}
	t.Logf("shared expert stayed permanently resident and out of the routed-expert ring; ring evictions=%d pageIns=%d lookups=%d over the trace", after.Evictions, after.PageIns, after.Lookups)
}
