package model

import (
	"bytes"
	"errors"
	"strconv"
	"strings"
	"testing"
)

// v41_static_install_test.go: load-path witnesses for InstallV41StaticPlacement (ticket
// ds41-hybrid-serve-20261202, lane P2 fix W2). The fixture is the checkpoint-tier session
// fixture: two routed experts of one layer, stored as Q2_K and Q3_K slabs behind a tier.

// v41StaticInstallFixture returns a tier-backed model whose device ring budget covers exactly
// the one layer (layer 0 is 2*f.budget bytes).
func v41StaticInstallFixture(t *testing.T) *checkpointSessionFixture {
	t.Helper()
	f := newCheckpointSessionFixture(t, false)
	if err := f.tier.SetDeviceRingBudget(2 * f.budget); err != nil {
		t.Fatal(err)
	}
	return f
}

// fak-test:justify why=contract when=changed:internal/model/**
// fak-test:runtime fast est=1s lane=default
func TestV41StaticInstallOffLeavesModelUntouched(t *testing.T) {
	t.Setenv(V41StaticPlacementEnvVar, "")
	f := v41StaticInstallFixture(t)
	var log bytes.Buffer
	_, installed, err := f.m.InstallV41StaticPlacement(f.be, 2*f.budget, 1<<40, &log)
	if err != nil {
		t.Fatalf("flag off: unexpected error %v", err)
	}
	if installed {
		t.Fatal("flag off: placement installed")
	}
	if f.m.v41Hybrid != nil {
		t.Fatal("flag off: Model.v41Hybrid set")
	}
	if f.m.sharedExpertRings != nil {
		t.Fatal("flag off: device ring enabled")
	}
	if log.Len() != 0 {
		t.Fatalf("flag off: unexpected log %q", log.String())
	}
}

// fak-test:justify why=contract when=changed:internal/model/**
// fak-test:runtime fast est=1s lane=default
func TestV41StaticInstallOnInstallsHybridAndPinSet(t *testing.T) {
	t.Setenv(V41StaticPlacementEnvVar, "1")
	f := v41StaticInstallFixture(t)
	var log bytes.Buffer
	free := v41StaticKVReserveBytes + 2*f.budget
	summary, installed, err := f.m.InstallV41StaticPlacement(f.be, 2*f.budget, free, &log)
	if err != nil {
		t.Fatalf("install: %v", err)
	}
	if !installed {
		t.Fatal("flag on: placement not installed")
	}
	if f.m.v41Hybrid == nil {
		t.Fatal("flag on: Model.v41Hybrid not set")
	}
	if got := summary.Placement.DeviceLayers; len(got) != 1 || got[0] != 0 || len(summary.Placement.HostLayers) != 0 {
		t.Fatalf("placement device=%v host=%v, want device=[0] host=[]", got, summary.Placement.HostLayers)
	}
	if summary.Pin.Pinned != 6 {
		t.Fatalf("pinned %d projections, want 6 (2 experts x 3 projections)", summary.Pin.Pinned)
	}
	sh := f.m.SharedExpertRingFor(f.be)
	if sh == nil || sh.ring.residentCount() != 6 {
		t.Fatalf("pin set not populated: ring=%v resident=%d", sh != nil, residentCountOf(sh))
	}
	line := log.String()
	want := "moe static placement: device_layers=1 host_layers=0 device_bytes=" + strconv.FormatInt(2*f.budget, 10) + " host_bytes=0 preload_s="
	if !strings.HasPrefix(line, want) || !strings.Contains(line, " pinned=6\n") {
		t.Fatalf("summary line %q, want prefix %q and pinned=6", line, want)
	}
	// Two lines: the placement summary, then the hot-expert residency summary (ticket
	// ds41-hot-expert-residency-20261202). The residency line carries the planned pin count and
	// the expected host bytes per token.
	lines := strings.Split(strings.TrimSuffix(line, "\n"), "\n")
	if len(lines) != 2 || !strings.HasPrefix(lines[1], "moe hot expert residency: pinned_experts=") {
		t.Fatalf("want placement line then residency line, got %q", line)
	}
}

// fak-test:justify why=contract when=changed:internal/model/**
// fak-test:runtime fast est=1s lane=default
func TestV41StaticInstallFailsClosedWithoutFit(t *testing.T) {
	t.Setenv(V41StaticPlacementEnvVar, "1")
	f := v41StaticInstallFixture(t)
	// Free VRAM below the reserve plus the layer: the non-routed set does not fit, so planning refuses.
	_, installed, err := f.m.InstallV41StaticPlacement(f.be, 2*f.budget, v41StaticKVReserveBytes-1, nil)
	if !errors.Is(err, ErrV41StaticPlacement) {
		t.Fatalf("want ErrV41StaticPlacement, got %v", err)
	}
	if installed || f.m.v41Hybrid != nil {
		t.Fatal("refused install left hybrid state behind")
	}
	if f.m.sharedExpertRings != nil && f.m.sharedExpertRings[f.be] != nil && f.m.sharedExpertRings[f.be].ring.residentCount() != 0 {
		t.Fatal("refused install left pinned residents")
	}

	// Fits the plan but the tier has no declared device ring budget: preload refuses.
	g := newCheckpointSessionFixture(t, false)
	_, installed, err = g.m.InstallV41StaticPlacement(g.be, 2*g.budget, v41StaticKVReserveBytes+2*g.budget, nil)
	if !errors.Is(err, ErrV41StaticPlacement) || installed || g.m.v41Hybrid != nil {
		t.Fatalf("undeclared ring budget: installed=%v err=%v", installed, err)
	}

	// No checkpoint tier at all.
	var bare Model
	if _, _, err := bare.InstallV41StaticPlacement(f.be, 2*f.budget, 1<<40, nil); !errors.Is(err, ErrV41StaticPlacement) {
		t.Fatalf("no tier: want ErrV41StaticPlacement, got %v", err)
	}
}

func residentCountOf(sh *SharedExpertRing) int {
	if sh == nil || sh.ring == nil {
		return -1
	}
	return sh.ring.residentCount()
}

// fak-test:justify why=contract when=changed:internal/model/**
// fak-test:runtime fast est=1s lane=default
// A later device layer that cannot pin (here a repeated layer whose budget is already spent)
// must evict the pins the earlier layers admitted, leaving no partial device pin set.
func TestV41StaticPinRollsBackEarlierLayersOnLaterFailure(t *testing.T) {
	f := v41StaticInstallFixture(t)
	sh, err := f.m.EnableSharedExpertRing(f.be)
	if err != nil {
		t.Fatal(err)
	}
	placement := V41StaticPlacementOutcome{DeviceLayers: []int{0, 0}}
	if _, err := v41StaticPinDeviceLayers(sh.ring, f.tier, placement); !errors.Is(err, ErrV41StaticPlacement) {
		t.Fatalf("want ErrV41StaticPlacement from the later layer, got %v", err)
	}
	if n := sh.ring.residentCount(); n != 0 {
		t.Fatalf("rollback left %d pinned residents, want 0", n)
	}
}

func TestMoEStaticInstallWithSpecMultiFamily(t *testing.T) {
	t.Setenv(MoEStaticPlacementEnvVar, "1")
	specs := []MoEModelSpec{
		{Name: "deepseek41", NumExperts: 2, NumExpertsPerTok: 1, KVReserveBytes: 1 << 20},
		{Name: "qwen3_moe", NumExperts: 2, NumExpertsPerTok: 1, KVReserveBytes: 1 << 20},
	}
	for _, spec := range specs {
		t.Run(spec.Name, func(t *testing.T) {
			f := v41StaticInstallFixture(t)
			var log bytes.Buffer
			free := spec.KVReserveBytes + 2*f.budget
			summary, installed, err := f.m.InstallMoEStaticPlacementWithSpec(f.be, 2*f.budget, free, spec, &log)
			if err != nil {
				t.Fatalf("install %s: %v", spec.Name, err)
			}
			if !installed {
				t.Fatalf("%s: expected installed=true", spec.Name)
			}
			if len(summary.Placement.DeviceLayers) != 1 || summary.Pin.Pinned != 6 {
				t.Fatalf("%s: device=%v pinned=%d", spec.Name, summary.Placement.DeviceLayers, summary.Pin.Pinned)
			}
		})
	}
}
