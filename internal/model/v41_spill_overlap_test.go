package model

import (
	"bytes"
	"errors"
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41_spill_overlap_test.go — witnesses for the FAK_V41_SPILL_OVERLAP host
// routed sum (v41_spill_overlap.go). Layer-level oracle: the full decode step
// needs a full-geometry V4.1 stack, which no unit fixture builds cheaply, so
// the bit-exactness oracle drives m.v41StartSpillOverlap + join directly and
// compares it to the serial per-pick loop on the same geometry, tier, graded
// placement and packed host GEMV.

const (
	spillOverlapH       = 256
	spillOverlapI       = 256
	spillOverlapExperts = 3
	spillOverlapSpilled = 0 // graded placement spills MoE layer 0 only
	spillOverlapResid   = 1 // MoE layer 1 stays device-resident
)

// spillOverlapModel builds a full-geometry (HeadDim == v41KVLoraRank, no
// DeepSeekV41 metadata, so v41ForwardGeometry admits it) model whose layer-0
// routed experts live only in the checkpoint tier as quant, plus f32 shared
// expert weights in the manifest. Layer 1 has no routed tensors at all.
func spillOverlapModel(t *testing.T, quant ExpertCheckpointQuant, kind kQuantKind) *Model {
	t.Helper()
	cfg := expertHALTestConfig(spillOverlapH)
	cfg.ModelType = "deepseek41"
	cfg.NumLayers = 2
	cfg.HeadDim = v41KVLoraRank
	cfg.NumExperts = spillOverlapExperts
	cfg.NumExpertsPerTok = 2
	cfg.MoEIntermediateSize = spillOverlapI
	cfg.SwigluLimit = 7

	tier := NewExpertCheckpointTier(0)
	for p, proj := range []string{"gate_proj", "up_proj", "down_proj"} {
		rows, cols := spillOverlapI, spillOverlapH
		if p == 2 {
			rows, cols = spillOverlapH, spillOverlapI
		}
		nblk := cols / kind.blockWeights()
		var slab []byte
		for e := 0; e < spillOverlapExperts; e++ {
			slab = append(slab, hostPackedRaw(kind, rows, nblk, uint32(0x51ab1e+97*p+31*e))...)
		}
		err := tier.AddShard(bytes.NewReader(slab), int64(len(slab)), []FusedExpertTensor{{
			Name: proj, Layer: spillOverlapSpilled, Proj: proj, Arch: "deepseek41", Quant: quant,
			Experts: spillOverlapExperts, Rows: rows, Cols: cols,
		}})
		if err != nil {
			t.Fatal(err)
		}
	}

	I, H := spillOverlapI, spillOverlapH
	var tensors []synthTensor
	for l := 0; l < cfg.NumLayers; l++ {
		tensors = append(tensors,
			synthTensor{layerName(l, "ffn.shared_experts.w1.weight"), []int{I, H}},
			synthTensor{layerName(l, "ffn.shared_experts.w3.weight"), []int{I, H}},
			synthTensor{layerName(l, "ffn.shared_experts.w2.weight"), []int{H, I}},
		)
	}
	man, raw := synthBuildRaw(tensors, func(name string, next func() float32) float32 {
		return synthMatmulFill(name, next)
	})
	m := &Model{Cfg: cfg, manifest: map[string]tensorMeta{}}
	for k, v := range man {
		v.Offset += len(m.raw)
		m.manifest[k] = v
	}
	m.raw = append(m.raw, raw...)
	m.SetExpertCheckpoint(tier)
	return m
}

// spillOverlapSession returns a cpu-ref session whose graded placement spills
// MoE layer 0 (ring-bounded device residency for layer 1) and whose scratch
// owner is that session, so the overlap eligibility sees a real owner.
func spillOverlapSession(t *testing.T, m *Model) (*Session, *v41ProjScratch) {
	t.Helper()
	p, err := NewGradedExpertSpillPlacement([]int{spillOverlapSpilled, spillOverlapResid},
		[]int64{1 << 20, 1 << 20}, 0, 1<<40, 1)
	if err != nil {
		t.Fatalf("placement: %v", err)
	}
	s := &Session{M: m, Backend: compute.Default(), halW: map[string]compute.Tensor{}}
	s.ApplyExpertSpillPlacement(p)
	// The overlap serves stepV41's single-token decode only: graded spilled picks are
	// host-computed there and nowhere else (expertSpilledHostCompute), so the fixture
	// stands inside that step.
	s.expertHostDecodeStep = true
	t.Cleanup(s.Close)
	return s, &v41ProjScratch{gatherOps: &v41DeviceGatherOps{owner: s}}
}

// spillOverlapPicks is a decode pick set with a repeated expert, so the
// stable slot order on equal experts is part of the oracle.
func spillOverlapPicks() []routePick {
	return []routePick{{expert: 2, weight: 0.3}, {expert: 0, weight: 0.6}, {expert: 1, weight: 0.5}, {expert: 0, weight: 0.25}}
}

// spillOverlapSerialSum is the serial per-pick loop the production path runs
// when the overlap declines: v41IncrementalExpert per pick, then the host
// routed sum (device sum nil).
func spillOverlapSerialSum(t *testing.T, m *Model, l int, picks []routePick, x []float32, scratch *v41ProjScratch) []float32 {
	t.Helper()
	rows := make([][]float32, len(picks))
	for slot, pick := range picks {
		y, err := m.v41IncrementalExpert(l, "ffn.experts."+itoa(pick.expert), x, pick.weight, scratch)
		if err != nil {
			t.Fatalf("serial pick %d (expert %d): %v", slot, pick.expert, err)
		}
		rows[slot] = append([]float32(nil), y...)
	}
	sum, err := v41FullRoutedSumWith(l, picks, rows, m.Cfg.HiddenSize, nil)
	if err != nil {
		t.Fatalf("serial routed sum: %v", err)
	}
	return sum
}

// spillOverlapEngaged is the engagement witness: the overlap started (non-nil)
// and its goroutine produced a routed sum of the model width.
func spillOverlapEngaged(t *testing.T, m *Model, l int, picks []routePick, x []float32, scratch *v41ProjScratch) *v41SpillOverlap {
	t.Helper()
	o := m.v41StartSpillOverlap(l, picks, x, scratch)
	if o == nil {
		t.Fatalf("overlap not engaged for layer %d: v41StartSpillOverlap returned nil", l)
	}
	return o
}

// TestSpillOverlapLayerOracleBitIdenticalToSerial: for each packed-GEMV-admitted
// k-quant and several decode inputs and pick sets, the overlap's routed sum
// and the overlap-plus-device-shared-add output are bit-identical to the serial
// per-pick loop and the serial shared-add. Each arm uses a fresh session and
// scratch. Engagement is asserted (overlap non-nil) on every case.
//
// fak-test:runtime fast est=2s lane=default
func TestSpillOverlapLayerOracleBitIdenticalToSerial(t *testing.T) {
	restore := v41SpillOverlapOptedIn
	t.Cleanup(func() { v41SpillOverlapOptedIn = restore })
	v41SpillOverlapOptedIn = func() bool { return true }

	routeCfg := v41RouterConfig{Experts: spillOverlapExperts, TopK: 2, SharedCount: 1}
	picksSets := [][]routePick{
		spillOverlapPicks(),
		{{expert: 1, weight: 0.75}, {expert: 2, weight: 0.125}},
	}
	phases := []float64{0.3, 1.1}
	// IQ2_XXS and Q2_K are the packed-admitted k-quants; Q4K is declined by
	// v41PlanHostPackedExpert and is never used here. Only a quant with a bit-exact
	// device-order host kernel (deviceOrderHostExpert: IQ2_XXS today) is host-computed,
	// so Q2_K must keep the serial device-seam path and the overlap must decline it.
	quants := []struct {
		name        string
		quant       ExpertCheckpointQuant
		kind        kQuantKind
		hostCompute bool
	}{
		{"IQ2_XXS", ExpertCheckpointIQ2XXS, kindIQ2XXS, true},
		{"Q2_K", ExpertCheckpointQ2K, kindQ2K, false},
	}
	for _, tc := range quants {
		t.Run(tc.name, func(t *testing.T) {
			for ci, picks := range picksSets {
				for _, phase := range phases {
					m := spillOverlapModel(t, tc.quant, tc.kind)
					m.SetHostExpertPackedGEMV(2)
					x := hostPackedInput(spillOverlapH, phase)

					// Serial arm: fresh session, fresh scratch.
					sSerial, scSerial := spillOverlapSession(t, m)
					hostCompute := sSerial.expertSpilledHostCompute(layerName(spillOverlapSpilled, "ffn.experts.0.w1.weight"))
					if hostCompute != tc.hostCompute {
						t.Fatalf("precondition: layer-0 routed expert host-compute = %v, want %v", hostCompute, tc.hostCompute)
					}
					if !tc.hostCompute {
						if o := m.v41StartSpillOverlap(spillOverlapSpilled, picks, x, scSerial); o != nil {
							o.settle()
							t.Fatalf("case %d phase %v: overlap engaged on a quant without a device-order host kernel", ci, phase)
						}
						continue
					}
					want := spillOverlapSerialSum(t, m, spillOverlapSpilled, picks, x, scSerial)
					wantOut, err := m.v41SharedExpertAddThenForStep(spillOverlapSpilled, x, want, m.Cfg, routeCfg, scSerial, nil, nil)
					if err != nil {
						t.Fatalf("serial shared add: %v", err)
					}

					// Overlap arm: fresh session, fresh scratch.
					_, scOverlap := spillOverlapSession(t, m)
					o := spillOverlapEngaged(t, m, spillOverlapSpilled, picks, x, scOverlap)
					gotSum, err := o.join()
					if err != nil {
						t.Fatalf("case %d phase %v: join: %v", ci, phase, err)
					}
					requireSameBits(t, tc.name+" routed sum", gotSum, want)

					_, scOverlap2 := spillOverlapSession(t, m)
					o2 := spillOverlapEngaged(t, m, spillOverlapSpilled, picks, x, scOverlap2)
					gotOut, err := m.v41SpillOverlapSharedAdd(o2, spillOverlapSpilled, x, m.Cfg, routeCfg, scOverlap2)
					if err != nil {
						t.Fatalf("overlap shared add: %v", err)
					}
					requireSameBits(t, tc.name+" routed+shared", gotOut, wantOut)
				}
			}
		})
	}
}

// TestSpillOverlapEligibility: the flag, a non-spilled layer, device-only
// policy, the GEMV switch, and nil operands each keep the serial loop (nil).
// The positive control proves the same inputs engage when eligible.
func TestSpillOverlapEligibility(t *testing.T) {
	restore := v41SpillOverlapOptedIn
	t.Cleanup(func() { v41SpillOverlapOptedIn = restore })

	m := spillOverlapModel(t, ExpertCheckpointIQ2XXS, kindIQ2XXS)
	m.SetHostExpertPackedGEMV(2)
	x := hostPackedInput(spillOverlapH, 0.3)
	picks := spillOverlapPicks()

	t.Run("positive-control", func(t *testing.T) {
		v41SpillOverlapOptedIn = func() bool { return true }
		_, sc := spillOverlapSession(t, m)
		if m.v41StartSpillOverlap(spillOverlapSpilled, picks, x, sc) == nil {
			t.Fatal("eligible spilled layer did not engage")
		}
	})

	t.Run("flag-off", func(t *testing.T) {
		v41SpillOverlapOptedIn = func() bool { return false }
		_, sc := spillOverlapSession(t, m)
		if o := m.v41StartSpillOverlap(spillOverlapSpilled, picks, x, sc); o != nil {
			t.Fatal("flag off started the overlap")
		}
	})

	t.Run("non-spilled-layer", func(t *testing.T) {
		v41SpillOverlapOptedIn = func() bool { return true }
		_, sc := spillOverlapSession(t, m)
		if o := m.v41StartSpillOverlap(spillOverlapResid, picks, x, sc); o != nil {
			t.Fatal("device-resident layer 1 started the overlap; a non-spilled pick must keep the serial loop")
		}
	})

	t.Run("device-only-policy", func(t *testing.T) {
		v41SpillOverlapOptedIn = func() bool { return true }
		s, sc := spillOverlapSession(t, m)
		s.executionPolicy = ExecutionPolicyDeviceOnly
		if o := m.v41StartSpillOverlap(spillOverlapSpilled, picks, x, sc); o != nil {
			t.Fatal("device-only policy started the overlap")
		}
	})

	t.Run("gemv-off", func(t *testing.T) {
		v41SpillOverlapOptedIn = func() bool { return true }
		off := spillOverlapModel(t, ExpertCheckpointIQ2XXS, kindIQ2XXS)
		_, sc := spillOverlapSession(t, off)
		if o := off.v41StartSpillOverlap(spillOverlapSpilled, picks, x, sc); o != nil {
			t.Fatal("packed host GEMV off started the overlap")
		}
	})

	t.Run("nil-operands", func(t *testing.T) {
		v41SpillOverlapOptedIn = func() bool { return true }
		_, sc := spillOverlapSession(t, m)
		var nilModel *Model
		if nilModel.v41StartSpillOverlap(spillOverlapSpilled, picks, x, sc) != nil {
			t.Fatal("nil model started the overlap")
		}
		if m.v41StartSpillOverlap(spillOverlapSpilled, picks, x, nil) != nil {
			t.Fatal("nil scratch started the overlap")
		}
		if m.v41StartSpillOverlap(spillOverlapSpilled, nil, x, sc) != nil {
			t.Fatal("empty picks started the overlap")
		}
	})
}

// TestSpillOverlapJoinReraisesPanic: a panic carried from the goroutine is
// re-raised on the first join; a second join does not re-raise and reports a
// typed error.
func TestSpillOverlapJoinReraisesPanic(t *testing.T) {
	done := make(chan struct{})
	close(done)
	o := &v41SpillOverlap{done: done, recovered: "boom", panicked: true}

	func() {
		defer func() {
			if r := recover(); r != "boom" {
				t.Fatalf("first join recovered %v, want the goroutine panic %q", r, "boom")
			}
		}()
		_, _ = o.join()
		t.Fatal("first join did not re-raise the goroutine panic")
	}()

	sum, err := o.join()
	if sum != nil || !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("second join = (%v, %v), want (nil, ErrV41ForwardStage)", sum, err)
	}
}

// TestSpillOverlapJoinPropagatesError: the goroutine's error reaches the
// joiner unchanged.
func TestSpillOverlapJoinPropagatesError(t *testing.T) {
	done := make(chan struct{})
	close(done)
	want := errors.New("routed expert fault")
	o := &v41SpillOverlap{done: done, err: want}
	if _, err := o.join(); err != want {
		t.Fatalf("join err = %v, want %v", err, want)
	}
}

// TestSpillOverlapSharedAddRoutedErrorOutranksShared: when both the routed
// goroutine and the device shared expert fail, the routed error is reported,
// matching the serial order (routed is computed first).
func TestSpillOverlapSharedAddRoutedErrorOutranksShared(t *testing.T) {
	m := spillOverlapModel(t, ExpertCheckpointIQ2XXS, kindIQ2XXS)
	_, sc := spillOverlapSession(t, m)
	routeCfg := v41RouterConfig{Experts: spillOverlapExperts, TopK: 2, SharedCount: 1}
	short := make([]float32, spillOverlapH-1) // shared expert rejects a wrong width

	done := make(chan struct{})
	close(done)
	routedErr := errors.New("routed fault")
	o := &v41SpillOverlap{done: done, err: routedErr}
	out, err := m.v41SpillOverlapSharedAdd(o, spillOverlapSpilled, short, m.Cfg, routeCfg, sc)
	if !errors.Is(err, routedErr) || out != nil {
		t.Fatalf("routed+shared failure = (%v, %v), want the routed error", out, err)
	}

	// Shared-only failure: the routed sum is fine, so the shared error surfaces.
	done2 := make(chan struct{})
	close(done2)
	o2 := &v41SpillOverlap{done: done2, sum: make([]float32, spillOverlapH)}
	out, err = m.v41SpillOverlapSharedAdd(o2, spillOverlapSpilled, short, m.Cfg, routeCfg, sc)
	if err == nil || out != nil || errors.Is(err, routedErr) {
		t.Fatalf("shared-only failure = (%v, %v), want a shared error", out, err)
	}
}

// TestSpillOverlapSharedAddJoinsOnSharedPanic: if the device shared expert
// panics, the overlap is still joined (the goroutine cannot outlive the layer)
// and the panic is re-raised to the caller.
func TestSpillOverlapSharedAddJoinsOnSharedPanic(t *testing.T) {
	m := spillOverlapModel(t, ExpertCheckpointIQ2XXS, kindIQ2XXS)
	done := make(chan struct{})
	close(done)
	o := &v41SpillOverlap{done: done, sum: make([]float32, spillOverlapH)}
	routeCfg := v41RouterConfig{Experts: spillOverlapExperts, TopK: 2, SharedCount: 1}
	x := hostPackedInput(spillOverlapH, 0.3)

	func() {
		defer func() {
			if recover() == nil {
				t.Fatal("shared-expert panic was swallowed")
			}
		}()
		// A nil scratch makes the shared expert panic on its first field read.
		_, _ = m.v41SpillOverlapSharedAdd(o, spillOverlapSpilled, x, m.Cfg, routeCfg, nil)
	}()
	if !o.joined {
		t.Fatal("overlap was not joined when the shared expert panicked")
	}
}

// TestSpillOverlapSharedAddMatchesSerialHostAdd: the overlap's shared add with
// no device accumulator equals v41SharedExpertAddThenForStep on the same input
// and routed sum, bit for bit, on an already-complete overlap.
func TestSpillOverlapSharedAddMatchesSerialHostAdd(t *testing.T) {
	m := spillOverlapModel(t, ExpertCheckpointQ2K, kindQ2K)
	routeCfg := v41RouterConfig{Experts: spillOverlapExperts, TopK: 2, SharedCount: 1}
	x := hostPackedInput(spillOverlapH, 0.9)
	routed := make([]float32, spillOverlapH)
	for i := range routed {
		routed[i] = float32(math.Sin(float64(i)*0.11)) * 0.25
	}
	_, scA := spillOverlapSession(t, m)
	want, err := m.v41SharedExpertAddThenForStep(spillOverlapSpilled, x, routed, m.Cfg, routeCfg, scA, nil, nil)
	if err != nil {
		t.Fatalf("serial shared add: %v", err)
	}
	_, scB := spillOverlapSession(t, m)
	done := make(chan struct{})
	close(done)
	o := &v41SpillOverlap{done: done, sum: routed}
	got, err := m.v41SpillOverlapSharedAdd(o, spillOverlapSpilled, x, m.Cfg, routeCfg, scB)
	if err != nil {
		t.Fatalf("overlap shared add: %v", err)
	}
	requireSameBits(t, "shared add", got, want)
}
