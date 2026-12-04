package ggufload

import (
	"context"
	"errors"
	"os"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func TestHotPathKVPackedRingCheckpointKeepsColdReset(t *testing.T) {
	for _, dtype := range []Inkling2KVDType{Inkling2KVF16, Inkling2KVFP8} {
		t.Run(dtype.String(), func(t *testing.T) {
			r, d := inkling2RewindFixture(t, false)
			r.s.localKVDtype = dtype
			r.s.pos = 1
			if err := r.Checkpoint(1); err != nil {
				t.Fatalf("checkpoint without any overwritten ring rows: %v", err)
			}
			r.s.pos = 6
			if err := r.Checkpoint(2); !errors.Is(err, ErrInkling2CheckpointUnavailable) {
				t.Fatalf("checkpoint with overwritten %s ring rows: %v", dtype, err)
			}
			if err := r.Restore(); !errors.Is(err, ErrInkling2NoCheckpoint) || r.Pos() != 6 {
				t.Fatalf("refused checkpoint restore: pos=%d err=%v", r.Pos(), err)
			}
			for i := range d.rows(r.s.hist[1]) {
				d.rows(r.s.hist[1])[i] = 1
			}
			if err := r.Reset(); err != nil || r.Pos() != 0 {
				t.Fatalf("cold reset after refused checkpoint: pos=%d err=%v", r.Pos(), err)
			}
			for i, got := range d.rows(r.s.hist[1]) {
				if got != 0 {
					t.Fatalf("cold reset history[%d] = %v", i, got)
				}
			}
		})
	}
}

func TestHotPathKVHostParkingRefusesPackedState(t *testing.T) {
	for _, tc := range []struct {
		name  string
		local Inkling2KVDType
		asym  bool
	}{
		{name: "local-f16", local: Inkling2KVF16},
		{name: "local-fp8", local: Inkling2KVFP8},
		{name: "global-asym", asym: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, d := inkling2RewindFixture(t, false)
			boundary := model.Inkling2SnapshotBoundary{Kind: model.Inkling2SnapshotBoundaryTurnEnd, Pos: r.Pos()}
			snap, err := r.SnapshotState(boundary, 1, "test-model")
			if err != nil {
				t.Fatal(err)
			}
			r.s.localKVDtype, r.s.kvAsym = tc.local, tc.asym
			reads, writes := d.reads, d.writes
			if _, err := r.SnapshotState(boundary, 1, "test-model"); !errors.Is(err, model.ErrInkling2SnapshotUnavailable) {
				t.Fatalf("packed capture: %v", err)
			}
			if err := r.RestoreState(snap); !errors.Is(err, model.ErrInkling2SnapshotUnavailable) {
				t.Fatalf("packed restore: %v", err)
			}
			if d.reads != reads || d.writes != writes || r.Pos() != boundary.Pos {
				t.Fatalf("packed parking touched device state: reads=%d writes=%d pos=%d", d.reads-reads, d.writes-writes, r.Pos())
			}
		})
	}
}

type packedKVVerifyProbe struct {
	*prefixTestDevice
	compute.Inkling2PrefillDevice
	compute.Inkling2VerifyDevice
}

type packedKVHalfVerifyProbe struct {
	packedKVVerifyProbe
	compute.Inkling2VerifyHalfKVDevice
}

type packedLocalPrefillProbe struct {
	*ink2SmallPrefillDev
	compute.Backend
	compute.Inkling2PrefillHalfKV
	compute.Inkling2FP8KVDevice
	called Inkling2KVDType
	stop   error
}

func (*packedLocalPrefillProbe) Ink2Alloc(n int) (compute.Tensor, error) {
	return compute.Tensor{Shape: []int{n}}, nil
}

func (*packedLocalPrefillProbe) Ink2Write(ink2Ref, []float32) error { return nil }

func (p *packedLocalPrefillProbe) Ink2PQKVPost(ink2Ref, ink2Ref, ink2Ref, ink2Ref, ink2Ref, ink2Ref, ink2Ref, ink2Ref, compute.Ink2AttnParams, int, int, int) error {
	p.called = Inkling2KVF32
	return p.stop
}

func (p *packedLocalPrefillProbe) Ink2PQKVPostHalf(ink2Ref, ink2Ref, ink2Ref, ink2Ref, ink2Ref, ink2Ref, ink2Ref, ink2Ref, compute.Ink2AttnParams, int, int, int) error {
	p.called = Inkling2KVF16
	return p.stop
}

func (p *packedLocalPrefillProbe) Ink2PQKVPostFP8(ink2Ref, ink2Ref, ink2Ref, ink2Ref, ink2Ref, ink2Ref, ink2Ref, ink2Ref, ink2Ref, ink2Ref, ink2Ref, compute.Ink2AttnParams, int, int, int) error {
	p.called = Inkling2KVFP8
	return p.stop
}

func TestHotPathKVPackedLocalPrefillDispatch(t *testing.T) {
	for _, dtype := range []Inkling2KVDType{Inkling2KVF32, Inkling2KVF16, Inkling2KVFP8} {
		t.Run(dtype.String(), func(t *testing.T) {
			defer func() {
				if recovered := recover(); recovered != nil {
					t.Errorf("prefill panicked before completing local %s dispatch: %v", dtype, recovered)
				}
			}()
			p, dev := ink2SmallPrefillFixture(t, true, true)
			probe := &packedLocalPrefillProbe{
				ink2SmallPrefillDev: dev, Backend: compute.Default(),
				stop: errors.New("test finished recording QKV dispatch"),
			}
			s := p.s
			s.be, s.dev, s.fp8Dev = probe, probe, probe
			s.localKVDtype = dtype
			s.layers = s.layers[1:]
			s.hp.Layers, s.hp.LocalLayer = 1, []bool{true}
			if dtype == Inkling2KVFP8 {
				s.ks, s.vs = make([]ink2Ref, 1), make([]ink2Ref, 1)
			}
			s.ctx, s.chunkMax = 16, p.T
			s.w = &model.Inkling2LoopWeights{TokEmbd: fakeVerifyEmbedding{}}
			_, err := s.prefill(context.Background(), []int{0, 1})
			if !errors.Is(err, probe.stop) || probe.called != dtype {
				t.Fatalf("prefill QKV dispatch for local %s with FP32 globals: called=%s err=%v", dtype, probe.called, err)
			}
		})
	}
}

func TestHotPathKVPackedLocalSpecVerifyEligibility(t *testing.T) {
	verify := packedKVVerifyProbe{prefixTestDevice: newPrefixTestDevice(t)}
	verifyHalf := &packedKVHalfVerifyProbe{packedKVVerifyProbe: verify}
	m := &Inkling2LoopModel{SpecDefault: Inkling2SpecDefault{Depth: 2, Draft: inkling2DraftLookup}}
	for _, tc := range []struct {
		name     string
		be       compute.Backend
		local    string
		explicit bool
		active   bool
		refused  bool
	}{
		{name: "default-fp32-eligible", be: &verify, local: "f32", active: true},
		{name: "default-unsupported-half-off", be: &verify, local: "f16"},
		{name: "explicit-unsupported-half-error", be: &verify, local: "f16", explicit: true, refused: true},
		{name: "default-supported-half-eligible", be: verifyHalf, local: "f16", active: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			lookup := func(key string) (string, bool) {
				if tc.explicit && key == "FAK_INKLING2_SPEC" {
					return "2", true
				}
				return prefixEnvLookup("f32", tc.local)(key)
			}
			spec, err := OpenInkling2ServeSpec(m, tc.be, lookup)
			if tc.refused {
				if err == nil || !strings.Contains(err.Error(), "FAK_INKLING2_LOCAL_SWA_KV=f16") {
					t.Fatalf("explicit unsupported verification: %v", err)
				}
				return
			}
			if err != nil || spec.Active() != tc.active {
				t.Fatalf("verify activation: spec=%+v err=%v want active=%v", spec, err, tc.active)
			}
		})
	}
}

type packedPipeProbe struct {
	*fakeInk2Cohort
	ink2Pipeliner
}

func (packedPipeProbe) Ink2CanEmbed(compute.Tensor) bool { return true }

func TestHotPathKVPackedRingUsesOrdinaryDecode(t *testing.T) {
	t.Setenv("FAK_INKLING2_SPEC", "0")
	for _, dtype := range []Inkling2KVDType{Inkling2KVF32, Inkling2KVF16, Inkling2KVFP8} {
		t.Run(dtype.String(), func(t *testing.T) {
			r, d := inkling2RewindFixture(t, false)
			s := r.s
			s.dev = packedPipeProbe{fakeInk2Cohort: d}
			s.localKVDtype = dtype
			s.output.rows = 2
			s.w = &model.Inkling2LoopWeights{TokEmbd: inkling2DeviceEmbedding{
				inkling2QuantEmbedding: inkling2QuantEmbedding{m: &inkling2QuantMatrix{rows: 2, cols: s.hp.Hidden}},
			}}
			s.enablePipe(s.ctx)
			if want := dtype == Inkling2KVF32; s.pipeOn() != want {
				t.Fatalf("pipelining for local %s: got %v want %v", dtype, s.pipeOn(), want)
			}
		})
	}
}

func TestHotPathKVDiskSpillsStayWithTheirStore(t *testing.T) {
	dir := t.TempDir()
	tokens := seqTokens(4, 100)
	competing := seqTokens(4, 200)
	first := richCkpt(4, 8, 4, false, 1.5)
	second := richCkpt(4, 8, 4, false, 2.5)
	lookup := func(key string) (string, bool) {
		switch key {
		case "FAK_INKLING2_BATCH_PREFIX_DISK_DIR":
			return dir, true
		case "FAK_INKLING2_BATCH_PREFIX_CACHE_MIB", "FAK_INKLING2_COHORT_PREFILL":
			return "1", true
		case "FAK_INKLING2_BATCH_KV":
			return "f32", true
		case "FAK_INKLING2_BATCH_PREFIX_MIN":
			return "4", true
		default:
			return "", false
		}
	}
	newCohorts := func() *Inkling2LoopCohorts {
		bt := NewInkling2LoopCohortsWithLookup(nil, newFakeInk2Cohort(), lookup)
		on, err := bt.UsePrefixStore(lookup)
		if !on || err != nil {
			t.Fatalf("enable disk prefix cache: enabled=%v err=%v", on, err)
		}
		bt.store.capBytes = first.Bytes() + 8*int64(len(tokens))
		t.Cleanup(bt.Close)
		return bt
	}
	aCohorts, bCohorts := newCohorts(), newCohorts()
	a, b := aCohorts.store, bCohorts.store
	a.put(tokens, first)
	a.put(competing, second)
	b.put(tokens, second)
	b.put(competing, first)
	prompt := append(tokens, 300)
	for _, tc := range []struct {
		store *inkling2PrefixStore
		want  *ink2RowCkpt
	}{{a, first}, {b, second}} {
		got := tc.store.lookup(prompt)
		if got == nil || tc.store.snapshot().DiskHits != 1 {
			t.Fatalf("lookup lost its own disk spill: result=%v stats=%+v", got, tc.store.snapshot())
		}
		assertCkptEqual(t, got.ck, tc.want)
	}
	aFile, bFile := a.disk.entries[0].file, b.disk.entries[0].file
	aCohorts.Close()
	if _, err := os.Stat(aFile); !errors.Is(err, os.ErrNotExist) || a.disk.heldBytes != 0 {
		t.Fatalf("closed store retained a spill: stat=%v bytes=%d", err, a.disk.heldBytes)
	}
	if _, err := os.Stat(a.disk.dir); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("closed store retained its directory: %v", err)
	}
	if _, err := os.Stat(bFile); err != nil {
		t.Fatalf("closing another store removed a live spill: %v", err)
	}
}
