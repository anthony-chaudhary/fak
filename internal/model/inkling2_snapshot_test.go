package model

import (
	"bytes"
	"errors"
	"math"
	"reflect"
	"testing"
)

func testInkling2SnapshotHP() Inkling2LoopHParams {
	return Inkling2LoopHParams{
		Hidden: 8, Layers: 4, Heads: 2, KVHeads: 2, HeadDim: 16, VocabUnpadded: 16,
		SlidingWindow: 3, RelLength: 2, RelExtent: 5, ConvKernel: 4, AttnResBlock: 2,
		Experts: 4, ExpertsUsed: 2, ExpertWidth: 4, CoreStart: 2, CoreEnd: 4, Passes: 2, GateRank: 2,
		LocalLayer: []bool{true, false, true, false},
		NormEps:    1e-6, QKClip: 2, RelClip: 1, LogScaleFloor: 2, LogScaleAlpha: 0.1,
		SituBeta: 4, SituLinearBeta: 25, ExpertWeightsScale: 8, FinalLogitSoftcap: 30,
	}
}

func makeTestInkling2Snapshot(t *testing.T, hp Inkling2LoopHParams, modelID, backend, kvDType string, pos int) *Inkling2VisitStateSnapshot {
	t.Helper()
	slots := inkling2SnapshotVisitCount(hp)
	kvDim := hp.KVHeads * hp.HeadDim
	convLen := inkling2SnapshotConvFloats(hp)
	slotSnaps := make([]Inkling2VisitSnapshot, slots)
	caps := make([]int, slots)
	for i := 0; i < slots; i++ {
		local := hp.LocalLayer[inkling2SnapshotVisitLayer(hp, i)]
		conv := make([]float32, convLen)
		for j := range conv {
			conv[j] = float32(i*100+j) * 0.01
		}
		if local {
			lo := max(0, pos-hp.SlidingWindow)
			rows := pos - lo
			caps[i] = hp.SlidingWindow
			k := make([]float32, rows*kvDim)
			v := make([]float32, rows*kvDim)
			for j := range k {
				k[j] = float32(i+1) + float32(j)*0.001
				v[j] = -float32(i+1) - float32(j)*0.001
			}
			slotSnaps[i] = Inkling2VisitSnapshot{Local: true, Lo: lo, Rows: rows, K: k, V: v, Conv: conv}
			continue
		}
		caps[i] = max(pos+4, 16)
		kvWords, scaleWords, err := inkling2SnapshotGlobalWords(hp, pos, kvDType)
		if err != nil {
			t.Fatal(err)
		}
		k := make([]float32, kvWords)
		v := make([]float32, kvWords)
		for j := range k {
			// Exercise bit-exact encoding including packed bit patterns and -0.0.
			if j == 0 {
				k[j] = float32(math.Copysign(0, -1))
			} else {
				k[j] = math.Float32frombits(uint32(0x3f800000 + i*1000 + j))
			}
			v[j] = math.Float32frombits(uint32(0xbf800000 + i*1000 + j))
		}
		var ks, vs []float32
		if scaleWords > 0 {
			ks = make([]float32, scaleWords)
			vs = make([]float32, scaleWords)
			for j := range ks {
				ks[j] = 0.25 + float32(j)*0.01
				vs[j] = 0.50 + float32(j)*0.01
			}
		}
		slotSnaps[i] = Inkling2VisitSnapshot{
			Local:  false,
			Lo:     0,
			Rows:   pos,
			K:      k,
			V:      v,
			KScale: ks,
			VScale: vs,
			Conv:   conv,
		}
	}
	return &Inkling2VisitStateSnapshot{
		HP:                hp,
		ModelID:           modelID,
		Backend:           backend,
		KVDType:           kvDType,
		Pos:               pos,
		Horizon:           64,
		BoundaryAlignment: Inkling2DefaultSnapshotBoundary,
		VisitCaps:         caps,
		Slots:             slotSnaps,
	}
}

func TestInkling2VisitStateSnapshotCodecRoundTripAllKVDTypes(t *testing.T) {
	hp := testInkling2SnapshotHP()
	for _, dt := range []string{"f32", "f16", "fp8", "nvfp4"} {
		t.Run(dt, func(t *testing.T) {
			snap := makeTestInkling2Snapshot(t, hp, "inkling2_loop:test-model", "cuda", dt, 7)
			if err := snap.Validate(); err != nil {
				t.Fatalf("Validate: %v", err)
			}
			if snap.ResidentBytes() <= 0 {
				t.Fatalf("ResidentBytes = %d, want > 0", snap.ResidentBytes())
			}
			wireA, err := snap.MarshalBinary()
			if err != nil {
				t.Fatalf("MarshalBinary A: %v", err)
			}
			wireB, err := snap.MarshalBinary()
			if err != nil {
				t.Fatalf("MarshalBinary B: %v", err)
			}
			if !bytes.Equal(wireA, wireB) {
				t.Fatal("MarshalBinary is not deterministic")
			}

			decoded, err := DecodeInkling2VisitStateSnapshot(wireA, hp, "inkling2_loop:test-model")
			if err != nil {
				t.Fatalf("DecodeInkling2VisitStateSnapshot: %v", err)
			}
			reWire, err := decoded.MarshalBinary()
			if err != nil {
				t.Fatalf("re-MarshalBinary: %v", err)
			}
			if !bytes.Equal(wireA, reWire) {
				t.Fatal("decoded snapshot did not reproduce identical wire bytes")
			}
			if !reflect.DeepEqual(decoded.VisitCaps, snap.VisitCaps) || decoded.Pos != snap.Pos || decoded.Horizon != snap.Horizon || decoded.KVDType != dt {
				t.Fatalf("metadata drift after round trip: got %+v", decoded)
			}
		})
	}
}

func TestInkling2VisitStateSnapshotCodecFailsClosed(t *testing.T) {
	hp := testInkling2SnapshotHP()
	snap := makeTestInkling2Snapshot(t, hp, "inkling2_loop:model-a", "host", "f32", 5)
	wire, err := snap.MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}

	// Truncated header.
	if _, err := DecodeInkling2VisitStateSnapshot(wire[:inkling2SnapshotHeader-1], hp, "inkling2_loop:model-a"); !errors.Is(err, ErrInkling2SnapshotIntegrity) {
		t.Fatalf("truncated header err=%v, want ErrInkling2SnapshotIntegrity", err)
	}

	// Bad magic.
	badMagic := append([]byte(nil), wire...)
	badMagic[0] ^= 0xff
	if _, err := DecodeInkling2VisitStateSnapshot(badMagic, hp, "inkling2_loop:model-a"); !errors.Is(err, ErrInkling2SnapshotIntegrity) {
		t.Fatalf("bad magic err=%v, want ErrInkling2SnapshotIntegrity", err)
	}

	// Unsupported version.
	badVersion := append([]byte(nil), wire...)
	badVersion[len(inkling2SnapshotMagic)+1]++
	if _, err := DecodeInkling2VisitStateSnapshot(badVersion, hp, "inkling2_loop:model-a"); !errors.Is(err, ErrInkling2SnapshotVersion) {
		t.Fatalf("bad version err=%v, want ErrInkling2SnapshotVersion", err)
	}

	// Corrupted payload byte (SHA-256 mismatch).
	corrupt := append([]byte(nil), wire...)
	corrupt[len(corrupt)-1] ^= 0x80
	if _, err := DecodeInkling2VisitStateSnapshot(corrupt, hp, "inkling2_loop:model-a"); !errors.Is(err, ErrInkling2SnapshotIntegrity) {
		t.Fatalf("corrupted body err=%v, want ErrInkling2SnapshotIntegrity", err)
	}

	// Model hyperparameter mismatch.
	wrongHP := hp
	wrongHP.Hidden += 8
	if _, err := DecodeInkling2VisitStateSnapshot(wire, wrongHP, "inkling2_loop:model-a"); !errors.Is(err, ErrInkling2SnapshotScope) {
		t.Fatalf("wrong HP err=%v, want ErrInkling2SnapshotScope", err)
	}

	// Model identity mismatch.
	if _, err := DecodeInkling2VisitStateSnapshot(wire, hp, "inkling2_loop:model-b"); !errors.Is(err, ErrInkling2SnapshotScope) {
		t.Fatalf("wrong model ID err=%v, want ErrInkling2SnapshotScope", err)
	}
}

func TestInkling2VisitStateSnapshotValidateRejectsCorruptStructure(t *testing.T) {
	hp := testInkling2SnapshotHP()
	base := makeTestInkling2Snapshot(t, hp, "id", "host", "f32", 6)

	// Wrong local Lo.
	badLo := base.Clone()
	badLo.Slots[0].Lo = 0
	if err := badLo.Validate(); !errors.Is(err, ErrInkling2SnapshotInvalid) {
		t.Fatalf("bad local Lo err=%v, want ErrInkling2SnapshotInvalid", err)
	}

	// Truncated conv history.
	badConv := base.Clone()
	badConv.Slots[0].Conv = badConv.Slots[0].Conv[:1]
	if err := badConv.Validate(); !errors.Is(err, ErrInkling2SnapshotInvalid) {
		t.Fatalf("bad conv err=%v, want ErrInkling2SnapshotInvalid", err)
	}

	// Missing slot.
	badSlots := base.Clone()
	badSlots.Slots = badSlots.Slots[:len(badSlots.Slots)-1]
	if err := badSlots.Validate(); !errors.Is(err, ErrInkling2SnapshotInvalid) {
		t.Fatalf("bad slot count err=%v, want ErrInkling2SnapshotInvalid", err)
	}

	// Backend/KVDType scope mismatch.
	if err := base.VerifyScope(hp, "id", "cuda", "f32"); !errors.Is(err, ErrInkling2SnapshotScope) {
		t.Fatalf("backend mismatch err=%v, want ErrInkling2SnapshotScope", err)
	}
	if err := base.VerifyScope(hp, "id", "host", "f16"); !errors.Is(err, ErrInkling2SnapshotScope) {
		t.Fatalf("kv dtype mismatch err=%v, want ErrInkling2SnapshotScope", err)
	}
}

func TestInkling2VisitStateSnapshotAtBoundary(t *testing.T) {
	s := &Inkling2VisitStateSnapshot{Pos: 512, BoundaryAlignment: Inkling2DefaultSnapshotBoundary}
	if !s.AtBoundary() {
		t.Fatal("pos=512 should be at 512-token boundary")
	}
	s.Pos = 513
	if s.AtBoundary() {
		t.Fatal("pos=513 should not be at 512-token boundary")
	}
}
