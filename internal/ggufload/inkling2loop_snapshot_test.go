package ggufload

import (
	"context"
	"errors"
	"math"
	"reflect"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

var (
	_ Inkling2LoopVisitSnapshotter = (*inkling2HostSession)(nil)
	_ Inkling2LoopVisitSnapshotter = (*inkling2ResidentSession)(nil)
)

func TestInkling2HostSessionSnapshotParkRestoreRoundTrip(t *testing.T) {
	m := ink2SessTiny()
	m.Arch = "inkling2_loop"
	// Prompt longer than the tiny model's 3-token sliding window so local ring
	// truncation and global KV retention are both exercised.
	prefix := []int{1, 4, 2, 7, 3, 8, 5}
	suffix := []int{6}
	const gen = 5

	// Unparked reference run on session A.
	sessA, err := NewInkling2LoopSession(m, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer sessA.Close()
	if _, err := sessA.Prefill(context.Background(), prefix); err != nil {
		t.Fatal(err)
	}

	snapA, err := sessA.(Inkling2LoopVisitSnapshotter).CaptureVisitStateSnapshot()
	if err != nil {
		t.Fatalf("CaptureVisitStateSnapshot: %v", err)
	}
	if snapA.Pos != len(prefix) {
		t.Fatalf("snapshot pos = %d, want %d", snapA.Pos, len(prefix))
	}
	wire, err := snapA.MarshalBinary()
	if err != nil {
		t.Fatalf("MarshalBinary: %v", err)
	}

	// Continue unparked session A to get ground-truth next greedy token + decode stream.
	wantNext, err := sessA.Prefill(context.Background(), suffix)
	if err != nil {
		t.Fatal(err)
	}
	wantLogits, err := sessA.(Inkling2LoopLogitSession).LastLogits()
	if err != nil {
		t.Fatal(err)
	}
	wantLogits = append([]float32(nil), wantLogits...)
	wantStream, err := ink2DecodeFrom(sessA, wantNext, gen)
	if err != nil {
		t.Fatal(err)
	}

	// Decode and restore into a brand-new session B (simulating park -> free -> reload).
	decoded, err := model.DecodeInkling2VisitStateSnapshot(wire, m.HP, inkling2ModelID(m))
	if err != nil {
		t.Fatalf("DecodeInkling2VisitStateSnapshot: %v", err)
	}
	sessB, err := NewInkling2LoopSession(m, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer sessB.Close()
	if err := sessB.(Inkling2LoopVisitSnapshotter).RestoreVisitStateSnapshot(decoded); err != nil {
		t.Fatalf("RestoreVisitStateSnapshot: %v", err)
	}
	if pos := sessB.(Inkling2LoopRewinder).Pos(); pos != len(prefix) {
		t.Fatalf("restored pos = %d, want %d", pos, len(prefix))
	}

	gotNext, err := sessB.Prefill(context.Background(), suffix)
	if err != nil {
		t.Fatal(err)
	}
	gotLogits, err := sessB.(Inkling2LoopLogitSession).LastLogits()
	if err != nil {
		t.Fatal(err)
	}
	if gotNext != wantNext {
		t.Fatalf("restored next greedy token = %d, want %d", gotNext, wantNext)
	}
	if !reflect.DeepEqual(gotLogits, wantLogits) {
		t.Fatalf("restored logits differ from unparked run")
	}
	gotStream, err := ink2DecodeFrom(sessB, gotNext, gen)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(gotStream, wantStream) {
		t.Fatalf("restored decode stream = %v, want %v", gotStream, wantStream)
	}

	// Re-snapshot the already-restored session B (whose local slots were pruned
	// to SlidingWindow) and restore into session C to verify multi-hop park/restore.
	snapB, err := sessB.(Inkling2LoopVisitSnapshotter).CaptureVisitStateSnapshot()
	if err != nil {
		t.Fatalf("second CaptureVisitStateSnapshot: %v", err)
	}
	wireB, err := snapB.MarshalBinary()
	if err != nil {
		t.Fatalf("second MarshalBinary: %v", err)
	}
	decodedB, err := model.DecodeInkling2VisitStateSnapshot(wireB, m.HP, inkling2ModelID(m))
	if err != nil {
		t.Fatalf("second DecodeInkling2VisitStateSnapshot: %v", err)
	}
	sessC, err := NewInkling2LoopSession(m, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer sessC.Close()
	if err := sessC.(Inkling2LoopVisitSnapshotter).RestoreVisitStateSnapshot(decodedB); err != nil {
		t.Fatalf("second RestoreVisitStateSnapshot: %v", err)
	}
	stepB, err := sessB.Step(2)
	if err != nil {
		t.Fatal(err)
	}
	stepC, err := sessC.Step(2)
	if err != nil {
		t.Fatal(err)
	}
	if stepC != stepB {
		t.Fatalf("multi-hop restored Step = %d, want %d", stepC, stepB)
	}
}

func TestInkling2HostSessionSnapshotFailsClosed(t *testing.T) {
	m := ink2SessTiny()
	m.Arch = "inkling2_loop"
	s, err := NewInkling2LoopSession(m, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if _, err := s.Prefill(context.Background(), []int{1, 4, 2, 7}); err != nil {
		t.Fatal(err)
	}
	snap, err := s.(Inkling2LoopVisitSnapshotter).CaptureVisitStateSnapshot()
	if err != nil {
		t.Fatal(err)
	}

	// Advance session to pos 5 so we can verify failed restore does not mutate it.
	if _, err := s.Step(3); err != nil {
		t.Fatal(err)
	}
	posBefore := s.(Inkling2LoopRewinder).Pos()

	// Corrupted wire bytes.
	wire, err := snap.MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}
	corrupt := append([]byte(nil), wire...)
	corrupt[len(corrupt)-1] ^= 0x01
	if _, err := model.DecodeInkling2VisitStateSnapshot(corrupt, m.HP, inkling2ModelID(m)); !errors.Is(err, model.ErrInkling2SnapshotIntegrity) {
		t.Fatalf("corrupted wire err=%v, want ErrInkling2SnapshotIntegrity", err)
	}

	// Wrong model ID.
	wrongID := snap.Clone()
	wrongID.ModelID = "other-model"
	if err := s.(Inkling2LoopVisitSnapshotter).RestoreVisitStateSnapshot(wrongID); !errors.Is(err, model.ErrInkling2SnapshotScope) {
		t.Fatalf("wrong modelID err=%v, want ErrInkling2SnapshotScope", err)
	}

	// Wrong backend.
	wrongBE := snap.Clone()
	wrongBE.Backend = "cuda"
	if err := s.(Inkling2LoopVisitSnapshotter).RestoreVisitStateSnapshot(wrongBE); !errors.Is(err, model.ErrInkling2SnapshotScope) {
		t.Fatalf("wrong backend err=%v, want ErrInkling2SnapshotScope", err)
	}

	// Wrong KV dtype.
	wrongDT := snap.Clone()
	wrongDT.KVDType = "f16"
	if err := s.(Inkling2LoopVisitSnapshotter).RestoreVisitStateSnapshot(wrongDT); err == nil {
		t.Fatal("wrong kv dtype accepted")
	}

	// Corrupted slot length.
	badSlot := snap.Clone()
	badSlot.Slots[0].Conv = badSlot.Slots[0].Conv[:1]
	if err := s.(Inkling2LoopVisitSnapshotter).RestoreVisitStateSnapshot(badSlot); !errors.Is(err, model.ErrInkling2SnapshotInvalid) {
		t.Fatalf("corrupt slot err=%v, want ErrInkling2SnapshotInvalid", err)
	}

	// Target session state must remain intact after failed restores.
	if got := s.(Inkling2LoopRewinder).Pos(); got != posBefore {
		t.Fatalf("failed restore mutated session pos from %d to %d", posBefore, got)
	}

	// Metal host sessions are not snapshotters.
	metalSess := &inkling2HostSession{metal: true}
	if _, err := metalSess.CaptureVisitStateSnapshot(); !errors.Is(err, model.ErrInkling2SnapshotUnavailable) {
		t.Fatalf("metal capture err=%v, want ErrInkling2SnapshotUnavailable", err)
	}
	if err := metalSess.RestoreVisitStateSnapshot(snap); !errors.Is(err, model.ErrInkling2SnapshotUnavailable) {
		t.Fatalf("metal restore err=%v, want ErrInkling2SnapshotUnavailable", err)
	}
}

// fakeInk2SnapshotDevice is a minimal in-memory compute.Backend + compute.Inkling2Device
// supporting Ink2Alloc/Ink2Read/Ink2Write/Ink2ReadInts to test resident-session
// full-state snapshot and restore across all KV dtypes and ring capacities.
type fakeInk2SnapshotDevice struct {
	compute.Backend
	compute.Inkling2Device
	name string
	bufs map[compute.Buffer][]float32
}

func newFakeInk2SnapshotDevice(name string) *fakeInk2SnapshotDevice {
	return &fakeInk2SnapshotDevice{name: name, bufs: map[compute.Buffer][]float32{}}
}

func (d *fakeInk2SnapshotDevice) Name() string { return d.name }

func (d *fakeInk2SnapshotDevice) Ink2Alloc(n int) (compute.Tensor, error) {
	buf := make([]float32, n)
	t := compute.NewF32(d, []int{n}, buf)
	d.bufs[t.Buf()] = buf
	return t, nil
}

func (d *fakeInk2SnapshotDevice) Ink2Write(dst compute.Ink2Ref, src []float32) error {
	buf := d.bufs[dst.T.Buf()]
	copy(buf[dst.Off:dst.Off+len(src)], src)
	return nil
}

func (d *fakeInk2SnapshotDevice) Ink2Read(src compute.Ink2Ref, n int) ([]float32, error) {
	buf := d.bufs[src.T.Buf()]
	out := make([]float32, n)
	copy(out, buf[src.Off:src.Off+n])
	return out, nil
}

func (d *fakeInk2SnapshotDevice) Ink2ReadInts(src compute.Ink2Ref, n int) ([]int32, error) {
	buf := d.bufs[src.T.Buf()]
	out := make([]int32, n)
	for i := 0; i < n; i++ {
		out[i] = int32(math.Float32bits(buf[src.Off+i]))
	}
	return out, nil
}

func (d *fakeInk2SnapshotDevice) Free(t compute.Tensor) { delete(d.bufs, t.Buf()) }
func (d *fakeInk2SnapshotDevice) Ink2GraphReset()       {}

func makeFakeResidentSession(t *testing.T, dev *fakeInk2SnapshotDevice, hp model.Inkling2LoopHParams, ctx, localCap int, dt Inkling2KVDType) *inkling2ResidentSession {
	t.Helper()
	slots := hp.Layers + (hp.Passes-1)*(hp.CoreEnd-hp.CoreStart)
	kvDim := hp.KVHeads * hp.HeadDim
	channels := 2*kvDim + 2*hp.Hidden
	s := &inkling2Resident{
		hp:      hp,
		be:      dev,
		dev:     dev,
		ctx:     ctx,
		kvHalf:  dt == Inkling2KVF16,
		kvFP8:   dt == Inkling2KVFP8,
		kvNVFP4: dt == Inkling2KVNVFP4,
		kc:      make([]ink2Ref, slots),
		vc:      make([]ink2Ref, slots),
		ks:      make([]ink2Ref, slots),
		vs:      make([]ink2Ref, slots),
		hist:    make([]ink2Ref, slots),
		caps:    make([]int, slots),
	}
	for slot := 0; slot < slots; slot++ {
		if s.localAt(slot) {
			s.caps[slot] = localCap
			s.kc[slot] = s.alloc(localCap * kvDim)
			s.vc[slot] = s.alloc(localCap * kvDim)
		} else {
			s.caps[slot] = ctx
			switch dt {
			case Inkling2KVNVFP4:
				cf := compute.Ink2NVFP4KVCodeFloats(ctx, hp.KVHeads, hp.HeadDim)
				sf := compute.Ink2NVFP4KVScaleFloats(ctx, hp.KVHeads, hp.HeadDim)
				s.kc[slot], s.vc[slot] = s.alloc(cf), s.alloc(cf)
				s.ks[slot], s.vs[slot] = s.alloc(sf), s.alloc(sf)
			case Inkling2KVFP8:
				cf := compute.Ink2FP8KVCodeFloats(ctx, hp.KVHeads, hp.HeadDim)
				sf := compute.Ink2FP8KVScaleFloats(ctx, hp.KVHeads)
				s.kc[slot], s.vc[slot] = s.alloc(cf), s.alloc(cf)
				s.ks[slot], s.vs[slot] = s.alloc(sf), s.alloc(sf)
			default:
				nf := inkling2BatchKVFloats(ctx*kvDim, dt == Inkling2KVF16)
				s.kc[slot], s.vc[slot] = s.alloc(nf), s.alloc(nf)
			}
		}
		s.hist[slot] = s.alloc(channels * (hp.ConvKernel - 1))
	}
	if s.kvFP8 || s.kvNVFP4 {
		s.kvOverflow = s.alloc(1)
	}
	if s.err != nil {
		t.Fatal(s.err)
	}
	return &inkling2ResidentSession{s: s, modelID: "inkling2_loop:fake", devOwner: NewInkling2Device(dev)}
}

func TestInkling2ResidentSessionSnapshotRestoreAllKVDTypesAndRingWrap(t *testing.T) {
	hp := model.Inkling2LoopHParams{
		Hidden: 8, Layers: 4, Heads: 2, KVHeads: 2, HeadDim: 16, VocabUnpadded: 16,
		SlidingWindow: 3, RelLength: 2, RelExtent: 5, ConvKernel: 4, AttnResBlock: 2,
		Experts: 4, ExpertsUsed: 2, ExpertWidth: 4, CoreStart: 2, CoreEnd: 4, Passes: 2, GateRank: 2,
		LocalLayer: []bool{true, false, true, false},
	}
	const pos = 7 // wraps local rings (window=3, srcCap=4, dstCap=5)
	for _, dt := range []Inkling2KVDType{Inkling2KVF32, Inkling2KVF16, Inkling2KVFP8, Inkling2KVNVFP4} {
		t.Run(dt.String(), func(t *testing.T) {
			dev := newFakeInk2SnapshotDevice("cuda")
			src := makeFakeResidentSession(t, dev, hp, 16, 4, dt)
			src.s.pos = pos
			kvDim := hp.KVHeads * hp.HeadDim

			// Populate distinct patterns in every slot (including wrapped local ring rows).
			for slot := range src.s.hist {
				hData := make([]float32, src.s.histFloats())
				for i := range hData {
					hData[i] = float32(slot*100+i) * 0.1
				}
				_ = dev.Ink2Write(src.s.hist[slot], hData)
				if src.s.localAt(slot) {
					for p := pos - hp.SlidingWindow; p < pos; p++ {
						ring := p % src.s.caps[slot]
						kRow := make([]float32, kvDim)
						vRow := make([]float32, kvDim)
						for i := range kRow {
							kRow[i] = float32(slot*1000 + p*100 + i)
							vRow[i] = -float32(slot*1000 + p*100 + i)
						}
						_ = dev.Ink2Write(at(src.s.kc[slot], ring*kvDim), kRow)
						_ = dev.Ink2Write(at(src.s.vc[slot], ring*kvDim), vRow)
					}
				} else {
					kWords := len(dev.bufs[src.s.kc[slot].T.Buf()])
					kBuf := make([]float32, kWords)
					vBuf := make([]float32, kWords)
					for i := range kBuf {
						kBuf[i] = float32(slot*1000+i) * 0.25
						vBuf[i] = -float32(slot*1000+i) * 0.25
					}
					_ = dev.Ink2Write(src.s.kc[slot], kBuf)
					_ = dev.Ink2Write(src.s.vc[slot], vBuf)
					if src.s.ks[slot].T.Buf() != nil {
						sWords := len(dev.bufs[src.s.ks[slot].T.Buf()])
						ksBuf := make([]float32, sWords)
						vsBuf := make([]float32, sWords)
						for i := range ksBuf {
							ksBuf[i] = 0.5 + float32(slot+i)*0.01
							vsBuf[i] = 0.75 + float32(slot+i)*0.01
						}
						_ = dev.Ink2Write(src.s.ks[slot], ksBuf)
						_ = dev.Ink2Write(src.s.vs[slot], vsBuf)
					}
				}
			}

			snap, err := src.CaptureVisitStateSnapshot()
			if err != nil {
				t.Fatalf("CaptureVisitStateSnapshot: %v", err)
			}
			wire, err := snap.MarshalBinary()
			if err != nil {
				t.Fatalf("MarshalBinary: %v", err)
			}
			decoded, err := model.DecodeInkling2VisitStateSnapshot(wire, hp, "inkling2_loop:fake")
			if err != nil {
				t.Fatalf("DecodeInkling2VisitStateSnapshot: %v", err)
			}

			// Restore into a destination session with a DIFFERENT local ring capacity (5 vs 4).
			dst := makeFakeResidentSession(t, dev, hp, 16, 5, dt)
			if err := dst.RestoreVisitStateSnapshot(decoded); err != nil {
				t.Fatalf("RestoreVisitStateSnapshot: %v", err)
			}
			if dst.Pos() != pos {
				t.Fatalf("dst.Pos() = %d, want %d", dst.Pos(), pos)
			}

			// Re-capture from dst and verify identical wire image (modulo SlotCaps).
			snap2, err := dst.CaptureVisitStateSnapshot()
			if err != nil {
				t.Fatalf("dst CaptureVisitStateSnapshot: %v", err)
			}
			if !reflect.DeepEqual(snap2.Slots, snap.Slots) {
				t.Fatalf("restored resident slots differ from source snapshot for %s", dt)
			}
		})
	}

	// Verify Metal resident session fails closed.
	metalDev := newFakeInk2SnapshotDevice("metal")
	metalSess := makeFakeResidentSession(t, metalDev, hp, 16, 4, Inkling2KVF32)
	if _, err := metalSess.CaptureVisitStateSnapshot(); !errors.Is(err, model.ErrInkling2SnapshotUnavailable) {
		t.Fatalf("metal resident capture err=%v, want ErrInkling2SnapshotUnavailable", err)
	}
}
