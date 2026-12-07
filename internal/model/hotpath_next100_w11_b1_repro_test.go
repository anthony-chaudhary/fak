package model

import (
	"errors"
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type bug108TrackBackend struct {
	compute.CollectiveBackend
	live         map[compute.Buffer]int
	freed        map[compute.Buffer]bool
	allocs       int
	frees        int
	doubleFree   int
	useAfterFree int
	inPlacePG    bool
	pgFail       bool
	collFail     bool
	failUploadAt int
	uploads      int
}

func newBug108TrackBackend(inPlacePG bool) *bug108TrackBackend {
	return &bug108TrackBackend{
		CollectiveBackend: compute.Default().(compute.CollectiveBackend),
		live:              make(map[compute.Buffer]int),
		freed:             make(map[compute.Buffer]bool),
		inPlacePG:         inPlacePG,
	}
}

func (b *bug108TrackBackend) track(t compute.Tensor) compute.Tensor {
	buf := t.Buf()
	if buf != nil {
		b.live[buf]++
		delete(b.freed, buf)
		b.allocs++
	}
	return t
}

func (b *bug108TrackBackend) reown(t compute.Tensor, as compute.Dtype) compute.Tensor {
	host := compute.NewF32(b.CollectiveBackend, t.Shape, b.CollectiveBackend.Read(t))
	return b.track(b.CollectiveBackend.Upload(host, as))
}

func (b *bug108TrackBackend) Upload(t compute.Tensor, as compute.Dtype) compute.Tensor {
	b.uploads++
	return b.reown(t, as)
}

func (b *bug108TrackBackend) Read(t compute.Tensor) []float32 {
	if buf := t.Buf(); buf != nil && b.freed[buf] {
		b.useAfterFree++
	}
	return b.CollectiveBackend.Read(t)
}

func (b *bug108TrackBackend) Free(t compute.Tensor) {
	buf := t.Buf()
	if buf == nil {
		return
	}
	if b.live[buf] > 0 {
		b.frees++
		b.live[buf]--
		if b.live[buf] == 0 {
			delete(b.live, buf)
		}
		b.freed[buf] = true
	} else {
		b.doubleFree++
	}
	b.CollectiveBackend.Free(t)
}

func (b *bug108TrackBackend) AllReduceSum(parts []compute.Tensor) (compute.Tensor, error) {
	if b.collFail {
		return compute.Tensor{}, errors.New("injected AllReduceSum failure")
	}
	if len(parts) == 1 {
		return parts[0], nil
	}
	out, err := b.CollectiveBackend.AllReduceSum(parts)
	if err != nil {
		return compute.Tensor{}, err
	}
	return b.track(out), nil
}

func (b *bug108TrackBackend) AllGather(parts []compute.Tensor) (compute.Tensor, error) {
	if b.collFail {
		return compute.Tensor{}, errors.New("injected AllGather failure")
	}
	if len(parts) == 1 {
		return parts[0], nil
	}
	out, err := b.CollectiveBackend.AllGather(parts)
	if err != nil {
		return compute.Tensor{}, err
	}
	return b.track(out), nil
}

func (b *bug108TrackBackend) ProcessGroupUniqueID() ([]byte, error) {
	return []byte("pg-test-id"), nil
}

func (b *bug108TrackBackend) InitProcessGroup(id []byte, world, rank, device int) error {
	return nil
}

func (b *bug108TrackBackend) AllReduceSumPG(t compute.Tensor) (compute.Tensor, error) {
	if b.pgFail {
		return compute.Tensor{}, errors.New("injected pg failure")
	}
	vals := append([]float32(nil), b.CollectiveBackend.Read(t)...)
	for i := range vals {
		vals[i] *= 2
	}
	if b.inPlacePG {
		copy(b.CollectiveBackend.Read(t), vals)
		return t, nil
	}
	host := compute.NewF32(b.CollectiveBackend, t.Shape, vals)
	return b.track(b.CollectiveBackend.Upload(host, compute.F32)), nil
}

func (b *bug108TrackBackend) DestroyProcessGroup() {}

type bug108RankTrackBackend struct {
	*bug108TrackBackend
}

func (b *bug108RankTrackBackend) UploadRank(t compute.Tensor, as compute.Dtype, rank int) (compute.Tensor, error) {
	b.uploads++
	if b.failUploadAt > 0 && b.uploads == b.failUploadAt {
		return compute.Tensor{}, errors.New("injected upload rank failure")
	}
	return b.reown(t, as), nil
}

func assertBug108Clean(t *testing.T, label string, be *bug108TrackBackend) {
	t.Helper()
	if len(be.live) != 0 {
		t.Fatalf("%s leaked %d device tensors (allocs=%d frees=%d)", label, len(be.live), be.allocs, be.frees)
	}
	if be.doubleFree != 0 {
		t.Fatalf("%s had %d double-frees", label, be.doubleFree)
	}
	if be.useAfterFree != 0 {
		t.Fatalf("%s had %d use-after-frees", label, be.useAfterFree)
	}
	if be.allocs == 0 {
		t.Fatalf("%s recorded 0 allocations", label)
	}
}

func TestHotPathNext100Bug108_CollectiveFreesDeviceTensors(t *testing.T) {
	for _, inPlace := range []bool{false, true} {
		be := newBug108TrackBackend(inPlace)
		pgColl, err := NewDevicePGCollective(be)
		if err != nil {
			t.Fatalf("NewDevicePGCollective(inPlace=%v): %v", inPlace, err)
		}
		got, err := pgColl.AllReduceSum([][]float32{{1, 2, 3}})
		if err != nil {
			t.Fatalf("devicePGCollective.AllReduceSum(inPlace=%v): %v", inPlace, err)
		}
		if len(got) != 3 || got[0] != 2 || got[1] != 4 || got[2] != 6 {
			t.Fatalf("devicePGCollective.AllReduceSum(inPlace=%v) = %v, want [2 4 6]", inPlace, got)
		}
		assertBug108Clean(t, "devicePGCollective.AllReduceSum", be)

		be.pgFail = true
		if _, err := pgColl.AllReduceSum([][]float32{{1, 2, 3}}); err == nil {
			t.Fatal("expected error when AllReduceSumPG fails")
		}
		assertBug108Clean(t, "devicePGCollective.AllReduceSum error", be)
	}

	be := newBug108TrackBackend(false)
	bc, err := NewBackendCollective(be)
	if err != nil {
		t.Fatalf("NewBackendCollective: %v", err)
	}
	sum, err := bc.AllReduceSum([][]float32{{1, 2}, {3, 4}})
	if err != nil {
		t.Fatalf("BackendCollective.AllReduceSum: %v", err)
	}
	if len(sum) != 2 || sum[0] != 4 || sum[1] != 6 {
		t.Fatalf("BackendCollective.AllReduceSum = %v, want [4 6]", sum)
	}
	assertBug108Clean(t, "BackendCollective.AllReduceSum", be)

	sum1, err := bc.AllReduceSum([][]float32{{5, 6}})
	if err != nil || len(sum1) != 2 || sum1[0] != 5 || sum1[1] != 6 {
		t.Fatalf("BackendCollective.AllReduceSum(1 rank) = (%v, %v)", sum1, err)
	}
	assertBug108Clean(t, "BackendCollective.AllReduceSum(1 rank)", be)

	plan, err := NewTPPlan(4, 2)
	if err != nil {
		t.Fatalf("NewTPPlan: %v", err)
	}
	gathered, err := bc.AllGather([][]float32{{1, 2}, {3, 4}}, plan)
	if err != nil {
		t.Fatalf("BackendCollective.AllGather: %v", err)
	}
	if len(gathered) != 4 || gathered[0] != 1 || gathered[3] != 4 {
		t.Fatalf("BackendCollective.AllGather = %v, want [1 2 3 4]", gathered)
	}
	assertBug108Clean(t, "BackendCollective.AllGather", be)

	if _, err := bc.AllGather([][]float32{{1, 2}, {3}}, plan); err == nil {
		t.Fatal("expected error for mismatched AllGather shard width")
	}
	assertBug108Clean(t, "BackendCollective.AllGather width mismatch", be)

	be.collFail = true
	if _, err := bc.AllReduceSum([][]float32{{1, 2}, {3, 4}}); err == nil {
		t.Fatal("expected error when coll.AllReduceSum fails")
	}
	assertBug108Clean(t, "BackendCollective.AllReduceSum error", be)
	if _, err := bc.AllGather([][]float32{{1, 2}, {3, 4}}, plan); err == nil {
		t.Fatal("expected error when coll.AllGather fails")
	}
	assertBug108Clean(t, "BackendCollective.AllGather error", be)

	beRank := newBug108TrackBackend(false)
	bcRank, err := NewBackendCollective(&bug108RankTrackBackend{beRank})
	if err != nil {
		t.Fatalf("NewBackendCollective(RankUploader): %v", err)
	}
	beRank.failUploadAt = 2
	if _, err := bcRank.AllReduceSum([][]float32{{1, 2}, {3, 4}}); err == nil {
		t.Fatal("expected error when UploadRank fails on rank 1")
	}
	assertBug108Clean(t, "BackendCollective.AllReduceSum upload failure", beRank)

	bePlain := newBug108TrackBackend(false)
	bcPlain, err := NewBackendCollective(bePlain)
	if err != nil {
		t.Fatalf("NewBackendCollective(plain): %v", err)
	}
	plan1, err := NewTPPlan(4, 1)
	if err != nil {
		t.Fatalf("NewTPPlan(4, 1): %v", err)
	}
	if _, err := bcPlain.AllGather([][]float32{{1, 2, 3, 4}}, plan1); err != nil {
		t.Fatalf("BackendCollective.AllGather(1 rank): %v", err)
	}
	assertBug108Clean(t, "BackendCollective.AllGather(1 rank)", bePlain)
}

func TestHotPathNext100Bug109_GLM5NextKDAConvWidthOneStep(t *testing.T) {
	f := NewGLM5NextKDAConvFilter(4, 1)
	f.Weight = []float32{0.5, -1.0, 2.0, 0.0}
	x := []float32{2.0, 1.0, -0.5, 3.0}
	got := f.Step(x, nil)
	if len(got) != 4 {
		t.Fatalf("Step len = %d, want 4", len(got))
	}
	for d := range x {
		want := silu(f.Weight[d] * x[d])
		if math.Abs(float64(got[d]-want)) > 1e-6 {
			t.Fatalf("Step[%d] = %g, want %g", d, got[d], want)
		}
	}

	seq := []float32{
		2.0, 1.0, -0.5, 3.0,
		-1.0, 0.5, 1.5, -2.0,
	}
	prefill := f.Prefill(seq, 2, nil)
	if len(prefill) != len(seq) {
		t.Fatalf("Prefill len = %d, want 8", len(prefill))
	}
	for tIdx := 0; tIdx < 2; tIdx++ {
		for d := 0; d < 4; d++ {
			want := silu(f.Weight[d] * seq[tIdx*4+d])
			if math.Abs(float64(prefill[tIdx*4+d]-want)) > 1e-6 {
				t.Fatalf("Prefill[%d,%d] = %g, want %g", tIdx, d, prefill[tIdx*4+d], want)
			}
		}
	}
}
