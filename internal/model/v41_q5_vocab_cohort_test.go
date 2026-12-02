package model

import (
	"context"
	"encoding/binary"
	"math"
	"reflect"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

const (
	v41Q5Vocab = 129280
	v41Q5Width = 5120
)

func q5kTestTensor(out, in int, seed uint64) *kQuantTensor {
	nblk := in / qkK
	bb := kindQ5K.blockBytes()
	raw := make([]byte, out*nblk*bb)
	lcgBytes(raw, seed)
	for outRow := 0; outRow < out; outRow++ {
		for block := 0; block < nblk; block++ {
			payload := raw[(outRow*nblk+block)*bb:]
			binary.LittleEndian.PutUint16(payload, f16One)
			binary.LittleEndian.PutUint16(payload[2:], 0)
		}
	}
	return quantizeKQuantFromRaw(raw, out, in, kindQ5K)
}

func v41Q5FloatBitsEqual(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return false
		}
	}
	return true
}

type v41Q5EligibilityBackend struct {
	*executionOwnerTestBackend
	model            *Model
	available        bool
	probes           int
	dtype            compute.Dtype
	out, in, maxRows int
}

func (b *v41Q5EligibilityBackend) V41SharedHeadAvailable(dtype compute.Dtype, out, in, maxRows int) bool {
	if b.owner.TryLock() {
		b.owner.Unlock()
		panic("unowned Q5 eligibility probe")
	}
	if !q8Mu.TryLock() {
		panic("metadata lock held during Q5 eligibility probe")
	}
	q8Mu.Unlock()
	state := b.model.ensureWeightCloser()
	if !state.mu.TryLock() {
		panic("lifetime lock held during Q5 eligibility probe")
	}
	pinned := state.sessions > 0
	state.mu.Unlock()
	if !pinned {
		panic("Q5 eligibility probe without model lifetime pin")
	}
	b.probes++
	b.dtype, b.out, b.in, b.maxRows = dtype, out, in, maxRows
	return b.available && dtype == compute.Q5_K && out == v41Q5Vocab && in == v41Q5Width && maxRows >= 1 && maxRows <= v41SharedHeadMaxLanes
}

func v41Q5EligibilityFixture(t *testing.T) (*Model, *v41Q5EligibilityBackend) {
	t.Helper()
	m := v41ReducedModel(t)
	name := m.headName()
	delete(m.manifest, name)
	m.Cfg.VocabSize, m.Cfg.HiddenSize = v41Q5Vocab, v41Q5Width
	if m.kqw == nil {
		m.kqw = make(map[string]*kQuantTensor)
	}
	m.kqw[name] = &kQuantTensor{out: v41Q5Vocab, in: v41Q5Width, nblk: v41Q5Width / qkK, kind: kindQ5K}
	be := &v41Q5EligibilityBackend{
		executionOwnerTestBackend: newExecutionOwnerTestBackend(&sync.Mutex{}),
		model:                     m,
		available:                 true,
	}
	return m, be
}

// This is metadata-only: it proves the actual 1017 Q5_K head shape reaches the
// capability probe without allocating or materializing its 455,065,600 bytes.
// The provider owns physical allocation and arithmetic qualification.
// fak-test:runtime fast est=100ms lane=default
func TestV41Q5HeadBatchEligibility(t *testing.T) {
	t.Run("actual checkpoint geometry", func(t *testing.T) {
		m, be := v41Q5EligibilityFixture(t)
		if bytes := v41Q5Vocab * (v41Q5Width / qkK) * kindQ5K.blockBytes(); bytes != 455065600 {
			t.Fatalf("packed Q5 head bytes=%d, want 455065600", bytes)
		}
		var err error
		e, err := m.AcquireV41BatchEligibility(context.Background(), be, 4)
		if err != nil || e == nil || !e.Eligible() || be.probes != 1 || be.dtype != compute.Q5_K || be.out != v41Q5Vocab || be.in != v41Q5Width || be.maxRows != 4 {
			t.Fatalf("eligibility=%v err=%v probe=(%d %v %dx%d rows=%d)", e != nil && e.Eligible(), err, be.probes, be.dtype, be.out, be.in, be.maxRows)
		}
		e.Finish(&err)
		if m.weightCloser.sessions != 0 {
			t.Fatal("Q5 eligibility leaked its model lifetime pin")
		}
	})

	for _, tc := range []struct {
		name   string
		mutate func(*Model, *v41Q5EligibilityBackend)
		rows   int
		probe  int
	}{
		{name: "provider decline", mutate: func(_ *Model, be *v41Q5EligibilityBackend) { be.available = false }, rows: 4, probe: 1},
		{name: "bad packed layout", mutate: func(m *Model, _ *v41Q5EligibilityBackend) { m.kqw[m.headName()].nblk-- }, rows: 4},
		{name: "single-row serving admission", mutate: func(*Model, *v41Q5EligibilityBackend) {}, rows: 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m, be := v41Q5EligibilityFixture(t)
			tc.mutate(m, be)
			var err error
			e, err := m.AcquireV41BatchEligibility(context.Background(), be, tc.rows)
			if err != nil || e == nil || e.Eligible() || be.probes != tc.probe {
				t.Fatalf("eligible=%v err=%v probes=%d", e != nil && e.Eligible(), err, be.probes)
			}
			e.Finish(&err)
		})
	}
}

// The public batch entrypoint must use one cached packed Q5_K weight, while its
// independent ordinary Step oracles retain scalar rows=1 arithmetic and state.
// fak-test:runtime medium est=5s lane=default
func TestV41Q5HeadBatchStep(t *testing.T) {
	t.Setenv(v41StepBatchEnv, "1")
	f := newV41BatchFixtureModel(t, v41HeadProjFixture(t))
	name := f.m.headName()
	delete(f.m.manifest, name)
	f.m.kqw[name] = q5kTestTensor(f.m.Cfg.VocabSize, f.m.Cfg.HiddenSize, 0x51355)

	scope := f.lanes[0].Session.beginBackendExecution()
	func() {
		defer scope.finish()
		dtype, ok := f.lanes[0].Session.v41HeadProjectionDtype(name, f.m.Cfg.VocabSize, f.m.Cfg.HiddenSize)
		if !ok || dtype != compute.Q5_K {
			t.Fatalf("Q5 head dtype=%v supported=%t", dtype, ok)
		}
		f.b.headWeight = f.lanes[0].Session.v41HeadWeightHAL(name, dtype, f.m.Cfg.VocabSize, f.m.Cfg.HiddenSize).Buf()
		for lane := range f.lanes {
			if got := f.lanes[lane].Session.v41HeadWeightHAL(name, dtype, f.m.Cfg.VocabSize, f.m.Cfg.HiddenSize).Buf(); got != f.b.headWeight {
				t.Fatalf("lane %d did not reuse the immutable Q5 head handle", lane)
			}
		}
	}()
	f.reset()
	want := make([][]float32, len(f.refs))
	for lane, s := range f.refs {
		want[lane] = s.Step(f.lanes[lane].Token)
	}
	if !reflect.DeepEqual(f.b.headRows, []int{1, 1}) {
		t.Fatalf("ordinary Q5 heads used rows=%v, want scalar rows", f.b.headRows)
	}
	f.reset()
	got, err := f.m.StepV41Batch(f.lanes)
	if err != nil || !got.Selected {
		t.Fatalf("selected=%t err=%v", got.Selected, err)
	}
	f.receipt(t, got, len(f.lanes))
	for lane, row := range got.Lanes {
		if row.Err != nil || !row.Committed || !v41Q5FloatBitsEqual(row.Logits, want[lane]) || !reflect.DeepEqual(captureV41ForwardSnapshot(f.lanes[lane].Session.v41Forward), captureV41ForwardSnapshot(f.refs[lane].v41Forward)) {
			t.Fatalf("lane %d differs from ordinary Q5 Step: %+v", lane, row)
		}
	}
	f.available(t)
}
