package model

import (
	"errors"
	"runtime"
	"strings"
	"testing"
)

func TestV41ProjMatRowsBoundsF32Expansion(t *testing.T) {
	m := v41ReducedModel(t)

	const out, in = 1024, 2048
	name := layerName(0, "attn.wq_a.weight")
	delete(m.manifest, name)
	if m.kqw == nil {
		m.kqw = map[string]*kQuantTensor{}
	}
	m.kqw[name] = quantizeKQuantFromRaw(v41ResidentQ2KRaw(out, in), out, in, kindQ2K)
	x := make([]float32, in)
	for i := range x {
		x[i] = 1
	}

	measure := func(fn func()) uint64 {
		var before, after runtime.MemStats
		runtime.GC()
		runtime.ReadMemStats(&before)
		fn()
		runtime.ReadMemStats(&after)
		return after.TotalAlloc - before.TotalAlloc
	}

	if _, ok := m.residentF32Mat(name); !ok {
		t.Fatalf("residentF32Mat(%s) not resident; fixture is wrong", name)
	}
	m.residentMatRows(name, x, out, in)

	f32Bytes := measure(func() { _, _ = m.residentF32Mat(name) })
	rowsBytes := measure(func() {
		if _, err := m.v41ProjMatRows(0, "attn.wq_a.weight", x, out, in); err != nil {
			t.Fatalf("v41ProjMatRows error = %v, want nil", err)
		}
	})

	expand := uint64(out) * uint64(in) * 4
	if f32Bytes < expand {
		t.Fatalf("residentF32Mat allocated %d bytes, want >= the %d-byte whole-tensor f32 expansion; the fixture does not exercise the expansion", f32Bytes, expand)
	}
	if rowsBytes >= expand {
		t.Fatalf("v41ProjMatRows allocated %d bytes, want < the %d-byte whole-tensor f32 expansion; the streaming read is materializing the weight", rowsBytes, expand)
	}
	t.Logf("alloc f32=%d bytes rows=%d bytes expansion=%d bytes", f32Bytes, rowsBytes, expand)
}

func TestV41ProjMatRowsF32ManifestByteIdentical(t *testing.T) {
	m := v41ReducedModel(t)

	name := layerName(0, "attn.wq_a.weight")
	if !m.has(name) {
		t.Fatalf("reduced fixture is missing the f32 manifest entry %s", name)
	}
	shape := v41ProjectionShape(t, m, "attn.wq_a.weight")
	out, in := shape[0], shape[1]
	x := make([]float32, in)
	for i := range x {
		x[i] = float32((i%13)-6) * 0.25
	}

	want := matRows(m.tensor(name), x, out, in)
	got, err := m.v41ProjMatRows(0, "attn.wq_a.weight", x, out, in)
	if err != nil {
		t.Fatalf("v41ProjMatRows error = %v, want nil", err)
	}
	if len(got) != len(want) {
		t.Fatalf("v41ProjMatRows len = %d, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("v41ProjMatRows[%d] = %v, want byte-identical %v", i, got[i], want[i])
		}
	}
}

func TestV41ProjMatRowsFailsClosedWhenAbsent(t *testing.T) {
	m := v41ReducedModel(t)
	name := layerName(0, "attn.wq_a.weight")
	delete(m.manifest, name)
	if m.kqw != nil {
		delete(m.kqw, name)
	}

	x := make([]float32, m.Cfg.HiddenSize)
	_, err := m.v41ProjMatRows(0, "attn.wq_a.weight", x, m.Cfg.QLoraRank, m.Cfg.HiddenSize)
	if err == nil {
		t.Fatalf("v41ProjMatRows on an absent tensor returned nil error, want a typed refusal")
	}
	if !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("v41ProjMatRows error = %v, want errors.Is(err, ErrV41ForwardStage)", err)
	}
	if !strings.Contains(err.Error(), name) {
		t.Fatalf("v41ProjMatRows error %q does not name the tensor %s", err.Error(), name)
	}
}
