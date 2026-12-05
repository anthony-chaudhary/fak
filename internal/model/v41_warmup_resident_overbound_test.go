package model

import (
	"errors"
	"runtime"
	"strings"
	"testing"
)

func v41MeasureAlloc(fn func()) uint64 {
	var before, after runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&before)
	fn()
	runtime.ReadMemStats(&after)
	return after.TotalAlloc - before.TotalAlloc
}

func TestV41WarmupResidentOverboundSpine(t *testing.T) {
	m := v41ReducedModel(t)

	const outA, inA = 1024, 2048 // wo_a-shaped, in a multiple of 256
	name := layerName(0, "attn.wo_a.weight")
	delete(m.manifest, name)
	if m.kqw == nil {
		m.kqw = map[string]*kQuantTensor{}
	}
	m.kqw[name] = quantizeKQuantFromRaw(v41ResidentQ2KRaw(outA, inA), outA, inA, kindQ2K)

	expand := uint64(outA) * uint64(inA) * 4 // one whole-tensor f32 block

	if _, err := m.v41ProjF32Into(0, "attn.wo_a.weight", nil); err != nil {
		t.Fatalf("warm v41ProjF32Into error = %v, want nil", err)
	}

	parentBytes := v41MeasureAlloc(func() {
		for l := 0; l < 4; l++ {
			if _, err := m.v41ProjF32(0, "attn.wo_a.weight"); err != nil {
				t.Fatalf("v41ProjF32 error = %v, want nil", err)
			}
		}
	})
	if parentBytes < 4*expand {
		t.Fatalf("v41ProjF32 over 4 calls allocated %d bytes, want >= %d (the fixture does not exercise the per-call expansion)", parentBytes, 4*expand)
	}

	scratch := &v41ProjScratch{}
	if _, err := m.v41ProjF32Into(0, "attn.wo_a.weight", scratch.woA); err != nil {
		t.Fatalf("v41ProjF32Into error = %v, want nil", err)
	}
	scratch.woA = nil
	scratchBytes := v41MeasureAlloc(func() {
		for l := 0; l < 4; l++ {
			w, err := m.v41ProjF32Into(0, "attn.wo_a.weight", scratch.woA)
			if err != nil {
				t.Fatalf("v41ProjF32Into error = %v, want nil", err)
			}
			scratch.woA = w
		}
	})
	if scratchBytes >= 4*expand {
		t.Fatalf("reused-scratch read over 4 calls allocated %d bytes, want < %d (the scratch is not being reused)", scratchBytes, 4*expand)
	}
	t.Logf("alloc parent=%d scratch=%d one-expansion=%d", parentBytes, scratchBytes, expand)
}

func TestV41ProjF32IntoByteIdentical(t *testing.T) {
	m := v41ReducedModel(t)

	name := layerName(0, "attn.wo_a.weight")
	shape := v41ProjectionShape(t, m, "attn.wo_a.weight")
	out, in := shape[0], shape[1]
	delete(m.manifest, name)
	if m.kqw == nil {
		m.kqw = map[string]*kQuantTensor{}
	}
	m.kqw[name] = quantizeKQuantFromRaw(v41ResidentQ8Raw(out, in), out, in, kindQ8_0)

	want, ok := m.residentF32Mat(name)
	if !ok {
		t.Fatalf("residentF32Mat(%s) not resident; fixture is wrong", name)
	}
	got, err := m.v41ProjF32Into(0, "attn.wo_a.weight", nil)
	if err != nil {
		t.Fatalf("v41ProjF32Into error = %v, want nil", err)
	}
	if len(got) != len(want) {
		t.Fatalf("v41ProjF32Into len = %d, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("v41ProjF32Into[%d] = %v, want byte-identical %v", i, got[i], want[i])
		}
	}

	m2 := v41ReducedModel(t)
	mname := layerName(0, "attn.wo_b.weight")
	if !m2.has(mname) {
		t.Fatalf("reduced fixture is missing the f32 manifest entry %s", mname)
	}
	want2 := m2.tensor(mname)
	got2, err := m2.v41ProjF32Into(0, "attn.wo_b.weight", nil)
	if err != nil {
		t.Fatalf("f32-manifest v41ProjF32Into error = %v, want nil", err)
	}
	if len(got2) != len(want2) {
		t.Fatalf("f32-manifest v41ProjF32Into len = %d, want %d", len(got2), len(want2))
	}
	for i := range want2 {
		if got2[i] != want2[i] {
			t.Fatalf("f32-manifest v41ProjF32Into[%d] = %v, want byte-identical %v", i, got2[i], want2[i])
		}
	}
}

func TestV41ProjF32IntoFailsClosedWhenAbsent(t *testing.T) {
	m := v41ReducedModel(t)
	name := layerName(0, "attn.wo_a.weight")
	delete(m.manifest, name)
	if m.kqw != nil {
		delete(m.kqw, name)
	}

	_, err := m.v41ProjF32Into(0, "attn.wo_a.weight", nil)
	if err == nil {
		t.Fatalf("v41ProjF32Into on an absent tensor returned nil error, want a typed refusal")
	}
	if !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("v41ProjF32Into error = %v, want errors.Is(err, ErrV41ForwardStage)", err)
	}
	if !strings.Contains(err.Error(), name) {
		t.Fatalf("v41ProjF32Into error %q does not name the tensor %s", err.Error(), name)
	}
}

func TestV41WarmupScratchForwardStaysFinite(t *testing.T) {
	m := v41ReducedModel(t)
	for _, leaf := range []string{"attn.wo_a.weight", "attn.wo_b.weight"} {
		shape := v41ProjectionShape(t, m, leaf)
		raw := v41ResidentQ8Raw(shape[0], shape[1])
		v41MoveProjToResidentKQuant(m, 0, leaf, shape, raw, kindQ8_0)
	}
	if err := m.v41ForwardAdmitted(); err != nil {
		t.Fatalf("admission error = %v, want nil", err)
	}
	act, err := m.forwardV41([]int{1, 3}, nil)
	if err != nil {
		t.Fatalf("forward error = %v, want nil", err)
	}
	if len(act.Logits) != 2 {
		t.Fatalf("forward produced %d logit rows, want 2", len(act.Logits))
	}
	for r, row := range act.Logits {
		for i, v := range row {
			if v != v || v > 3.4e38 || v < -3.4e38 {
				t.Fatalf("logits[%d][%d] = %v, want finite", r, i, v)
			}
		}
	}
}

func TestV41ProjF32IntoManifestViewIsNotAliased(t *testing.T) {
	m := v41ReducedModelLayers(t, 2)

	leaf := "attn.wo_a.weight"
	manName := layerName(0, leaf)
	manView := m.tensor(manName)
	if len(manView) == 0 {
		t.Fatalf("fixture is missing the f32 manifest weight %s", manName)
	}
	want := append([]float32(nil), manView...)

	shape := v41ProjectionShape(t, m, leaf)
	out, in := shape[0], shape[1]

	scratch := &v41ProjScratch{}
	got, err := m.v41ProjF32Into(0, leaf, scratch.woA)
	if err != nil {
		t.Fatalf("manifest read error = %v, want nil", err)
	}
	scratch.woA = got
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("manifest read[%d] = %v, want %v", i, got[i], want[i])
		}
	}
	if len(got) > 0 && &got[0] == &manView[0] {
		t.Fatalf("v41ProjF32Into returned a buffer aliasing the model's manifest memory; a later layer's dequant would corrupt it")
	}

	raw := v41ResidentQ8Raw(out, in)
	v41MoveProjToResidentKQuant(m, 1, leaf, shape, raw, kindQ8_0)
	got2, err := m.v41ProjF32Into(1, leaf, scratch.woA)
	if err != nil {
		t.Fatalf("layer-1 quant read error = %v, want nil", err)
	}
	scratch.woA = got2

	after := m.tensor(manName)
	if len(after) != len(want) {
		t.Fatalf("layer-0 manifest weight len = %d, want %d", len(after), len(want))
	}
	for i := range want {
		if after[i] != want[i] {
			t.Fatalf("layer-0 manifest weight[%d] = %v, want unchanged %v (the reused scratch aliased model memory)", i, after[i], want[i])
		}
	}
}
