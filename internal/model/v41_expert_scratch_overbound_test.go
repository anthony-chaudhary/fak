package model

import (
	"errors"
	"strings"
	"testing"
)

func TestV41ExpertScratchOverboundSpine(t *testing.T) {
	m := v41TierOnlyModel(t, ExpertCheckpointQ4K)

	const leaf = "w1.weight"
	name := layerName(0, "ffn.experts.0."+leaf)
	if !m.expertCheckpoint.Has(name) {
		t.Fatalf("fixture tier does not index %s", name)
	}

	if _, err := m.v41ExpertF32(0, "ffn.experts.0."+leaf); err != nil {
		t.Fatalf("warm v41ExpertF32 error = %v, want nil", err)
	}
	warm, err := m.v41ExpertF32(0, "ffn.experts.0."+leaf)
	if err != nil {
		t.Fatalf("v41ExpertF32 error = %v, want nil", err)
	}
	expand := uint64(len(warm)) * 4 // one whole-tensor f32 block

	const reads = 8
	parentBytes := v41MeasureAlloc(func() {
		for i := 0; i < reads; i++ {
			if _, err := m.v41ExpertF32(0, "ffn.experts.0."+leaf); err != nil {
				t.Fatalf("v41ExpertF32 error = %v, want nil", err)
			}
		}
	})
	if parentBytes < reads*expand {
		t.Fatalf("v41ExpertF32 over %d reads allocated %d bytes, want >= %d (the fixture does not exercise the per-read expansion)", reads, parentBytes, reads*expand)
	}

	scratch := &v41ProjScratch{}
	if _, err := m.v41ExpertF32Into(0, "ffn.experts.0."+leaf, scratch.exp1); err != nil {
		t.Fatalf("v41ExpertF32Into warm error = %v, want nil", err)
	}
	scratch.exp1 = nil
	scratchBytes := v41MeasureAlloc(func() {
		for i := 0; i < reads; i++ {
			w, err := m.v41ExpertF32Into(0, "ffn.experts.0."+leaf, scratch.exp1)
			if err != nil {
				t.Fatalf("v41ExpertF32Into error = %v, want nil", err)
			}
			scratch.exp1 = w
		}
	})
	if scratchBytes >= reads*expand {
		t.Fatalf("reused-buffer expert read over %d reads allocated %d bytes, want < %d (the scratch is not being reused)", reads, scratchBytes, reads*expand)
	}
	t.Logf("alloc expert parent=%d scratch=%d one-expansion=%d", parentBytes, scratchBytes, expand)
}

func TestV41ExpertF32IntoByteIdentical(t *testing.T) {
	m := v41TierOnlyModel(t, ExpertCheckpointQ4K)
	const leaf = "ffn.experts.0.w1.weight"

	want, err := m.v41ExpertF32(0, leaf)
	if err != nil {
		t.Fatalf("v41ExpertF32 error = %v, want nil", err)
	}
	got, err := m.v41ExpertF32Into(0, leaf, nil)
	if err != nil {
		t.Fatalf("v41ExpertF32Into error = %v, want nil", err)
	}
	if len(got) != len(want) {
		t.Fatalf("v41ExpertF32Into len = %d, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("v41ExpertF32Into[%d] = %v, want byte-identical %v", i, got[i], want[i])
		}
	}
}

func TestV41ExpertF32IntoManifestViewIsNotAliased(t *testing.T) {
	m := v41ReducedModel(t)
	const leaf = "ffn.experts.0.w1.weight"
	name := layerName(0, leaf)
	view := m.tensor(name)
	if len(view) == 0 {
		t.Fatalf("fixture is missing the f32 manifest expert weight %s", name)
	}
	want := append([]float32(nil), view...)

	scratch := &v41ProjScratch{}
	got, err := m.v41ExpertF32Into(0, leaf, scratch.exp1)
	if err != nil {
		t.Fatalf("manifest expert read error = %v, want nil", err)
	}
	scratch.exp1 = got
	if len(got) > 0 && len(view) > 0 && &got[0] == &view[0] {
		t.Fatalf("v41ExpertF32Into returned a buffer aliasing the model's manifest memory")
	}
	after := m.tensor(name)
	for i := range want {
		if after[i] != want[i] {
			t.Fatalf("manifest expert weight[%d] = %v, want unchanged %v", i, after[i], want[i])
		}
	}
}

func TestV41ExpertF32IntoFailsClosedWhenAbsent(t *testing.T) {
	m := v41ReducedModel(t)
	const leaf = "ffn.experts.0.w1.weight"
	name := layerName(0, leaf)
	delete(m.manifest, name)
	if m.kqw != nil {
		delete(m.kqw, name)
	}

	_, err := m.v41ExpertF32Into(0, leaf, nil)
	if err == nil {
		t.Fatalf("v41ExpertF32Into on an absent tensor returned nil error, want a typed refusal")
	}
	if !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("v41ExpertF32Into error = %v, want errors.Is(err, ErrV41ForwardStage)", err)
	}
	if !strings.Contains(err.Error(), name) {
		t.Fatalf("v41ExpertF32Into error %q does not name the tensor %s", err.Error(), name)
	}
}

func TestV41ExpertScratchForwardStaysFinite(t *testing.T) {
	m := v41TierOnlyModel(t, ExpertCheckpointQ4K)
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
