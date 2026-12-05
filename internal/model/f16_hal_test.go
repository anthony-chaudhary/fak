package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type f16UploadRecordingBackend struct {
	compute.Backend
	uploads []compute.Dtype
}

func (r *f16UploadRecordingBackend) Caps() compute.Caps {
	c := r.Backend.Caps()
	c.UploadDtype = true
	return c
}

func (r *f16UploadRecordingBackend) Upload(t compute.Tensor, as compute.Dtype) compute.Tensor {
	r.uploads = append(r.uploads, as)
	return r.Backend.Upload(t, as)
}

func recordedDtype(uploads []compute.Dtype, want compute.Dtype) bool {
	for _, d := range uploads {
		if d == want {
			return true
		}
	}
	return false
}

func f16SyntheticModel() *Model {
	return NewSynthetic(Config{
		HiddenSize:        8,
		NumLayers:         1,
		NumHeads:          2,
		NumKVHeads:        1,
		HeadDim:           4,
		IntermediateSize:  16,
		VocabSize:         16,
		RMSNormEps:        1e-5,
		RopeTheta:         10000,
		TieWordEmbeddings: true,
	})
}

func TestSessionF16SelectRoutesWeightUploadToF16(t *testing.T) {
	m := f16SyntheticModel()
	name := layerName(0, "self_attn.q_proj.weight")

	beF16 := &f16UploadRecordingBackend{Backend: compute.Default()}
	s := &Session{M: m, Backend: beF16, F16: true, halW: map[string]compute.Tensor{}}
	_ = s.matWeightHAL(name)
	if !recordedDtype(beF16.uploads, compute.F16) {
		t.Fatalf("matWeightHAL with s.F16 requested upload dtypes %v, want one to be F16", beF16.uploads)
	}
	if _, ok := s.halW["f16:"+name]; !ok {
		t.Errorf("matWeightHAL(F16) did not cache the staged weight under f16:%s", name)
	}

	beBase := &f16UploadRecordingBackend{Backend: compute.Default()}
	base := &Session{M: m, Backend: beBase, halW: map[string]compute.Tensor{}}
	_ = base.matWeightHAL(name)
	if recordedDtype(beBase.uploads, compute.F16) {
		t.Fatalf("matWeightHAL without s.F16 requested F16 upload (uploads=%v); want the f32 path", beBase.uploads)
	}
	if _, ok := base.halW["f16:"+name]; ok {
		t.Errorf("matWeightHAL without s.F16 cached an f16-keyed weight; want the f32 path")
	}
}

func TestUseHALF16WeightsGatesOnUploadDtype(t *testing.T) {
	m := f16SyntheticModel()

	ref := &Session{M: m, Backend: compute.Default(), F16: true, halW: map[string]compute.Tensor{}}
	if compute.Default().Caps().UploadDtype {
		t.Skip("reference backend unexpectedly reports UploadDtype; the inert-path assertion does not apply")
	}
	if ref.useHALF16Weights() {
		t.Fatalf("useHALF16Weights true on a non-UploadDtype backend; want inert (f32) on the Reference")
	}

	up := &f16UploadRecordingBackend{Backend: compute.Default()}
	off := &Session{M: m, Backend: up, halW: map[string]compute.Tensor{}}
	if off.useHALF16Weights() {
		t.Fatalf("useHALF16Weights true with s.F16 unset")
	}

	on := &Session{M: m, Backend: up, F16: true, halW: map[string]compute.Tensor{}}
	if !on.useHALF16Weights() {
		t.Fatalf("useHALF16Weights false with s.F16 set on an UploadDtype backend")
	}
}
