package model

import (
	"errors"
	"strings"
	"testing"
)

func v41ReshapeMHCMixToPublished(t *testing.T, m *Model) {
	t.Helper()
	H := m.Cfg.HiddenSize
	name := layerName(0, "mhc.mixes.weight")
	meta, ok := m.manifest[name]
	if !ok {
		t.Fatalf("fixture missing %s", name)
	}
	if len(meta.Shape) != 2 || meta.Shape[0] != v41MHCMixWidth || meta.Shape[1] != H {
		t.Fatalf("fixture %s shape = %v, want [%d %d]", name, meta.Shape, v41MHCMixWidth, H)
	}
	meta.Shape = []int{4 * H, v41MHCMixWidth}
	m.manifest[name] = meta
}

func TestV41ForwardAdmitsPublishedMHCFlattenedGeometry(t *testing.T) {
	m := v41ReducedModel(t)
	v41ReshapeMHCMixToPublished(t, m)

	if err := m.v41ForwardAdmitted(); err != nil {
		t.Fatalf("published flattened mHC geometry refused at admission: %v", err)
	}
}

func TestV41ForwardReducedMHCStaysAdmitted(t *testing.T) {
	m := v41ReducedModel(t)
	if err := m.v41ForwardAdmitted(); err != nil {
		t.Fatalf("reduced mHC geometry admission error = %v, want nil", err)
	}
}

func TestV41ForwardWrongMHCShapeStillRefuses(t *testing.T) {
	for _, rankMismatch := range []bool{false, true} {
		name := "wrong-dimensions"
		if rankMismatch {
			name = "wrong-rank"
		}
		t.Run(name, func(t *testing.T) {
			m := v41ReducedModel(t)
			name := layerName(0, "mhc.mixes.weight")
			meta := m.manifest[name]
			meta.Shape = []int{v41MHCMixWidth + 1, m.Cfg.HiddenSize}
			if rankMismatch {
				meta.Shape = []int{v41MHCMixWidth, m.Cfg.HiddenSize, 1}
			}
			m.manifest[name] = meta

			err := m.v41ForwardAdmitted()
			if !errors.Is(err, ErrV41ForwardStage) {
				t.Fatalf("mis-shaped mHC mix admission error = %v, want ErrV41ForwardStage", err)
			}
			if errors.Is(err, errV41MHCMixMissing) {
				t.Fatalf("present mis-shaped mHC mix error = %v, must not report missing tensor", err)
			}
			if !strings.Contains(err.Error(), name) {
				t.Fatalf("mis-shaped mHC mix error = %v, want it to name %s", err, name)
			}
		})
	}
}

func TestV41ForwardAbsentMHCMixStillRefuses(t *testing.T) {
	m := v41ReducedModel(t)
	name := layerName(0, "mhc.mixes.weight")
	delete(m.manifest, name)

	err := m.v41ForwardAdmitted()
	if !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("absent mHC mix admission error = %v, want ErrV41ForwardStage", err)
	}
	if !errors.Is(err, errV41MHCMixMissing) {
		t.Fatalf("absent mHC mix error = %v, want errV41MHCMixMissing", err)
	}
	var missing *v41MissingMHCMixError
	if !errors.As(err, &missing) || missing.Name != name {
		t.Fatalf("absent mHC mix error = %v, want missing tensor %s", err, name)
	}
	var stage *V41ForwardError
	if !errors.As(err, &stage) || stage.Stage != v41StageMHC || stage.Layer != 0 {
		t.Fatalf("absent mHC mix error = %v, want mHC stage at layer 0", err)
	}
}
