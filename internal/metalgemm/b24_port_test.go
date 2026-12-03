package metalgemm

import (
	"errors"
	"testing"
)

func TestB24ResolveRotationStoreDtypeMatchesGEMVRead(t *testing.T) {
	for _, dt := range []BoundaryStoreDtype{BoundaryStoreF32, BoundaryStoreF16, BoundaryStoreBF16} {
		plan, err := ResolveRotationStoreDtype(RotationDtypeSpec{
			LayerName:     "blk.1.ffn_down",
			OutRows:       5120,
			GEMVReadDtype: dt,
		})
		if err != nil {
			t.Fatalf("ResolveRotationStoreDtype(%s) failed: %v", dt, err)
		}
		if plan.ComputeDtype != BoundaryStoreF32 {
			t.Fatalf("expected FP32 compute dtype, got %q", plan.ComputeDtype)
		}
		if plan.StoreDtype != dt || plan.ForcedFP32 {
			t.Fatalf("expected StoreDtype=%q ForcedFP32=false, got %+v", dt, plan)
		}
	}
}

func TestB24LMHeadAndLargeVocabForceFP32Store(t *testing.T) {
	cases := []RotationDtypeSpec{
		{LayerName: "lm_head", OutRows: 32000, IsLMHead: true, GEMVReadDtype: BoundaryStoreF16},
		{LayerName: "output_proj", OutRows: 151936, IsLMHead: false, GEMVReadDtype: BoundaryStoreBF16},
	}

	for _, spec := range cases {
		plan, err := ResolveRotationStoreDtype(spec)
		if err != nil {
			t.Fatalf("%s failed: %v", spec.LayerName, err)
		}
		if plan.StoreDtype != BoundaryStoreF32 || !plan.ForcedFP32 {
			t.Fatalf("%s expected forced FP32 store, got %+v", spec.LayerName, plan)
		}
		if err := ValidateRotationDtypeInvariant(spec, BoundaryStoreF16); !errors.Is(err, ErrRotationDtypeMismatch) {
			t.Fatalf("%s expected ErrRotationDtypeMismatch for F16 store, got %v", spec.LayerName, err)
		}
		if err := ValidateRotationDtypeInvariant(spec, BoundaryStoreF32); err != nil {
			t.Fatalf("%s unexpected invariant error for FP32 store: %v", spec.LayerName, err)
		}
	}
}

func TestB24ExplicitOverrideAndInvalidInput(t *testing.T) {
	plan, err := ResolveRotationStoreDtype(RotationDtypeSpec{
		LayerName:     "lm_head",
		OutRows:       151936,
		IsLMHead:      true,
		GEMVReadDtype: BoundaryStoreF16,
		OverrideStore: BoundaryStoreF16,
	})
	if err != nil {
		t.Fatalf("override failed: %v", err)
	}
	if plan.StoreDtype != BoundaryStoreF16 || plan.ForcedFP32 {
		t.Fatalf("expected explicit F16 override, got %+v", plan)
	}

	if _, err := ResolveRotationStoreDtype(RotationDtypeSpec{
		LayerName:     "bad",
		GEMVReadDtype: BoundaryStoreDtype("q4"),
	}); err == nil {
		t.Fatal("expected error for unsupported GEMVReadDtype")
	}
}
