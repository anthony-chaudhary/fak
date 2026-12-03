package metalgemm

import (
	"errors"
	"fmt"
)

// LargeLMHeadRowThreshold is the output-row threshold at or above which the
// rotation store dtype defaults to FP32 to preserve LM-head numerics.
const LargeLMHeadRowThreshold = 65536

// ErrRotationDtypeMismatch is returned when a rotation store dtype violates the
// GEMV read dtype or FP32 LM-head numerics invariant.
var ErrRotationDtypeMismatch = errors.New("metalgemm: rotation store dtype violates numerics invariant")

// RotationDtypeSpec describes the target linear layer for rotation storage.
type RotationDtypeSpec struct {
	LayerName     string
	OutRows       int
	IsLMHead      bool
	GEMVReadDtype BoundaryStoreDtype
	OverrideStore BoundaryStoreDtype
}

// RotationDtypePlan captures the resolved rotation compute and store dtypes.
type RotationDtypePlan struct {
	LayerName     string
	ComputeDtype  BoundaryStoreDtype
	StoreDtype    BoundaryStoreDtype
	GEMVReadDtype BoundaryStoreDtype
	ForcedFP32    bool
	Reason        string
}

// ResolveRotationStoreDtype enforces the numerics invariant:
//   - Rotation math always executes in FP32.
//   - LM heads (or layers with OutRows >= LargeLMHeadRowThreshold) force FP32
//     store dtype unless an explicit OverrideStore is provided.
//   - All other layers store in GEMVReadDtype so no extra cast sits between
//     rotation output and GEMV read.
func ResolveRotationStoreDtype(spec RotationDtypeSpec) (RotationDtypePlan, error) {
	if !isSupportedBoundaryDtype(spec.GEMVReadDtype) {
		return RotationDtypePlan{}, fmt.Errorf("metalgemm: unsupported GEMVReadDtype %q", spec.GEMVReadDtype)
	}
	if spec.OutRows < 0 {
		return RotationDtypePlan{}, fmt.Errorf("metalgemm: OutRows must be non-negative, got %d", spec.OutRows)
	}

	plan := RotationDtypePlan{
		LayerName:     spec.LayerName,
		ComputeDtype:  BoundaryStoreF32,
		GEMVReadDtype: spec.GEMVReadDtype,
	}

	if spec.OverrideStore != "" {
		if !isSupportedBoundaryDtype(spec.OverrideStore) {
			return RotationDtypePlan{}, fmt.Errorf("metalgemm: unsupported OverrideStore %q", spec.OverrideStore)
		}
		plan.StoreDtype = spec.OverrideStore
		plan.Reason = "explicit store dtype override"
		return plan, nil
	}

	if spec.IsLMHead || spec.OutRows >= LargeLMHeadRowThreshold {
		plan.StoreDtype = BoundaryStoreF32
		plan.ForcedFP32 = true
		if spec.IsLMHead {
			plan.Reason = "LM head numerics invariant requires FP32 store"
		} else {
			plan.Reason = fmt.Sprintf("OutRows %d >= %d requires FP32 store", spec.OutRows, LargeLMHeadRowThreshold)
		}
		return plan, nil
	}

	plan.StoreDtype = spec.GEMVReadDtype
	plan.Reason = "matched GEMV read dtype"
	return plan, nil
}

// ValidateRotationDtypeInvariant verifies that a planned or configured
// rotation store dtype obeys the GEMV read dtype / FP32 LM-head invariant.
func ValidateRotationDtypeInvariant(spec RotationDtypeSpec, actualStore BoundaryStoreDtype) error {
	expected, err := ResolveRotationStoreDtype(spec)
	if err != nil {
		return err
	}
	if actualStore != expected.StoreDtype {
		return fmt.Errorf("%w: layer %q store=%q want=%q (%s)",
			ErrRotationDtypeMismatch, spec.LayerName, actualStore, expected.StoreDtype, expected.Reason)
	}
	return nil
}

func isSupportedBoundaryDtype(d BoundaryStoreDtype) bool {
	switch d {
	case BoundaryStoreF32, BoundaryStoreF16, BoundaryStoreBF16:
		return true
	default:
		return false
	}
}
