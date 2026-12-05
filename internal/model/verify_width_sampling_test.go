package model

import (
	"errors"
	"math"
	"slices"
	"testing"
)

func TestVerifyWidthSampleSchedule_AlwaysIncludes8And9(t *testing.T) {
	got, err := VerifyWidthSampleSchedule(16, []int{1, 4, 6, 12, 16})
	if err != nil {
		t.Fatalf("VerifyWidthSampleSchedule: %v", err)
	}
	want := []int{1, 4, 6, 8, 9, 12, 16}
	if !slices.Equal(got, want) {
		t.Fatalf("VerifyWidthSampleSchedule = %v, want %v", got, want)
	}

	got8, err := VerifyWidthSampleSchedule(8, []int{1, 4})
	if err != nil {
		t.Fatalf("VerifyWidthSampleSchedule(8): %v", err)
	}
	want8 := []int{1, 4, 8}
	if !slices.Equal(got8, want8) {
		t.Fatalf("VerifyWidthSampleSchedule(8) = %v, want %v", got8, want8)
	}
}

func TestInterpolateVerifyWidthCurve_AvoidsTileStepOverchargeAtWidth7(t *testing.T) {
	measured := map[int]float64{
		1:  10.0,
		4:  10.3,
		6:  10.5,
		8:  10.7,
		9:  40.7,
		12: 41.0,
		16: 41.4,
	}
	curve, err := InterpolateVerifyWidthCurve(16, measured)
	if err != nil {
		t.Fatalf("InterpolateVerifyWidthCurve: %v", err)
	}
	if math.Abs(curve[7]-10.6) > 1e-9 {
		t.Fatalf("curve[7] = %v, want 10.6", curve[7])
	}
	if math.Abs(curve[8]-10.7) > 1e-9 || math.Abs(curve[9]-40.7) > 1e-9 {
		t.Fatalf("tile step anchors = (%v, %v), want (10.7, 40.7)", curve[8], curve[9])
	}
}

func TestInterpolateVerifyWidthCurve_RefusesMissingTileStepAnchors(t *testing.T) {
	_, err := InterpolateVerifyWidthCurve(12, map[int]float64{
		1:  10.0,
		8:  10.7,
		12: 41.0,
	})
	if !errors.Is(err, ErrVerifyWidthMissingTileStepAnchors) {
		t.Fatalf("expected ErrVerifyWidthMissingTileStepAnchors, got %v", err)
	}

	_, err = InterpolateVerifyWidthCurve(12, map[int]float64{
		1:  10.0,
		9:  40.7,
		12: 41.0,
	})
	if !errors.Is(err, ErrVerifyWidthMissingTileStepAnchors) {
		t.Fatalf("expected ErrVerifyWidthMissingTileStepAnchors, got %v", err)
	}
}
