package model

import (
	"errors"
	"math"
	"slices"
	"testing"
)

func TestVerifyWidthSampleSchedule_AlwaysIncludes8And9(t *testing.T) {
	// Even if baseWidths omits 8 and 9, the schedule injects both when maxWidth >= 9.
	got, err := VerifyWidthSampleSchedule(16, []int{1, 4, 6, 12, 16})
	if err != nil {
		t.Fatalf("VerifyWidthSampleSchedule: %v", err)
	}
	want := []int{1, 4, 6, 8, 9, 12, 16}
	if !slices.Equal(got, want) {
		t.Fatalf("VerifyWidthSampleSchedule = %v, want %v", got, want)
	}

	// At maxWidth = 8, include 8 without 9.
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
	// Simulate a 4-bit verify curve with a +30ms tile step between width 8 and 9.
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
	// Width 7 lies between 6 (10.5) and 8 (10.7), so it must be 10.6 — NOT
	// polluted by the 30ms jump at width 9.
	if math.Abs(curve[7]-10.6) > 1e-9 {
		t.Fatalf("curve[7] = %v, want 10.6", curve[7])
	}
	if math.Abs(curve[8]-10.7) > 1e-9 || math.Abs(curve[9]-40.7) > 1e-9 {
		t.Fatalf("tile step anchors = (%v, %v), want (10.7, 40.7)", curve[8], curve[9])
	}
}

func TestInterpolateVerifyWidthCurve_RefusesMissingTileStepAnchors(t *testing.T) {
	// Missing width 9 when maxWidth >= 9 must be refused.
	_, err := InterpolateVerifyWidthCurve(12, map[int]float64{
		1:  10.0,
		8:  10.7,
		12: 41.0,
	})
	if !errors.Is(err, ErrVerifyWidthMissingTileStepAnchors) {
		t.Fatalf("expected ErrVerifyWidthMissingTileStepAnchors, got %v", err)
	}

	// Missing width 8 when maxWidth >= 9 must also be refused.
	_, err = InterpolateVerifyWidthCurve(12, map[int]float64{
		1:  10.0,
		9:  40.7,
		12: 41.0,
	})
	if !errors.Is(err, ErrVerifyWidthMissingTileStepAnchors) {
		t.Fatalf("expected ErrVerifyWidthMissingTileStepAnchors, got %v", err)
	}
}
