package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func TestWeightHALWarmCacheHitZeroAllocs(t *testing.T) {
	m := qwen35MTPEnabledSyntheticModel(t)
	s, err := m.NewBackendSessionChecked(compute.Default())
	if err != nil {
		t.Fatalf("NewBackendSessionChecked: %v", err)
	}
	defer s.Close()

	var nameA, nameB string
	for name := range m.manifest {
		if nameA == "" {
			nameA = name
		} else {
			nameB = name
			break
		}
	}
	if nameA == "" || nameB == "" {
		t.Fatalf("need at least 2 manifest tensors, got %q and %q", nameA, nameB)
	}

	first := s.weightHAL(nameA)
	if first.Buf() == nil {
		t.Fatalf("cold weightHAL(%q) returned nil buf", nameA)
	}
	if _, ok := s.halW[nameA]; !ok {
		t.Fatalf("expected %q cached in halW", nameA)
	}

	warm := s.weightHAL(nameA)
	if warm.Buf() != first.Buf() {
		t.Fatalf("warm weightHAL(%q) returned different buffer", nameA)
	}

	allocs := testing.AllocsPerRun(50, func() {
		if got := s.weightHAL(nameA); got.Buf() != first.Buf() {
			t.Fatalf("warm hit buffer mismatch")
		}
	})
	if allocs != 0 {
		t.Fatalf("warm weightHAL(%q) allocs = %.1f, want 0", nameA, allocs)
	}

	second := s.weightHAL(nameB)
	if second.Buf() == nil {
		t.Fatalf("second cold weightHAL(%q) returned nil buf", nameB)
	}
	if got := s.weightHAL(nameB); got.Buf() != second.Buf() {
		t.Fatalf("warm weightHAL(%q) returned different buffer", nameB)
	}
}
