package guard

import (
	"slices"
	"testing"
)

func TestDSHarnessOwnerScopeReverseUnwindAndReentrantClose(t *testing.T) {
	scope := NewOwnerScope("ext-a")
	var order []string
	_ = scope.Defer(func() error {
		order = append(order, "first")
		return nil
	})
	_ = scope.Defer(func() error {
		order = append(order, "second")
		return scope.Close() // reentrant close must be safe
	})
	if err := scope.Close(); err != nil {
		t.Fatalf("Close failed: %v", err)
	}
	if !slices.Equal(order, []string{"second", "first"}) {
		t.Fatalf("unwind order = %v, want [second first]", order)
	}
	if err := scope.Defer(func() error { return nil }); err == nil {
		t.Fatal("Defer after Close must fail")
	}
}

func TestDSHarnessGenerationGCKeepsAllPinnedRoots(t *testing.T) {
	all := []string{"g1", "g2", "g3", "g4", "g5", "g6"}
	roots := GenerationRoots{
		Current:     "g6",
		LastGood:    "g5",
		Sessions:    []string{"g3"},
		Checkpoints: []string{"g2"},
	}
	got := ReclaimableGenerations(all, roots)
	if !slices.Equal(got, []string{"g1", "g4"}) {
		t.Fatalf("reclaimable = %v, want [g1 g4]", got)
	}
}
