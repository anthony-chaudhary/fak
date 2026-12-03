package modelengine

import (
	"errors"
	"testing"
)

func TestArenaPrepareBansDynamicAlloc(t *testing.T) {
	arena := NewArenaWorkspace()

	if _, err := arena.Acquire("proj", 64); !errors.Is(err, ErrArenaNotPrepared) {
		t.Fatalf("expected ErrArenaNotPrepared before Prepare, got %v", err)
	}

	err := arena.Prepare([]WorkspaceSpec{
		{Name: "proj", SizeBytes: 256},
		{Name: "moe", SizeBytes: 512},
	})
	if err != nil {
		t.Fatalf("Prepare failed: %v", err)
	}
	if err := arena.Prepare(nil); !errors.Is(err, ErrArenaAlreadyPrepared) {
		t.Fatalf("expected ErrArenaAlreadyPrepared on second Prepare, got %v", err)
	}

	// Unprepared workspace or oversized request must fail closed.
	if _, err := arena.Acquire("unknown", 16); !errors.Is(err, ErrDynamicAllocBanned) {
		t.Fatalf("expected ErrDynamicAllocBanned for unknown workspace, got %v", err)
	}
	if _, err := arena.Acquire("proj", 512); !errors.Is(err, ErrDynamicAllocBanned) {
		t.Fatalf("expected ErrDynamicAllocBanned for oversized acquire, got %v", err)
	}

	// Timed kernel execution must perform zero heap allocations.
	allocs := testing.AllocsPerRun(20, func() {
		err := arena.RunTimedKernel(func(w *ArenaWorkspace) error {
			p, err := w.Acquire("proj", 128)
			if err != nil {
				return err
			}
			m, err := w.Acquire("moe", 256)
			if err != nil {
				return err
			}
			p[0] = 1
			m[0] = 2
			return nil
		})
		if err != nil {
			t.Fatalf("RunTimedKernel failed: %v", err)
		}
	})
	if allocs != 0 {
		t.Fatalf("expected 0 heap allocs in timed kernel, got %v", allocs)
	}
}
