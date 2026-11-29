package ggufload

import (
	"errors"
	"testing"
)

func TestGGMLRecheckReserveGraphSplitsPropagatesError(t *testing.T) {
	splits := []GraphSplitBudget{
		{BackendName: "cpu", Bytes: 1024},
		{BackendName: "gpu0", Bytes: 4096},
	}

	ptrs, err := ReserveGraphSplits(splits, func(backend string, bytes int64) (uintptr, error) {
		if backend == "gpu0" {
			return 0, errors.New("out of device memory")
		}
		return 0x1000, nil
	})
	if !errors.Is(err, ErrGraphReserveFailed) {
		t.Fatalf("got err=%v, want ErrGraphReserveFailed", err)
	}
	if ptrs != nil {
		t.Fatalf("expected nil ptrs on failure, got %v", ptrs)
	}

	// Null pointer with non-zero bytes must also fail closed.
	_, err = ReserveGraphSplits(splits[:1], func(string, int64) (uintptr, error) {
		return 0, nil
	})
	if !errors.Is(err, ErrGraphReserveFailed) {
		t.Fatalf("expected ErrGraphReserveFailed on null buffer, got %v", err)
	}

	// Healthy reservation succeeds.
	ptrs, err = ReserveGraphSplits(splits, func(backend string, _ int64) (uintptr, error) {
		if backend == "cpu" {
			return 0x1000, nil
		}
		return 0x2000, nil
	})
	if err != nil || len(ptrs) != 2 || ptrs[0] != 0x1000 || ptrs[1] != 0x2000 {
		t.Fatalf("got ptrs=%v err=%v", ptrs, err)
	}
}
