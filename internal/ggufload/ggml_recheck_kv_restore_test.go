package ggufload

import (
	"errors"
	"testing"
)

func TestGGMLRecheckRestoreKVCellsWithRollback(t *testing.T) {
	dst := []KVCellRow{
		{K: []float32{9, 9}, V: []float32{9, 9}},
		{K: []float32{8, 8}, V: []float32{8, 8}},
		{K: []float32{7, 7}, V: []float32{7, 7}},
	}

	// Out-of-bounds cellCount fails closed without mutating dst.
	if err := RestoreKVCellsWithRollback(dst, 1, 3, func(int, *KVCellRow) error { return nil }); !errors.Is(err, ErrKVRestoreBounds) {
		t.Fatalf("expected ErrKVRestoreBounds, got %v", err)
	}
	if dst[1].K[0] != 8 {
		t.Fatalf("out-of-bounds check mutated dst[1]: %v", dst[1].K)
	}

	// Failure mid-restore zeroes partially written rows.
	ioErr := errors.New("corrupt snapshot")
	err := RestoreKVCellsWithRollback(dst, 0, 3, func(i int, cell *KVCellRow) error {
		cell.K[0], cell.K[1] = 1, 2
		cell.V[0], cell.V[1] = 3, 4
		if i == 1 {
			return ioErr
		}
		return nil
	})
	if !errors.Is(err, ioErr) {
		t.Fatalf("got err=%v, want %v", err, ioErr)
	}
	for i := 0; i <= 1; i++ {
		if dst[i].K[0] != 0 || dst[i].K[1] != 0 || dst[i].V[0] != 0 || dst[i].V[1] != 0 {
			t.Fatalf("row %d not zeroed on rollback: %+v", i, dst[i])
		}
	}
	if dst[2].K[0] != 7 {
		t.Fatalf("untouched row 2 mutated: %+v", dst[2])
	}
}
