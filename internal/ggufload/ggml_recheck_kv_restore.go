package ggufload

import (
	"errors"
	"fmt"
)

var ErrKVRestoreBounds = errors.New("ggufload: kv restore cell bounds exceeded")

// KVCellRow represents a single KV cache cell's K/V payload.
type KVCellRow struct {
	K []float32
	V []float32
}

// RestoreKVCellsWithRollback copies src rows into dst[startCell : startCell+len(src)].
// It bounds cellCount against len(dst) before mutating, and if copyFn fails
// mid-restore it zeroes every partially written row so free cells cannot leak
// stale data to attention.
func RestoreKVCellsWithRollback(dst []KVCellRow, startCell, cellCount int, copyFn func(idx int, cell *KVCellRow) error) error {
	if startCell < 0 || cellCount < 0 || startCell+cellCount > len(dst) {
		return fmt.Errorf("%w: start=%d count=%d len=%d", ErrKVRestoreBounds, startCell, cellCount, len(dst))
	}
	for i := 0; i < cellCount; i++ {
		idx := startCell + i
		if err := copyFn(i, &dst[idx]); err != nil {
			for j := startCell; j <= idx; j++ {
				clear(dst[j].K)
				clear(dst[j].V)
			}
			return err
		}
	}
	return nil
}
