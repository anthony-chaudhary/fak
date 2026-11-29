package ggufload

import (
	"errors"
	"fmt"
)

var ErrGraphReserveFailed = errors.New("ggufload: graph buffer reservation failed")

// GraphSplitBudget describes a single backend split's memory reservation request.
type GraphSplitBudget struct {
	BackendName string
	Bytes       int64
}

// ReserveGraphSplits validates and reserves memory for each graph split,
// propagating reservation failures as explicit errors instead of continuing
// with a nil buffer.
func ReserveGraphSplits(splits []GraphSplitBudget, reserveFn func(backend string, bytes int64) (uintptr, error)) ([]uintptr, error) {
	ptrs := make([]uintptr, 0, len(splits))
	for i, s := range splits {
		if s.Bytes < 0 {
			return nil, fmt.Errorf("%w: split %d (%s) negative bytes %d", ErrGraphReserveFailed, i, s.BackendName, s.Bytes)
		}
		ptr, err := reserveFn(s.BackendName, s.Bytes)
		if err != nil {
			return nil, fmt.Errorf("%w: split %d (%s): %v", ErrGraphReserveFailed, i, s.BackendName, err)
		}
		if s.Bytes > 0 && ptr == 0 {
			return nil, fmt.Errorf("%w: split %d (%s) returned null buffer for %d bytes", ErrGraphReserveFailed, i, s.BackendName, s.Bytes)
		}
		ptrs = append(ptrs, ptr)
	}
	return ptrs, nil
}
