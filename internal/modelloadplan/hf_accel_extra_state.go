// SPDX-License-Identifier: Apache-2.0

package modelloadplan

import (
	"errors"
	"fmt"
)

// RNGStateSnapshot captures per-rank RNG state for durable checkpoint bundles.
type RNGStateSnapshot struct {
	Rank   int
	Seed   uint64
	Offset uint64
}

// CheckpointBundle holds model weights, scheduler/step metadata, and per-rank RNG states.
type CheckpointBundle struct {
	Step      int
	Epoch     int
	RNGStates []RNGStateSnapshot
}

// CheckpointOverrides is returned on load so callers apply state explicitly without global mutation.
type CheckpointOverrides struct {
	ResumeStep  int
	ResumeEpoch int
	RNGByRank   map[int]RNGStateSnapshot
}

// LoadCheckpointOverrides validates a CheckpointBundle and returns explicit overrides without mutating globals.
func LoadCheckpointOverrides(bundle CheckpointBundle) (CheckpointOverrides, error) {
	if bundle.Step < 0 || bundle.Epoch < 0 {
		return CheckpointOverrides{}, fmt.Errorf("modelloadplan: invalid checkpoint step=%d epoch=%d", bundle.Step, bundle.Epoch)
	}
	byRank := make(map[int]RNGStateSnapshot, len(bundle.RNGStates))
	for _, st := range bundle.RNGStates {
		if st.Rank < 0 {
			return CheckpointOverrides{}, fmt.Errorf("modelloadplan: invalid rank %d in RNG snapshot", st.Rank)
		}
		if _, dup := byRank[st.Rank]; dup {
			return CheckpointOverrides{}, fmt.Errorf("modelloadplan: duplicate RNG state for rank %d", st.Rank)
		}
		byRank[st.Rank] = st
	}
	return CheckpointOverrides{
		ResumeStep:  bundle.Step,
		ResumeEpoch: bundle.Epoch,
		RNGByRank:   byRank,
	}, nil
}

// MetaTensorDescriptor declares shape, dtype, and element byte size with zero host RAM allocation.
type MetaTensorDescriptor struct {
	Name      string
	Shape     []int
	DType     string
	ElemBytes uint64
}

// PlannedBytes computes the byte footprint of the meta tensor without allocating payload storage.
func (d MetaTensorDescriptor) PlannedBytes() (uint64, error) {
	if d.Name == "" || d.DType == "" || d.ElemBytes == 0 || len(d.Shape) == 0 {
		return 0, errors.New("modelloadplan: incomplete meta tensor descriptor")
	}
	elems := uint64(1)
	for _, dim := range d.Shape {
		if dim <= 0 {
			return 0, fmt.Errorf("modelloadplan: non-positive dimension %d in %q", dim, d.Name)
		}
		u := uint64(dim)
		if elems > ^uint64(0)/u {
			return 0, fmt.Errorf("modelloadplan: element count overflow in %q", d.Name)
		}
		elems *= u
	}
	if elems > ^uint64(0)/d.ElemBytes {
		return 0, fmt.Errorf("modelloadplan: byte size overflow in %q", d.Name)
	}
	return elems * d.ElemBytes, nil
}
