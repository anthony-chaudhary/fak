// SPDX-License-Identifier: Apache-2.0

package model

import (
	"errors"
	"fmt"
)

// PicchioFlatSuperSize is the 4096-byte superblock alignment for flat expert extents.
const PicchioFlatSuperSize = uint64(4096)

// FlatExpertLoc describes one aligned expert payload extent in a flat store.
type FlatExpertLoc struct {
	Layer     int
	ExpertID  int
	Offset    uint64
	Len       uint64
	PaddedLen uint64
	Hash      uint64
}

// FlatExpertIndex maps (layer, expertID) to aligned FlatExpertLoc entries.
type FlatExpertIndex struct {
	locs map[uint64]FlatExpertLoc
}

func flatExpertKey(layer, expertID int) uint64 {
	return (uint64(uint32(layer)) << 32) | uint64(uint32(expertID))
}

// NewFlatExpertIndex validates alignment and builds a resident (layer, expertID) index.
func NewFlatExpertIndex(entries []FlatExpertLoc) (*FlatExpertIndex, error) {
	idx := &FlatExpertIndex{locs: make(map[uint64]FlatExpertLoc, len(entries))}
	for _, e := range entries {
		if e.Layer < 0 || e.ExpertID < 0 || e.Len == 0 || e.PaddedLen < e.Len {
			return nil, fmt.Errorf("model: invalid flat extent (%d,%d)", e.Layer, e.ExpertID)
		}
		if e.Offset%PicchioFlatSuperSize != 0 || e.PaddedLen%PicchioFlatSuperSize != 0 {
			return nil, fmt.Errorf("model: unaligned flat extent (%d,%d) offset=%d padded=%d", e.Layer, e.ExpertID, e.Offset, e.PaddedLen)
		}
		k := flatExpertKey(e.Layer, e.ExpertID)
		if _, dup := idx.locs[k]; dup {
			return nil, fmt.Errorf("model: duplicate flat extent (%d,%d)", e.Layer, e.ExpertID)
		}
		idx.locs[k] = e
	}
	return idx, nil
}

// Lookup returns the aligned extent for (layer, expertID).
func (idx *FlatExpertIndex) Lookup(layer, expertID int) (FlatExpertLoc, bool) {
	e, ok := idx.locs[flatExpertKey(layer, expertID)]
	return e, ok
}

// DirectIOPolicy decides whether a read can use unbuffered direct I/O or must fall back to buffered.
type DirectIOPolicy struct {
	PreferDirect bool
	SectorBytes  uint64
}

// SelectReadMode returns true for direct I/O when PreferDirect is set and offset/len are sector-aligned,
// otherwise falling back to buffered I/O.
func (p DirectIOPolicy) SelectReadMode(offset, length uint64) (useDirect bool, err error) {
	if length == 0 {
		return false, errors.New("model: read length must be > 0")
	}
	if !p.PreferDirect {
		return false, nil
	}
	if p.SectorBytes == 0 {
		return false, errors.New("model: sector bytes must be > 0 for direct I/O")
	}
	if offset%p.SectorBytes != 0 || length%p.SectorBytes != 0 {
		return false, nil
	}
	return true, nil
}
