package model

import (
	"errors"
	"fmt"
	"sort"
)

var ErrActiveRankMembership = errors.New("model: active-rank membership refused")

type ActiveRankMask struct {
	active []bool
}

func AllActive(worldSize int) (ActiveRankMask, error) {
	if worldSize <= 0 {
		return ActiveRankMask{}, fmt.Errorf("%w: world size %d, want > 0", ErrActiveRankMembership, worldSize)
	}
	active := make([]bool, worldSize)
	for r := range active {
		active[r] = true
	}
	return ActiveRankMask{active: active}, nil
}

func NewActiveRankMask(worldSize int, alive []int) (ActiveRankMask, error) {
	if worldSize <= 0 {
		return ActiveRankMask{}, fmt.Errorf("%w: world size %d, want > 0", ErrActiveRankMembership, worldSize)
	}
	active := make([]bool, worldSize)
	live := 0
	for _, r := range alive {
		if r < 0 || r >= worldSize {
			return ActiveRankMask{}, fmt.Errorf("%w: member rank %d outside [0,%d)", ErrActiveRankMembership, r, worldSize)
		}
		if !active[r] {
			active[r] = true
			live++
		}
	}
	if live == 0 {
		return ActiveRankMask{}, fmt.Errorf("%w: membership set has no live rank over world %d", ErrActiveRankMembership, worldSize)
	}
	return ActiveRankMask{active: active}, nil
}

// WorldSize is the number of ranks the mask spans (alive plus dead).
func (m ActiveRankMask) WorldSize() int { return len(m.active) }

func (m ActiveRankMask) Active(r int) bool {
	return r >= 0 && r < len(m.active) && m.active[r]
}

// ActiveCount is the number of live ranks — the size of the subset the combine reduces over.
func (m ActiveRankMask) ActiveCount() int {
	n := 0
	for _, a := range m.active {
		if a {
			n++
		}
	}
	return n
}

// ActiveRanks returns the live ranks in ascending order.
func (m ActiveRankMask) ActiveRanks() []int {
	out := make([]int, 0, len(m.active))
	for r, a := range m.active {
		if a {
			out = append(out, r)
		}
	}
	return out
}

// DeadRanks returns the masked-out ranks in ascending order — the holes route-around skips.
func (m ActiveRankMask) DeadRanks() []int {
	out := make([]int, 0, len(m.active))
	for r, a := range m.active {
		if !a {
			out = append(out, r)
		}
	}
	return out
}

func MaskDispatch(dispatch map[int][]V4ExpertDispatch, mask ActiveRankMask) (map[int][]V4ExpertDispatch, []int, error) {
	live := make(map[int][]V4ExpertDispatch, len(dispatch))
	orphanSet := make(map[int]struct{})
	for rank, work := range dispatch {
		if rank < 0 || rank >= mask.WorldSize() {
			return nil, nil, fmt.Errorf("%w: dispatch rank %d outside [0,%d)", ErrActiveRankMembership, rank, mask.WorldSize())
		}
		if mask.Active(rank) {
			live[rank] = work
			continue
		}
		for _, item := range work {
			orphanSet[item.Expert] = struct{}{}
		}
	}
	orphaned := make([]int, 0, len(orphanSet))
	for e := range orphanSet {
		orphaned = append(orphaned, e)
	}
	sort.Ints(orphaned)
	return live, orphaned, nil
}

func CombineActivePartials(partials [][]float32, mask ActiveRankMask) ([]float32, int, error) {
	if len(partials) != mask.WorldSize() {
		return nil, 0, fmt.Errorf("%w: %d partials, want world size %d", ErrActiveRankMembership, len(partials), mask.WorldSize())
	}
	width := -1
	for r, p := range partials {
		if !mask.Active(r) || len(p) == 0 {
			continue
		}
		if width < 0 {
			width = len(p)
		} else if len(p) != width {
			return nil, 0, fmt.Errorf("%w: live rank %d partial width %d, want %d", ErrActiveRankMembership, r, len(p), width)
		}
	}
	if width <= 0 {
		return nil, 0, fmt.Errorf("%w: no live rank carries a partial (empty live subset)", ErrActiveRankMembership)
	}
	out := make([]float32, width)
	contributed := 0
	for r, p := range partials {
		if !mask.Active(r) || len(p) == 0 {
			continue
		}
		for i, v := range p {
			out[i] += v
		}
		contributed++
	}
	return out, contributed, nil
}
