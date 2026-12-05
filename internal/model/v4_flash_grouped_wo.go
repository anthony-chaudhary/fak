package model

import (
	"errors"
	"fmt"
)

var ErrV4GroupedWoAGeometry = errors.New("model: DeepSeek V4 Flash wo_a grouped geometry mismatch")

type v4GroupedWoA struct {
	Groups    int
	GroupRows int
	Hidden    int
}

// flatRows is the row count the flat published [rows, cols] weight must carry.
func (g v4GroupedWoA) flatRows() int { return g.Groups * g.GroupRows }

func v4GroupedWoAFromShape(cfg Config, rows, cols int) (v4GroupedWoA, error) {
	if cfg.OGroups <= 0 || cfg.OLoraRank <= 0 {
		return v4GroupedWoA{}, fmt.Errorf("%w: shape requires positive o_groups and o_lora_rank, got o_groups=%d o_lora_rank=%d", ErrV4GroupedWoAGeometry, cfg.OGroups, cfg.OLoraRank)
	}
	if cfg.OLoraRank%qBlk != 0 {
		return v4GroupedWoA{}, fmt.Errorf("%w: shape requires o_lora_rank divisible by qBlk=%d, got o_lora_rank=%d", ErrV4GroupedWoAGeometry, qBlk, cfg.OLoraRank)
	}
	wantRows := cfg.OGroups * cfg.OLoraRank
	if rows != wantRows {
		return v4GroupedWoA{}, fmt.Errorf("%w: flat weight shape rows=%d, want o_groups*o_lora_rank=%d", ErrV4GroupedWoAGeometry, rows, wantRows)
	}
	if cols <= 0 {
		return v4GroupedWoA{}, fmt.Errorf("%w: flat weight shape cols=%d, want positive hidden", ErrV4GroupedWoAGeometry, cols)
	}
	if cols%qBlk != 0 {
		return v4GroupedWoA{}, fmt.Errorf("%w: flat weight shape cols=%d is not divisible by qBlk=%d", ErrV4GroupedWoAGeometry, cols, qBlk)
	}
	return v4GroupedWoA{Groups: cfg.OGroups, GroupRows: cfg.OLoraRank, Hidden: cols}, nil
}

func v4ValidateGroupedWoAWeightShape(cfg Config, rows, cols int) (v4GroupedWoA, error) {
	return v4GroupedWoAFromShape(cfg, rows, cols)
}

func (g v4GroupedWoA) extractGroup(flat []float32, group int) []float32 {
	if group < 0 || group >= g.Groups {
		panic(fmt.Sprintf("model: v4GroupedWoA group %d out of range [0,%d)", group, g.Groups))
	}
	if g.Groups <= 0 || g.GroupRows <= 0 || g.Hidden <= 0 {
		panic("model: v4GroupedWoA has non-positive geometry")
	}
	want := g.flatRows() * g.Hidden
	if len(flat) != want {
		panic(fmt.Sprintf("model: v4GroupedWoA flat length %d, want %d", len(flat), want))
	}
	start := group * g.GroupRows * g.Hidden
	return flat[start : start+g.GroupRows*g.Hidden]
}
