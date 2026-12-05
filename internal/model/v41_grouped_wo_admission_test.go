package model

import (
	"errors"
	"strings"
	"testing"
)

func v41GroupedWoAConfig(t *testing.T) Config {
	t.Helper()
	cfg := v41FullGeometryConfig(t)
	cfg.OGroups = 2
	cfg.NumHeads = 4
	cfg.OLoraRank = 4
	return cfg
}

func v41GroupedWoAPublishedShape(cfg Config) (rows, cols int) {
	return cfg.OGroups * cfg.OLoraRank, (cfg.NumHeads / cfg.OGroups) * cfg.HeadDim
}

func v41BuildGroupedWoAModel(cfg Config, rows, cols int) *Model {
	m := v41BuildFullModel(cfg, v41KVLoraRank)
	m.manifest[layerName(0, "attn.wo_a.weight")] = tensorMeta{Dtype: "F32", Shape: []int{rows, cols}}
	return m
}

func TestV41GroupedWoAPublishedShapeAdmitted(t *testing.T) {
	cfg := v41GroupedWoAConfig(t)
	rows, cols := v41GroupedWoAPublishedShape(cfg)
	m := v41BuildGroupedWoAModel(cfg, rows, cols)
	if err := m.v41ForwardAdmitted(); err != nil {
		t.Fatalf("grouped published wo_a [%d %d] refused: %v", rows, cols, err)
	}
}

func TestV41GroupedWoAReducedFlatShapeStillAdmitted(t *testing.T) {
	cfg := v41GroupedWoAConfig(t)
	rows, cols := cfg.OLoraRank, cfg.NumHeads*cfg.HeadDim
	m := v41BuildGroupedWoAModel(cfg, rows, cols)
	if err := m.v41ForwardAdmitted(); err != nil {
		t.Fatalf("reduced flat wo_a [%d %d] refused: %v", rows, cols, err)
	}
}

func TestV41GroupedWoAElementCountParity(t *testing.T) {
	cfg := v41GroupedWoAConfig(t)
	gRows, gCols := v41GroupedWoAPublishedShape(cfg)
	if gRows*gCols != cfg.OLoraRank*(cfg.NumHeads*cfg.HeadDim) {
		t.Fatalf("grouped element count %d != flat element count %d", gRows*gCols, cfg.OLoraRank*(cfg.NumHeads*cfg.HeadDim))
	}
}

func TestV41GroupedWoAPublishedArtifactValues(t *testing.T) {
	groups, rank, heads, headDim := 8, 1024, 64, 512
	gRows := groups * rank
	gCols := (heads / groups) * headDim
	flatRows := rank
	flatCols := heads * headDim
	if gRows != 8192 || gCols != 4096 {
		t.Fatalf("published grouped wo_a = [%d %d], want [8192 4096]", gRows, gCols)
	}
	if flatRows != 1024 || flatCols != 32768 {
		t.Fatalf("published flat wo_a = [%d %d], want [1024 32768]", flatRows, flatCols)
	}
	if gRows*gCols != flatRows*flatCols {
		t.Fatalf("grouped %d elements != flat %d elements", gRows*gCols, flatRows*flatCols)
	}
}

func TestV41GroupedWoAInconsistentShapeFailsClosed(t *testing.T) {
	cfg := v41GroupedWoAConfig(t)
	gRows, gCols := v41GroupedWoAPublishedShape(cfg)
	cases := []struct {
		name       string
		rows, cols int
	}{
		{"rows_off_by_one", gRows - 1, gCols},
		{"cols_off_by_one", gRows, gCols - 1},
		{"zero_cols", gRows, 0},
		{"flat_rows_with_grouped_cols", cfg.OLoraRank, gCols},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := v41BuildGroupedWoAModel(cfg, tc.rows, tc.cols)
			err := m.v41ForwardAdmitted()
			if !errors.Is(err, ErrV41ForwardStage) {
				t.Fatalf("wo_a [%d %d] error = %v, want ErrV41ForwardStage", tc.rows, tc.cols, err)
			}
			if !strings.Contains(err.Error(), "attn.wo_a.weight") {
				t.Fatalf("wo_a [%d %d] error %q does not name the refused tensor", tc.rows, tc.cols, err.Error())
			}
		})
	}
}

func TestV41GroupedWoAAbsentStillRefusesByName(t *testing.T) {
	cfg := v41GroupedWoAConfig(t)
	m := v41BuildFullModel(cfg, v41KVLoraRank)
	delete(m.manifest, layerName(0, "attn.wo_a.weight"))
	err := m.v41ForwardAdmitted()
	if !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("absent wo_a error = %v, want ErrV41ForwardStage", err)
	}
	if !strings.Contains(err.Error(), "attn.wo_a.weight") {
		t.Fatalf("absent wo_a error %q does not name the missing tensor", err.Error())
	}
}
