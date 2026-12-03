package quantmatrix

import (
	"math"
	"testing"
)

func TestModelOptimizer7NVFP4ActHeadroomAnchoring(t *testing.T) {
	// 16 blocks of size 16 (256 elements).
	// Blocks 0..14 have max 2.0, block 15 has a single extreme outlier 1000.0.
	acts := make([]float64, 256)
	for i := range acts {
		acts[i] = 1.0
		if i%16 == 0 {
			acts[i] = 2.0
		}
	}
	acts[255] = 1000.0

	cfg := DefaultNVFP4ActHeadroomConfig()
	res, err := AnchorNVFP4ActHeadroom(acts, cfg)
	if err != nil {
		t.Fatalf("AnchorNVFP4ActHeadroom failed: %v", err)
	}
	if res.BlockCount != 16 {
		t.Fatalf("expected 16 blocks, got %d", res.BlockCount)
	}
	if math.Abs(res.AnchorAmax-2.0) > 1e-9 {
		t.Fatalf("expected anchor amax 2.0, got %v", res.AnchorAmax)
	}
	// Single outlier at index 255 pulls 99.99th percentile above rho*anchor (4.0).
	if res.GlobalScale <= 4.0 {
		t.Fatalf("expected upper percentile to lift global scale above 4.0, got %v", res.GlobalScale)
	}
	if res.OutlierGuarded {
		t.Fatalf("expected OutlierGuarded=false when upper > rho*anchor")
	}
}

func TestModelOptimizer7AnchorDominatesUniformBlocks(t *testing.T) {
	// Uniform blocks with max 5.0 and rho=2.0 -> rho*anchor = 10.0 > upper (5.0).
	acts := make([]float64, 64)
	for i := range acts {
		acts[i] = 5.0
	}
	cfg := DefaultNVFP4ActHeadroomConfig()
	res, err := AnchorNVFP4ActHeadroom(acts, cfg)
	if err != nil {
		t.Fatalf("AnchorNVFP4ActHeadroom failed: %v", err)
	}
	if math.Abs(res.GlobalScale-10.0) > 1e-9 {
		t.Fatalf("expected globalScale=10.0, got %v", res.GlobalScale)
	}
	if !res.OutlierGuarded {
		t.Fatalf("expected OutlierGuarded=true when rho*anchor >= upper")
	}
	for i, s := range res.BlockScales {
		if s <= 0 || s > cfg.BlockScaleMax {
			t.Fatalf("block scale[%d]=%v out of bounds (0, %v]", i, s, cfg.BlockScaleMax)
		}
	}
}

func TestModelOptimizer7ValidationErrors(t *testing.T) {
	cfg := DefaultNVFP4ActHeadroomConfig()
	if _, err := AnchorNVFP4ActHeadroom(nil, cfg); err == nil {
		t.Fatal("expected error for empty activations")
	}
	if _, err := AnchorNVFP4ActHeadroom([]float64{math.NaN()}, cfg); err == nil {
		t.Fatal("expected error for NaN activation")
	}
	badCfg := cfg
	badCfg.BlockSize = 0
	if _, err := AnchorNVFP4ActHeadroom([]float64{1.0}, badCfg); err == nil {
		t.Fatal("expected error for zero blockSize")
	}
	badCfg = cfg
	badCfg.Rho = -1
	if _, err := AnchorNVFP4ActHeadroom([]float64{1.0}, badCfg); err == nil {
		t.Fatal("expected error for negative rho")
	}
}
