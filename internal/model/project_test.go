package model

import (
	"context"
	"math"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/quantprov"
)

func TestOrthogonalizeAndAlphaEditNullSpace(t *testing.T) {
	w := []float32{3, 4, 1, 0}
	if err := OrthogonalizeDirection(w, 2, 2, []float32{1, 0}); err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(w[0])) > 1e-5 || math.Abs(float64(w[1]-4)) > 1e-5 || math.Abs(float64(w[2])) > 1e-5 {
		t.Fatalf("expected projection onto orthogonal complement: %v", w)
	}

	k0 := [][]float64{
		{1, 0},
		{0, 0},
		{0, 1},
	}
	p, err := AlphaEditNullSpaceProjection(k0, 1e-9)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 3; i++ {
		for c := 0; c < 2; c++ {
			var s float64
			for j := 0; j < 3; j++ {
				s += p[i][j] * k0[j][c]
			}
			if math.Abs(s) > 1e-6 {
				t.Fatalf("expected P*K0 ~ 0 at (%d,%d), got %v", i, c, s)
			}
		}
	}
	baseW := []float32{1, 2, 3}
	delta := []float32{5, 7, 9}
	if err := ApplyNullSpaceProjection(baseW, 1, 3, delta, p); err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(baseW[0]-1)) > 1e-4 || math.Abs(float64(baseW[1]-9)) > 1e-4 || math.Abs(float64(baseW[2]-3)) > 1e-4 {
		t.Fatalf("unexpected null-space projected update: %v", baseW)
	}
}

func TestProjectSafetensorsStockIsolation(t *testing.T) {
	dir := t.TempDir()
	inPath := filepath.Join(dir, "stock.safetensors")
	outPath := filepath.Join(dir, "projected.safetensors")
	ctx := context.Background()
	if err := WriteSafetensors(ctx, inPath, []SafetensorsTensor{
		{Name: "blk.0.attn_o.weight", Dtype: "F32", Shape: []int{2, 2}, Data: encodeF32LE([]float32{2, 3, 4, 5})},
	}, SafetensorsWriteOptions{}); err != nil {
		t.Fatal(err)
	}
	if _, err := ProjectSafetensors(ctx, inPath, inPath, ProjectOptions{Direction: []float32{1, 0}}); err == nil {
		t.Fatalf("expected stock-lane isolation error when overwriting input")
	}
	report, err := ProjectSafetensors(ctx, inPath, outPath, ProjectOptions{
		Direction: []float32{1, 0},
		Lineage: &quantprov.Record{
			SourceModel:      "stock",
			SourceRevision:   "main",
			SourceDigest:     "sha256:aaa",
			ArtifactDigest:   "sha256:bbb",
			Quantizer:        "fak",
			QuantizerVersion: "0.1.0",
			Format:           "safetensors",
			License:          "Apache-2.0",
			ConversionChain: []quantprov.ConversionStep{
				{Tool: "fak", ToolVersion: "0.1.0", InputDigest: "sha256:aaa", OutputDigest: "sha256:bbb"},
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if report.ProjectedTensors != 1 {
		t.Fatalf("unexpected report: %+v", report)
	}
}
