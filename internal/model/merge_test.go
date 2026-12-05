package model

import (
	"context"
	"math"
	"path/filepath"
	"testing"
)

func TestMergeAlgorithms(t *testing.T) {
	base := []float32{1, 1, 1, 1}
	m1 := []float32{2, 1, 3, 1}
	m2 := []float32{1, 3, 2, 1}

	slerp, err := MergeTensors(MergeSLERP, nil, [][]float32{{1, 0}, {0, 1}}, MergeOptions{T: 0.5})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(slerp[0]-slerp[1])) > 1e-5 || math.Abs(float64(slerp[0]-math.Sqrt2/2)) > 1e-4 {
		t.Fatalf("unexpected slerp: %v", slerp)
	}

	ta, err := MergeTensors(MergeTaskArithmetic, base, [][]float32{m1, m2}, MergeOptions{Weights: []float64{0.5, 0.5}})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(ta[0]-1.5)) > 1e-5 || math.Abs(float64(ta[2]-2.5)) > 1e-5 {
		t.Fatalf("unexpected task arithmetic: %v", ta)
	}

	ties, err := MergeTensors(MergeTIES, base, [][]float32{m1, m2}, MergeOptions{Density: 0.5})
	if err != nil {
		t.Fatal(err)
	}
	if len(ties) != 4 {
		t.Fatalf("unexpected ties len")
	}

	dare1, err := MergeTensors(MergeDARE, base, [][]float32{m1, m2}, MergeOptions{Density: 0.5, Seed: 42})
	if err != nil {
		t.Fatal(err)
	}
	dare2, err := MergeTensors(MergeDARE, base, [][]float32{m1, m2}, MergeOptions{Density: 0.5, Seed: 42})
	if err != nil {
		t.Fatal(err)
	}
	for i := range dare1 {
		if dare1[i] != dare2[i] {
			t.Fatalf("dare not deterministic across same seed")
		}
	}
}

func TestMergeSafetensorsRoundTrip(t *testing.T) {
	dir := t.TempDir()
	basePath := filepath.Join(dir, "base.safetensors")
	m1Path := filepath.Join(dir, "m1.safetensors")
	m2Path := filepath.Join(dir, "m2.safetensors")
	outPath := filepath.Join(dir, "merged.safetensors")

	ctx := context.Background()
	_ = WriteSafetensors(ctx, basePath, []SafetensorsTensor{{Name: "w", Dtype: "F32", Shape: []int{2}, Data: encodeF32LE([]float32{0, 0})}}, SafetensorsWriteOptions{})
	_ = WriteSafetensors(ctx, m1Path, []SafetensorsTensor{{Name: "w", Dtype: "F32", Shape: []int{2}, Data: encodeF32LE([]float32{1, 0})}}, SafetensorsWriteOptions{})
	_ = WriteSafetensors(ctx, m2Path, []SafetensorsTensor{{Name: "w", Dtype: "F32", Shape: []int{2}, Data: encodeF32LE([]float32{0, 1})}}, SafetensorsWriteOptions{})

	report, err := MergeSafetensors(ctx, basePath, []string{m1Path, m2Path}, outPath, MergeOptions{
		Method: MergeSLERP,
		T:      0.5,
	})
	if err != nil {
		t.Fatal(err)
	}
	if report.MergedTensors != 1 || report.Method != "slerp" {
		t.Fatalf("unexpected report: %+v", report)
	}
}
