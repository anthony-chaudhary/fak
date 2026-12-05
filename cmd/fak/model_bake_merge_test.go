package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
)

func TestModelBakeAndMergeCLI(t *testing.T) {
	dir := t.TempDir()
	ctx := context.Background()
	f32Bytes := func(vals []float32) []byte {
		b := make([]byte, len(vals)*4)
		for i, v := range vals {
			binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(v))
		}
		return b
	}
	basePath := filepath.Join(dir, "base.safetensors")
	m1Path := filepath.Join(dir, "m1.safetensors")
	m2Path := filepath.Join(dir, "m2.safetensors")
	mergedPath := filepath.Join(dir, "merged.safetensors")
	bakedPath := filepath.Join(dir, "baked.safetensors")
	adapterDir := filepath.Join(dir, "adapter")
	_ = os.MkdirAll(adapterDir, 0o755)
	_ = model.WriteSafetensors(ctx, basePath, []model.SafetensorsTensor{{Name: "w.weight", Dtype: "F32", Shape: []int{2, 2}, Data: f32Bytes([]float32{1, 0, 0, 1})}}, model.SafetensorsWriteOptions{})
	_ = model.WriteSafetensors(ctx, m1Path, []model.SafetensorsTensor{{Name: "w.weight", Dtype: "F32", Shape: []int{2, 2}, Data: f32Bytes([]float32{2, 0, 0, 1})}}, model.SafetensorsWriteOptions{})
	_ = model.WriteSafetensors(ctx, m2Path, []model.SafetensorsTensor{{Name: "w.weight", Dtype: "F32", Shape: []int{2, 2}, Data: f32Bytes([]float32{1, 2, 0, 1})}}, model.SafetensorsWriteOptions{})
	_ = os.WriteFile(filepath.Join(adapterDir, "adapter_config.json"), []byte(`{"r":1,"lora_alpha":1}`), 0o644)
	_ = model.WriteSafetensors(ctx, filepath.Join(adapterDir, "adapter_model.safetensors"), []model.SafetensorsTensor{
		{Name: "base_model.model.w.lora_A.weight", Dtype: "F32", Shape: []int{1, 2}, Data: f32Bytes([]float32{1, 1})},
		{Name: "base_model.model.w.lora_B.weight", Dtype: "F32", Shape: []int{2, 1}, Data: f32Bytes([]float32{1, 1})},
	}, model.SafetensorsWriteOptions{})

	var out, errBuf bytes.Buffer
	if code := runModelBake(&out, &errBuf, []string{"--base", basePath, "--adapter", adapterDir, "--output", bakedPath}); code != 0 {
		t.Fatalf("runModelBake failed (%d): %s", code, errBuf.String())
	}
	out.Reset()
	if code := runModelMerge(&out, &errBuf, []string{"--method", "slerp", "--models", m1Path + "," + m2Path, "--output", mergedPath}); code != 0 {
		t.Fatalf("runModelMerge failed (%d): %s", code, errBuf.String())
	}
}
