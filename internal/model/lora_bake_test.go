package model

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/quantprov"
)

func TestBakeLoRAIntoQ8AndSafetensors(t *testing.T) {
	w := make([]float32, 32*4)
	for i := range w {
		w[i] = float32(i%5) * 0.25
	}
	q := quantizeQ8(w, 4, 32)
	adapter := &LoRAAdapter{
		Adapter: "test",
		Target:  "blk.0.attn_q.weight",
		In:      32,
		Out:     4,
		Rank:    2,
		Alpha:   2,
		A:       make([]float32, 2*32),
		B:       make([]float32, 4*2),
	}
	for i := range adapter.A {
		adapter.A[i] = 0.5
	}
	for i := range adapter.B {
		adapter.B[i] = 0.5
	}
	if err := BakeLoRAIntoQ8(q, []*LoRAAdapter{adapter}); err != nil {
		t.Fatal(err)
	}
	deq := DequantizeQ8(q)
	if math.Abs(float64(deq[0]-w[0])) < 0.1 {
		t.Fatalf("expected quantized weight to change after bake")
	}

	dir := t.TempDir()
	basePath := filepath.Join(dir, "base.safetensors")
	outPath := filepath.Join(dir, "baked.safetensors")
	adapterDir := filepath.Join(dir, "adapter")
	if err := os.MkdirAll(adapterDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := WriteSafetensors(context.Background(), basePath, []SafetensorsTensor{
		{Name: "blk.0.attn_q.weight", Dtype: "F32", Shape: []int{4, 32}, Data: encodeF32LE(w)},
		{Name: "blk.0.norm.weight", Dtype: "F32", Shape: []int{4}, Data: encodeF32LE([]float32{1, 1, 1, 1})},
	}, SafetensorsWriteOptions{}); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(adapterDir, "adapter_config.json"), []byte(`{"r":2,"lora_alpha":2}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := WriteSafetensors(context.Background(), filepath.Join(adapterDir, "adapter_model.safetensors"), []SafetensorsTensor{
		{Name: "base_model.model.blk.0.attn_q.lora_A.weight", Dtype: "F32", Shape: []int{2, 32}, Data: encodeF32LE(adapter.A)},
		{Name: "base_model.model.blk.0.attn_q.lora_B.weight", Dtype: "F32", Shape: []int{4, 2}, Data: encodeF32LE(adapter.B)},
	}, SafetensorsWriteOptions{}); err != nil {
		t.Fatal(err)
	}

	report, err := BakeLoRASafetensors(context.Background(), basePath, adapterDir, outPath, &quantprov.Record{
		SourceModel:      "base",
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
	})
	if err != nil {
		t.Fatal(err)
	}
	if report.BakedTensors != 1 || report.PreservedTensors != 1 {
		t.Fatalf("unexpected report: %+v", report)
	}
	sf, err := openSafetensorsFile(outPath)
	if err != nil {
		t.Fatal(err)
	}
	defer sf.Close()
	var meta map[string]string
	if err := json.Unmarshal(sf.hdr["__metadata__"], &meta); err != nil {
		t.Fatal(err)
	}
	if _, ok := meta[quantprov.LineageMetadataKey]; !ok {
		t.Fatalf("missing lineage metadata")
	}
}
