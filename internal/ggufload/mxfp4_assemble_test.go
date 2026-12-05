package ggufload

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/quantprov"
)

func TestAssembleMXFP4GGUF(t *testing.T) {
	dir := t.TempDir()
	stPath := filepath.Join(dir, "model.safetensors")
	outPath := filepath.Join(dir, "model-mxfp4.gguf")

	codes := make([]byte, 16)
	for i := range codes {
		codes[i] = byte(i) | (byte(15-i) << 4)
	}
	scales := []byte{127}
	norm := make([]byte, 16)
	binary.LittleEndian.PutUint32(norm[0:], 0x3f800000)

	hdr := map[string]any{
		"blk.0.ffn_down_exps.weight_blocks": map[string]any{
			"dtype":        "U8",
			"shape":        []int{1, 16},
			"data_offsets": []int{0, 16},
		},
		"blk.0.ffn_down_exps.weight_scales": map[string]any{
			"dtype":        "U8",
			"shape":        []int{1, 1},
			"data_offsets": []int{16, 17},
		},
		"blk.0.attn_norm.weight": map[string]any{
			"dtype":        "F32",
			"shape":        []int{4},
			"data_offsets": []int{17, 33},
		},
	}
	hdrJSON, err := json.Marshal(hdr)
	if err != nil {
		t.Fatal(err)
	}
	var fileBytes []byte
	fileBytes = binary.LittleEndian.AppendUint64(fileBytes, uint64(len(hdrJSON)))
	fileBytes = append(fileBytes, hdrJSON...)
	fileBytes = append(fileBytes, codes...)
	fileBytes = append(fileBytes, scales...)
	fileBytes = append(fileBytes, norm...)
	if err := os.WriteFile(stPath, fileBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	report, err := AssembleMXFP4GGUF(context.Background(), stPath, outPath, &quantprov.Record{
		SourceModel:      "mxfp4-test",
		SourceRevision:   "main",
		SourceDigest:     "sha256:111",
		ArtifactDigest:   "sha256:222",
		Quantizer:        "fak",
		QuantizerVersion: "0.1.0",
		Format:           "gguf",
		License:          "Apache-2.0",
		ConversionChain: []quantprov.ConversionStep{
			{Tool: "fak", ToolVersion: "0.1.0", InputDigest: "sha256:111", OutputDigest: "sha256:222"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if report.ConvertedTensors != 1 || report.PreservedTensors != 1 || report.Type != "mxfp4" {
		t.Fatalf("unexpected report: %+v", report)
	}
	ws, err := OpenWeights(outPath)
	if err != nil {
		t.Fatal(err)
	}
	defer ws.Close()
	if len(ws.File.Tensors) != 2 {
		t.Fatalf("got %d tensors, want 2", len(ws.File.Tensors))
	}
	if _, ok := ws.File.Metadata[quantprov.LineageMetadataKey]; !ok {
		t.Fatalf("missing lineage metadata")
	}
}
