package ggufload

import (
	"context"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/quantprov"
)

func TestIMatrixBinaryAndJSONRoundTrip(t *testing.T) {
	im := NewImportanceMatrix()
	if err := im.Accumulate("blk.0.attn_q.weight", []float32{1, 2, 3, 4}); err != nil {
		t.Fatal(err)
	}
	if err := im.Accumulate("blk.0.attn_q.weight", []float32{3, 0, 1, 2}); err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	binPath := filepath.Join(dir, "imatrix.dat")
	if err := SaveIMatrix(binPath, im); err != nil {
		t.Fatal(err)
	}
	loaded, err := LoadIMatrix(binPath)
	if err != nil {
		t.Fatal(err)
	}
	w := loaded.WeightsFor("blk.0.attn_q.weight", 4)
	if len(w) != 4 || math.Abs(float64(w[0]-5)) > 1e-5 || math.Abs(float64(w[1]-2)) > 1e-5 {
		t.Fatalf("unexpected weights: %v", w)
	}
	jsonPath := filepath.Join(dir, "imatrix.json")
	if err := SaveIMatrix(jsonPath, im); err != nil {
		t.Fatal(err)
	}
	loadedJSON, err := LoadIMatrix(jsonPath)
	if err != nil {
		t.Fatal(err)
	}
	wj := loadedJSON.WeightsFor("blk.0.attn_q.weight", 4)
	if len(wj) != 4 || math.Abs(float64(wj[2]-5)) > 1e-5 {
		t.Fatalf("unexpected json weights: %v", wj)
	}
}

func TestQ4KMMixedRecipeAndIMatrixConversion(t *testing.T) {
	dir := t.TempDir()
	inPath := filepath.Join(dir, "in.gguf")
	outPath := filepath.Join(dir, "out-q4km.gguf")
	writeTestF32GGUF(t, inPath, []string{"blk.0.attn_q.weight", "blk.0.attn_v.weight", "blk.0.ssm_out.weight"}, 256, 2)

	im := NewImportanceMatrix()
	row := make([]float32, 256)
	for i := range row {
		row[i] = float32(i%7 + 1)
	}
	if err := im.Accumulate("blk.0.attn_q.weight", row); err != nil {
		t.Fatal(err)
	}

	report, err := QuantizeGGUFWithRecipe(context.Background(), inPath, outPath, RecipeQuantizeOptions{
		Recipe:  "Q4_K_M",
		IMatrix: im,
		Lineage: &quantprov.Record{
			SourceModel:      "test-model",
			SourceRevision:   "main",
			SourceDigest:     "sha256:aaa",
			ArtifactDigest:   "sha256:bbb",
			Quantizer:        "fak",
			QuantizerVersion: "0.1.0",
			Format:           "gguf",
			License:          "Apache-2.0",
			ConversionChain: []quantprov.ConversionStep{
				{Tool: "fak", ToolVersion: "0.1.0", InputDigest: "sha256:aaa", OutputDigest: "sha256:bbb"},
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if report.ConvertedTensors != 3 || report.Type != "Q4_K_M" {
		t.Fatalf("unexpected report: %+v", report)
	}
	ws, err := OpenWeights(outPath)
	if err != nil {
		t.Fatal(err)
	}
	defer ws.Close()
	got := map[string]TensorType{}
	for _, ti := range ws.File.Tensors {
		got[ti.Name] = ti.Type
	}
	if got["blk.0.attn_q.weight"] != TensorQ4_K || got["blk.0.attn_v.weight"] != TensorQ6_K || got["blk.0.ssm_out.weight"] != TensorQ5_K {
		t.Fatalf("unexpected Q4_K_M tensor types: %+v", got)
	}
	if _, ok := ws.File.Metadata[quantprov.LineageMetadataKey]; !ok {
		t.Fatalf("missing lineage metadata")
	}
}

func writeTestF32GGUF(t *testing.T, path string, names []string, cols, rows int) {
	t.Helper()
	var hdr []byte
	hdr = append(hdr, 'G', 'G', 'U', 'F')
	hdr = binary.LittleEndian.AppendUint32(hdr, 3)
	hdr = binary.LittleEndian.AppendUint64(hdr, uint64(len(names)))
	hdr = binary.LittleEndian.AppendUint64(hdr, 0)
	var offset uint64
	rowBytes := uint64(cols * rows * 4)
	for _, name := range names {
		hdr = binary.LittleEndian.AppendUint64(hdr, uint64(len(name)))
		hdr = append(hdr, name...)
		hdr = binary.LittleEndian.AppendUint32(hdr, 2)
		hdr = binary.LittleEndian.AppendUint64(hdr, uint64(cols))
		hdr = binary.LittleEndian.AppendUint64(hdr, uint64(rows))
		hdr = binary.LittleEndian.AppendUint32(hdr, uint32(TensorF32))
		hdr = binary.LittleEndian.AppendUint64(hdr, offset)
		offset += rowBytes
	}
	for len(hdr)%32 != 0 {
		hdr = append(hdr, 0)
	}
	payload := make([]byte, int(offset))
	for i := 0; i < len(payload)/4; i++ {
		binary.LittleEndian.PutUint32(payload[i*4:], math.Float32bits(float32(i%13-6)*0.1))
	}
	if err := os.WriteFile(path, append(hdr, payload...), 0o644); err != nil {
		t.Fatal(err)
	}
}
