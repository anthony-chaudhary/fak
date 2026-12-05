package model

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/quantprov"
)

func stF32Bytes(vals ...float32) []byte {
	b := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(v))
	}
	return b
}

func testSafetensorsLineage() quantprov.Record {
	return quantprov.Record{
		SourceModel:         "org/st-model",
		SourceRevision:      "main",
		SourceDigest:        "sha256:src",
		ArtifactDigest:      "sha256:dst",
		Quantizer:           "fak-edit",
		QuantizerVersion:    "0.1.0",
		CalibrationIdentity: "none",
		Format:              "safetensors",
		Parameters:          map[string]string{"dtype": "F32"},
		License:             "Apache-2.0",
		ConversionChain: []quantprov.ConversionStep{
			{
				Tool:         "fak-edit",
				ToolVersion:  "0.1.0",
				InputDigest:  "sha256:src",
				OutputDigest: "sha256:dst",
			},
		},
	}
}

func TestWriteSafetensorsRoundTripAndLineage(t *testing.T) {
	dir := t.TempDir()
	out := filepath.Join(dir, "model.safetensors")

	w0 := stF32Bytes(1.0, 2.0, 3.0, 4.0)
	w1 := stF32Bytes(-0.5, 0.25)
	rec := testSafetensorsLineage()

	err := WriteSafetensors(t.Context(), out, []SafetensorsTensor{
		{Name: "a.weight", Dtype: "F32", Shape: []int{2, 2}, Data: w0},
		{Name: "b.bias", Dtype: "F32", Shape: []int{2}, Reader: bytes.NewReader(w1), Size: int64(len(w1))},
	}, SafetensorsWriteOptions{
		Metadata: map[string]string{"format": "pt"},
		Lineage:  &rec,
	})
	if err != nil {
		t.Fatalf("WriteSafetensors: %v", err)
	}

	sf, err := openSafetensorsFileReadAt(out)
	if err != nil {
		t.Fatalf("openSafetensorsFileReadAt: %v", err)
	}
	defer sf.Close()

	var meta map[string]string
	if err := json.Unmarshal(sf.hdr["__metadata__"], &meta); err != nil {
		t.Fatalf("unmarshal __metadata__: %v", err)
	}
	if meta["format"] != "pt" {
		t.Fatalf("missing format metadata: %#v", meta)
	}
	support := quantprov.Support{
		Quantizers: map[string][]string{"fak-edit": {"0.1.0"}},
		Formats:    []string{"safetensors"},
	}
	res, err := quantprov.ParseAndVerify([]byte(meta[quantprov.LineageMetadataKey]), support)
	if err != nil {
		t.Fatalf("ParseAndVerify: %v", err)
	}
	if res.Confidence != quantprov.ConfidenceConfirmed || res.Reason != quantprov.ReasonConfirmed {
		t.Fatalf("got %s/%s (%s), want confirmed", res.Confidence, res.Reason, res.Detail)
	}

	var e0, e1 stEntry
	if err := json.Unmarshal(sf.hdr["a.weight"], &e0); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(sf.hdr["b.bias"], &e1); err != nil {
		t.Fatal(err)
	}
	got0, err := sf.tensorBytes(e0)
	if err != nil || !bytes.Equal(got0, w0) {
		t.Fatalf("a.weight mismatch: err=%v got=%v want=%v", err, got0, w0)
	}
	got1, err := sf.tensorBytes(e1)
	if err != nil || !bytes.Equal(got1, w1) {
		t.Fatalf("b.bias mismatch: err=%v got=%v want=%v", err, got1, w1)
	}
}

func TestWriteShardedSafetensorsRoundTrip(t *testing.T) {
	dir := t.TempDir()
	rec := testSafetensorsLineage()

	t0 := stF32Bytes(1, 2, 3, 4)
	t1 := stF32Bytes(5, 6, 7, 8)
	t2 := stF32Bytes(9, 10)

	idx, err := WriteShardedSafetensors(t.Context(), dir, []SafetensorsTensor{
		{Name: "layer.0.weight", Dtype: "F32", Shape: []int{2, 2}, Data: t0},
		{Name: "layer.1.weight", Dtype: "F32", Shape: []int{2, 2}, Data: t1},
		{Name: "layer.2.bias", Dtype: "F32", Shape: []int{2}, Data: t2},
	}, 24, SafetensorsWriteOptions{Lineage: &rec})
	if err != nil {
		t.Fatalf("WriteShardedSafetensors: %v", err)
	}
	if len(idx.WeightMap) != 3 {
		t.Fatalf("unexpected weight_map size: %d", len(idx.WeightMap))
	}

	shards, weightMap, err := safetensorsIndexShards(filepath.Join(dir, "model.safetensors.index.json"))
	if err != nil {
		t.Fatalf("safetensorsIndexShards: %v", err)
	}
	if len(shards) != 2 {
		t.Fatalf("expected 2 shards, got %d (%v)", len(shards), shards)
	}
	wantData := map[string][]byte{
		"layer.0.weight": t0,
		"layer.1.weight": t1,
		"layer.2.bias":   t2,
	}
	for name, want := range wantData {
		shardPath := filepath.Join(dir, weightMap[name])
		sf, err := openSafetensorsFileReadAt(shardPath)
		if err != nil {
			t.Fatalf("open shard %s: %v", shardPath, err)
		}
		var e stEntry
		if err := json.Unmarshal(sf.hdr[name], &e); err != nil {
			sf.Close()
			t.Fatal(err)
		}
		got, err := sf.tensorBytes(e)
		sf.Close()
		if err != nil || !bytes.Equal(got, want) {
			t.Fatalf("tensor %s mismatch: err=%v", name, err)
		}
	}
}
