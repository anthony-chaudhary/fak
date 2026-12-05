package ggufload

import (
	"bytes"
	"context"
	"encoding/binary"
	"io"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/quantprov"
)

func buildMixedGGUFFixture(t *testing.T, extraLineage string) []byte {
	t.Helper()
	var buf bytes.Buffer
	write := func(v any) { _ = binary.Write(&buf, binary.LittleEndian, v) }
	str := func(s string) { write(uint64(len(s))); buf.WriteString(s) }

	kvCount := uint64(2)
	if extraLineage != "" {
		kvCount++
	}
	buf.WriteString(Magic)
	write(uint32(Version))
	write(uint64(3))
	write(kvCount)

	str("general.architecture")
	write(uint32(TypeString))
	str("llama")

	str("general.alignment")
	write(uint32(TypeUint32))
	write(uint32(32))

	if extraLineage != "" {
		str(quantprov.LineageMetadataKey)
		write(uint32(TypeString))
		str(extraLineage)
	}

	f32Bytes := uint64(256 * 2 * 4)
	f16Bytes := uint64(8 * 2)
	q8Bytes := uint64(34)

	off0 := uint64(0)
	off1 := alignOffset(off0+f32Bytes, 32)
	off2 := alignOffset(off1+f16Bytes, 32)

	writeTensor := func(name string, dims []uint64, typ TensorType, off uint64) {
		str(name)
		write(uint32(len(dims)))
		for _, d := range dims {
			write(d)
		}
		write(uint32(typ))
		write(off)
	}
	writeTensor("blk.0.attn_q.weight", []uint64{256, 2}, TensorF32, off0)
	writeTensor("blk.0.attn_norm.weight", []uint64{8}, TensorF16, off1)
	writeTensor("blk.0.ffn_gate.weight", []uint64{32}, TensorQ8_0, off2)

	pad := int(alignOffset(uint64(buf.Len()), 32)) - buf.Len()
	buf.Write(make([]byte, pad))
	dataBase := buf.Len()

	for i := 0; i < 256*2; i++ {
		write(math.Float32bits(float32(i%17) * 0.125))
	}
	buf.Write(make([]byte, int(off1)-(buf.Len()-dataBase)))
	for i := 0; i < 8; i++ {
		write(uint16(0x3c00 + i))
	}
	buf.Write(make([]byte, int(off2)-(buf.Len()-dataBase)))
	q8Block := make([]byte, q8Bytes)
	q8Block[0] = 0x00
	q8Block[1] = 0x3c
	for i := 2; i < len(q8Block); i++ {
		q8Block[i] = byte(i)
	}
	buf.Write(q8Block)
	return buf.Bytes()
}

func testLineageRecord() quantprov.Record {
	return quantprov.Record{
		SourceModel:         "org/model",
		SourceRevision:      "main",
		SourceDigest:        "sha256:111",
		ArtifactDigest:      "sha256:222",
		Quantizer:           "fak-edit",
		QuantizerVersion:    "0.1.0",
		CalibrationIdentity: "none",
		Format:              "gguf",
		Parameters:          map[string]string{"mode": "passthrough"},
		License:             "Apache-2.0",
		ConversionChain: []quantprov.ConversionStep{
			{
				Tool:         "fak-edit",
				ToolVersion:  "0.1.0",
				InputDigest:  "sha256:111",
				OutputDigest: "sha256:222",
			},
		},
	}
}

func TestRewriteGGUFMixedPassthroughAndLineage(t *testing.T) {
	dir := t.TempDir()
	input := filepath.Join(dir, "in.gguf")
	output := filepath.Join(dir, "out.gguf")
	updated := filepath.Join(dir, "out2.gguf")

	raw := buildMixedGGUFFixture(t, `{"schema":"quantprov/v1","source_model":"old"}`)
	if err := os.WriteFile(input, raw, 0600); err != nil {
		t.Fatal(err)
	}

	rec := testLineageRecord()
	report, err := RewriteGGUF(t.Context(), input, output, RewriteOptions{
		Lineage: &rec,
	})
	if err != nil {
		t.Fatalf("RewriteGGUF: %v", err)
	}
	if report.ConvertedTensors != 0 || report.PreservedTensors != 3 || report.Type != "passthrough" {
		t.Fatalf("unexpected report: %+v", report)
	}

	ws, err := OpenWeights(output)
	if err != nil {
		t.Fatalf("OpenWeights: %v", err)
	}
	defer ws.Close()

	val, ok := ws.File.Metadata[quantprov.LineageMetadataKey]
	if !ok || val.Type != TypeString {
		t.Fatalf("missing lineage metadata: %#v", ws.File.Metadata)
	}
	lineageStr, _ := val.Value.(string)
	support := quantprov.Support{
		Quantizers: map[string][]string{"fak-edit": {"0.1.0"}},
		Formats:    []string{"gguf"},
	}
	res, err := quantprov.ParseAndVerify([]byte(lineageStr), support)
	if err != nil {
		t.Fatalf("ParseAndVerify: %v", err)
	}
	if res.Confidence != quantprov.ConfidenceConfirmed || res.Reason != quantprov.ReasonConfirmed {
		t.Fatalf("got %s/%s (%s), want confirmed", res.Confidence, res.Reason, res.Detail)
	}

	srcWS, err := OpenWeights(input)
	if err != nil {
		t.Fatal(err)
	}
	defer srcWS.Close()
	for _, name := range []string{"blk.0.attn_q.weight", "blk.0.attn_norm.weight", "blk.0.ffn_gate.weight"} {
		wantB, _, err := srcWS.TensorBytes(name)
		if err != nil {
			t.Fatal(err)
		}
		gotB, _, err := ws.TensorBytes(name)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(wantB, gotB) {
			t.Fatalf("tensor %s bytes altered", name)
		}
	}

	if _, err := RewriteGGUF(t.Context(), input, output, RewriteOptions{Lineage: &rec}); err == nil {
		t.Fatal("expected no-overwrite error")
	}

	target := TensorQ4_K
	report2, err := RewriteGGUF(t.Context(), output, updated, RewriteOptions{
		Target:  &target,
		Lineage: &rec,
	})
	if err != nil {
		t.Fatalf("RewriteGGUF selective target: %v", err)
	}
	if report2.ConvertedTensors != 1 || report2.PreservedTensors != 2 {
		t.Fatalf("unexpected mixed-target report: %+v", report2)
	}
}

func TestRewriteGGUFStreamTensorCallback(t *testing.T) {
	dir := t.TempDir()
	input := filepath.Join(dir, "in.gguf")
	output := filepath.Join(dir, "out.gguf")
	raw := buildMixedGGUFFixture(t, "")
	if err := os.WriteFile(input, raw, 0600); err != nil {
		t.Fatal(err)
	}

	rec := testLineageRecord()
	report, err := RewriteGGUF(t.Context(), input, output, RewriteOptions{
		Lineage: &rec,
		PlanTensor: func(info TensorInfo) (TensorRewritePlan, error) {
			if info.Name == "blk.0.attn_q.weight" {
				return TensorRewritePlan{Type: TensorF16, Convert: true}, nil
			}
			return TensorRewritePlan{Convert: false}, nil
		},
		StreamTensor: func(ctx context.Context, info TensorInfo, dstType TensorType, r io.Reader, w io.Writer) error {
			if dstType != TensorF16 {
				t.Fatalf("unexpected dstType %v", dstType)
			}
			var buf [4]byte
			var f16 [2]byte
			for {
				_, err := io.ReadFull(r, buf[:])
				if err == io.EOF {
					return nil
				}
				if err != nil {
					return err
				}
				binary.LittleEndian.PutUint16(f16[:], 0x3c00)
				if _, err := w.Write(f16[:]); err != nil {
					return err
				}
			}
		},
	})
	if err != nil {
		t.Fatalf("RewriteGGUF callback: %v", err)
	}
	if report.ConvertedTensors != 1 || report.PreservedTensors != 2 || report.Type != "mixed" {
		t.Fatalf("unexpected callback report: %+v", report)
	}

	ws, err := OpenWeights(output)
	if err != nil {
		t.Fatalf("OpenWeights: %v", err)
	}
	defer ws.Close()
	if ws.File.Tensors[0].Type != TensorF16 {
		t.Fatalf("expected F16, got %v", ws.File.Tensors[0].Type)
	}
	if ws.File.Tensors[1].Type != TensorF16 || ws.File.Tensors[2].Type != TensorQ8_0 {
		t.Fatalf("preserved types changed: %v %v", ws.File.Tensors[1].Type, ws.File.Tensors[2].Type)
	}
}
