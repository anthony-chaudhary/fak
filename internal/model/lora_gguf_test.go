package model

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
)

type testGGUFTensor struct {
	name  string
	dims  []uint64
	dtype uint32
	raw   []byte
}

func writeTestGGUFString(buf *bytes.Buffer, s string) {
	_ = binary.Write(buf, binary.LittleEndian, uint64(len(s)))
	_, _ = buf.WriteString(s)
}

func buildSyntheticLoRAGGUF(t *testing.T, version uint32, alpha float32, tensors []testGGUFTensor) []byte {
	t.Helper()
	var buf bytes.Buffer
	_ = binary.Write(&buf, binary.LittleEndian, uint32(ggufMagicLE))
	_ = binary.Write(&buf, binary.LittleEndian, version)
	_ = binary.Write(&buf, binary.LittleEndian, uint64(len(tensors)))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(3)) // general.type, adapter.type, adapter.lora.alpha

	writeTestGGUFString(&buf, "general.type")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(ggufMetaTypeString))
	writeTestGGUFString(&buf, "adapter")

	writeTestGGUFString(&buf, "adapter.type")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(ggufMetaTypeString))
	writeTestGGUFString(&buf, "lora")

	writeTestGGUFString(&buf, "adapter.lora.alpha")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(ggufMetaTypeFloat32))
	_ = binary.Write(&buf, binary.LittleEndian, alpha)

	var offset uint64
	for _, ts := range tensors {
		writeTestGGUFString(&buf, ts.name)
		_ = binary.Write(&buf, binary.LittleEndian, uint32(len(ts.dims)))
		_ = binary.Write(&buf, binary.LittleEndian, ts.dims)
		_ = binary.Write(&buf, binary.LittleEndian, ts.dtype)
		_ = binary.Write(&buf, binary.LittleEndian, offset)
		offset += uint64(len(ts.raw))
	}

	for buf.Len()%ggufDefaultAlign != 0 {
		_ = buf.WriteByte(0)
	}
	for _, ts := range tensors {
		_, _ = buf.Write(ts.raw)
	}
	return buf.Bytes()
}

func encodeF32Bytes(vals []float32) []byte {
	out := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
	}
	return out
}

func encodeBF16Bytes(vals []float32) []byte {
	out := make([]byte, len(vals)*2)
	for i, v := range vals {
		binary.LittleEndian.PutUint16(out[i*2:], uint16(math.Float32bits(v)>>16))
	}
	return out
}

func encodeF16Bytes(vals []float32) []byte {
	out := make([]byte, len(vals)*2)
	for i, v := range vals {
		bits := math.Float32bits(v)
		sign := uint16((bits >> 16) & 0x8000)
		exp := int((bits>>23)&0xff) - 127 + 15
		mant := uint16((bits >> 13) & 0x03ff)
		var h uint16
		switch {
		case v == 0:
			h = sign
		case exp <= 0:
			h = sign
		case exp >= 31:
			h = sign | 0x7c00
		default:
			h = sign | uint16(exp<<10) | mant
		}
		binary.LittleEndian.PutUint16(out[i*2:], h)
	}
	return out
}

func TestLoadLoRAGGUF_F32F16BF16(t *testing.T) {
	t.Parallel()

	aVals := []float32{
		1.0, -0.5, 0.25, 2.0,
		-1.0, 0.5, 1.5, -0.25,
	} // [rank=2, in=4]
	bVals := []float32{
		0.5, -1.0,
		1.0, 0.25,
		-0.5, 0.75,
	} // [out=3, rank=2]

	for _, tc := range []struct {
		name  string
		dtype uint32
		enc   func([]float32) []byte
		tol   float64
	}{
		{"f32", ggufTensorTypeF32, encodeF32Bytes, 1e-6},
		{"f16", ggufTensorTypeF16, encodeF16Bytes, 1e-3},
		{"bf16", ggufTensorTypeBF16, encodeBF16Bytes, 1e-2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			raw := buildSyntheticLoRAGGUF(t, 3, 4.0, []testGGUFTensor{
				{name: "blk.0.attn_q.lora_a", dims: []uint64{4, 2}, dtype: tc.dtype, raw: tc.enc(aVals)},
				{name: "blk.0.attn_q.lora_b", dims: []uint64{2, 3}, dtype: tc.dtype, raw: tc.enc(bVals)},
			})
			path := filepath.Join(t.TempDir(), "adapter-"+tc.name+".gguf")
			if err := os.WriteFile(path, raw, 0o600); err != nil {
				t.Fatal(err)
			}
			set, err := LoadLoRAGGUF(path)
			if err != nil {
				t.Fatalf("LoadLoRAGGUF: %v", err)
			}
			ref := &LoRAAdapter{
				Adapter: "ref",
				Target:  "blk.0.attn_q.weight",
				In:      4,
				Out:     3,
				Rank:    2,
				Alpha:   4.0,
				A:       aVals,
				B:       bVals,
			}
			x := []float32{1.0, 2.0, -1.0, 0.5}
			got := set.Delta("blk.0.attn_q.weight", x)
			want := ref.Delta(x)
			if len(got) != len(want) {
				t.Fatalf("len(got)=%d, want %d", len(got), len(want))
			}
			for i := range want {
				if math.Abs(float64(got[i]-want[i])) > tc.tol {
					t.Fatalf("idx %d: got=%v want=%v (tol=%v)", i, got[i], want[i], tc.tol)
				}
			}
		})
	}
}

func TestParseLoRAGGUFRefusesMalformed(t *testing.T) {
	t.Parallel()

	if _, err := ParseLoRAGGUF(bytes.NewReader([]byte("NOPE\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00")), "bad"); err == nil {
		t.Fatal("expected error for bad magic")
	}

	missingB := buildSyntheticLoRAGGUF(t, 3, 2.0, []testGGUFTensor{
		{name: "blk.0.attn_q.lora_a", dims: []uint64{4, 2}, dtype: ggufTensorTypeF32, raw: encodeF32Bytes(make([]float32, 8))},
	})
	if _, err := ParseLoRAGGUF(bytes.NewReader(missingB), "missing-b"); err == nil {
		t.Fatal("expected error for missing lora_b")
	}

	rankMismatch := buildSyntheticLoRAGGUF(t, 3, 2.0, []testGGUFTensor{
		{name: "blk.0.attn_q.lora_a", dims: []uint64{4, 2}, dtype: ggufTensorTypeF32, raw: encodeF32Bytes(make([]float32, 8))},
		{name: "blk.0.attn_q.lora_b", dims: []uint64{3, 3}, dtype: ggufTensorTypeF32, raw: encodeF32Bytes(make([]float32, 9))},
	})
	if _, err := ParseLoRAGGUF(bytes.NewReader(rankMismatch), "rank-mismatch"); err == nil {
		t.Fatal("expected error for rank mismatch")
	}
}
