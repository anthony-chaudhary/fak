package ggufload

import (
	"bytes"
	"encoding/binary"
	"errors"
	"testing"
)

func buildGGUFHeaderBytes(tensorCount, kvCount uint64) []byte {
	var buf bytes.Buffer
	buf.WriteString(Magic)
	_ = binary.Write(&buf, binary.LittleEndian, uint32(Version))
	_ = binary.Write(&buf, binary.LittleEndian, tensorCount)
	_ = binary.Write(&buf, binary.LittleEndian, kvCount)
	return buf.Bytes()
}

func TestHotPathNext100Bug6_UnboundedHeaderCounts(t *testing.T) {
	hdr := buildGGUFHeaderBytes(1<<60, 0)
	if _, err := ReadSize(bytes.NewReader(hdr), int64(len(hdr))); err == nil {
		t.Fatal("expected error for oversized tensorCount, got nil")
	}
	hdrKV := buildGGUFHeaderBytes(0, 1<<60)
	if _, err := ReadSize(bytes.NewReader(hdrKV), int64(len(hdrKV))); err == nil {
		t.Fatal("expected error for oversized kvCount, got nil")
	}
}

func TestHotPathNext100Bug7_DequantF32Overflow(t *testing.T) {
	orig := MaxEagerF32Bytes
	MaxEagerF32Bytes = 1024
	defer func() { MaxEagerF32Bytes = orig }()

	_, err := dequantF32IntoLimited(nil, TensorInfo{
		Name: "big",
		Type: TensorF32,
		Dims: []uint64{1<<62 + 1},
	}, nil, 0)
	var budgetErr *ErrEagerF32BudgetExceeded
	if !errors.As(err, &budgetErr) {
		t.Fatalf("expected ErrEagerF32BudgetExceeded, got %v", err)
	}
}

func TestHotPathNext100Bug8_TypeArrayVarWidthOOM(t *testing.T) {
	var buf bytes.Buffer
	buf.Write(buildGGUFHeaderBytes(0, 1))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(1))
	buf.WriteByte('k')
	_ = binary.Write(&buf, binary.LittleEndian, uint32(TypeArray))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(TypeString))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(1<<35))

	data := buf.Bytes()
	if _, err := ReadSize(bytes.NewReader(data), int64(len(data))); err == nil {
		t.Fatal("expected error for oversized TypeArray of TypeString, got nil")
	}
}
