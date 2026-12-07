package ggufload

import (
	"encoding/binary"
	"testing"
)

// Type id 42 is group-128 in PrismML GGUFs and group-64 in upstream ggml (Ora
// Inkling-2-Mini). The directory extents decide, and the last tensor follows the file.
func TestRetypeQ2_0Group64FromExtents(t *testing.T) {
	const align = 32
	// One Ora ffn_down_exps expert stack: 1152 x 2304 x 128 (95551488 bytes at g64).
	ora := []uint64{1152, 2304, 128}
	elems := uint64(1152 * 2304 * 128)
	g64, g128 := elems/64*blockQ2_0G64Bytes, elems/128*blockQ2_0Bytes
	ts := []TensorInfo{
		{Name: "a", Dims: ora, Type: TensorQ2_0, Offset: 0},
		{Name: "b", Dims: []uint64{4096}, Type: TensorF32, Offset: g64},
		{Name: "c", Dims: ora, Type: TensorQ2_0, Offset: g64 + 4096*4},
	}
	retypeQ2_0Group64(ts, 0, align)
	if ts[0].Type != TensorQ2_0G64 || ts[2].Type != TensorQ2_0G64 || ts[1].Type != TensorF32 {
		t.Fatalf("ora types = %s %s %s", ts[0].Type, ts[1].Type, ts[2].Type)
	}

	bonsai := []TensorInfo{
		{Name: "a", Dims: ora, Type: TensorQ2_0, Offset: 0},
		{Name: "b", Dims: ora, Type: TensorQ2_0, Offset: g128},
	}
	retypeQ2_0Group64(bonsai, int64(2*g128), align)
	if bonsai[0].Type != TensorQ2_0 || bonsai[1].Type != TensorQ2_0 {
		t.Fatalf("bonsai types = %s %s", bonsai[0].Type, bonsai[1].Type)
	}

	// A lone tensor with no blob size stays group-128 (the existing default).
	lone := []TensorInfo{{Name: "a", Dims: ora, Type: TensorQ2_0}}
	retypeQ2_0Group64(lone, 0, align)
	if lone[0].Type != TensorQ2_0 {
		t.Fatalf("lone = %s", lone[0].Type)
	}
	// With the blob size, the same tensor is decided by its extent.
	retypeQ2_0Group64(lone, int64(g64), align)
	if lone[0].Type != TensorQ2_0G64 {
		t.Fatalf("lone with blob = %s", lone[0].Type)
	}
	if ggufWireType(TensorQ2_0G64) != TensorQ2_0 || ggufWireType(TensorQ8_0) != TensorQ8_0 {
		t.Fatal("ggufWireType must map Q2_0_G64 back to 42")
	}
}

// Upstream ggml Q2_0 block: f16 d then 16 LSB-first 2-bit codes, y = (code-1)*d.
func TestQ2_0G64DequantAndSplit(t *testing.T) {
	raw := make([]byte, 2*blockQ2_0G64Bytes)
	binary.LittleEndian.PutUint16(raw[0:2], 0x3800) // 0.5
	binary.LittleEndian.PutUint16(raw[blockQ2_0G64Bytes:], 0x4000)
	for i := 0; i < 16; i++ {
		raw[2+i] = 0xe4 // codes 0,1,2,3
		raw[blockQ2_0G64Bytes+2+i] = byte(i)
	}
	out := make([]float32, 128)
	if err := inkling2DequantRow(TensorQ2_0G64, raw, out); err != nil {
		t.Fatalf("dequant: %v", err)
	}
	for j := 0; j < 64; j++ {
		if want := float32(j%4-1) * 0.5; out[j] != want {
			t.Fatalf("out[%d] = %v, want %v", j, out[j], want)
		}
	}
	for j := 64; j < 128; j++ {
		code := (raw[blockQ2_0G64Bytes+2+(j-64)/4] >> (2 * uint(j%4))) & 3
		if want := float32(int(code)-1) * 2; out[j] != want {
			t.Fatalf("out[%d] = %v, want %v", j, out[j], want)
		}
	}
	codes, scales, blk, err := inkling2Q2_0Split(TensorQ2_0G64, raw, 1, 128)
	if err != nil || blk != 64 || len(codes) != 32 || len(scales) != 2 || scales[0] != 0.5 || scales[1] != 2 { //boundarylint:ignore CHANGE_DETECTOR_TEST Q2_0 block width (g64) is the format definition
		t.Fatalf("split: blk=%d codes=%d scales=%v err=%v", blk, len(codes), scales, err)
	}
	for i := 0; i < 16; i++ {
		if codes[i] != 0xe4 || codes[16+i] != byte(i) {
			t.Fatalf("code byte %d = %#x / %#x", i, codes[i], codes[16+i])
		}
	}
	if !inkling2HostType(TensorQ2_0G64) {
		t.Fatal("inkling2 loader must accept Q2_0_G64")
	}
}
