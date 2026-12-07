// Copyright 2026 The fak Authors
// SPDX-License-Identifier: Apache-2.0

package ggufload

import (
	"encoding/binary"
	"errors"
	"math"
	"testing"
)

// The host reference must decode the new inkling2 expert encodings to the same
// pinned llama.cpp values the general dequant path is held to (gguf_iq12_q2xl_test.go
// for IQ2_XXS and IQ1_M; gguf_q2_0_test.go for Q2_0).
func TestInkling2HostDequantNewExpertTypes(t *testing.T) {
	iq := []struct {
		name   string
		typ    TensorType
		raw    []byte
		digest string
		checks map[int]uint32
	}{
		{
			name:   "IQ2_XXS",
			typ:    TensorIQ2_XXS,
			raw:    iq2XXSReferenceBlock(),
			digest: "bf2e376e329dccbeb25ea7f802bb95b06bde2539c8db5b3e75ce20b370e73fa1",
			checks: map[int]uint32{0: 0xbf800000, 32: 0x41810000, 191: 0xc2098000, 255: 0xc2a14000},
		},
		{
			name:   "IQ1_M",
			typ:    TensorIQ1_M,
			raw:    iq1MReferenceBlock(),
			digest: "7d6b0472f61c9d9e7d49ab8c97494e07a12ba2a795735953fd4cd62bd9b67988",
			checks: map[int]uint32{0: 0x3ec00000, 32: 0xc1460000, 128: 0x41460000, 255: 0x411a0000},
		},
	}
	for _, tc := range iq {
		t.Run(tc.name, func(t *testing.T) {
			out := make([]float32, qkK)
			if err := inkling2DequantRow(tc.typ, tc.raw, out); err != nil {
				t.Fatalf("inkling2DequantRow: %v", err)
			}
			if digest := f32BitsDigest(out); digest != tc.digest {
				t.Fatalf("f32 digest = %s, want pinned llama.cpp digest %s", digest, tc.digest)
			}
			for index, want := range tc.checks {
				if bits := math.Float32bits(out[index]); bits != want {
					t.Fatalf("out[%d] bits = %#08x, want %#08x", index, bits, want)
				}
			}
		})
	}
}

// Q2_0 golden block (gguf_q2_0_test.go): scale 0.5, codes 00,01,10,11 repeated
// decode to -0.5, 0, 0.5, 1.
func TestInkling2HostDequantQ2_0GoldenBlock(t *testing.T) {
	raw := make([]byte, blockQ2_0Bytes)
	binary.LittleEndian.PutUint16(raw[:2], 0x3800)
	for i := 0; i < 32; i++ {
		raw[2+i] = 0xe4
	}
	out := make([]float32, 128)
	if err := inkling2DequantRow(TensorQ2_0, raw, out); err != nil {
		t.Fatalf("inkling2DequantRow Q2_0: %v", err)
	}
	want := []float32{-0.5, 0, 0.5, 1}
	for i, v := range out {
		if math.Abs(float64(v-want[i%len(want)])) > 1e-6 {
			t.Fatalf("out[%d] = %g, want %g", i, v, want[i%len(want)])
		}
	}
}

// The device repack must keep every code bit in place and pair each 128-weight
// block with its own f16 scale.
func TestInkling2Q2_0SplitRepack(t *testing.T) {
	raw := make([]byte, 2*blockQ2_0Bytes)
	binary.LittleEndian.PutUint16(raw[0:2], 0x3800)
	binary.LittleEndian.PutUint16(raw[blockQ2_0Bytes:blockQ2_0Bytes+2], 0x4000)
	for i := 0; i < 32; i++ {
		raw[2+i] = byte(i)
		raw[blockQ2_0Bytes+2+i] = byte(255 - i)
	}
	codes, scales, blk, err := inkling2Q2_0Split(TensorQ2_0, raw, 1, 256)
	if err != nil {
		t.Fatalf("inkling2Q2_0Split: %v", err)
	}
	if blk != 128 || len(codes) != 64 || len(scales) != 2 || scales[0] != 0.5 || scales[1] != 2 { //boundarylint:ignore CHANGE_DETECTOR_TEST IQ2 block width is the format definition
		t.Fatalf("codes=%d scales=%v", len(codes), scales)
	}
	for i := 0; i < 32; i++ {
		if codes[i] != byte(i) || codes[32+i] != byte(255-i) {
			t.Fatalf("code byte %d = %#x / %#x", i, codes[i], codes[32+i])
		}
	}
	if _, _, _, err := inkling2Q2_0Split(TensorQ2_0, raw, 1, 130); err == nil {
		t.Fatal("inkling2Q2_0Split accepted a non-block-aligned row")
	}
}

// Loader acceptance: the new expert encodings pass the inkling2 allowlist and no
// longer return UnsupportedInkling2LoopTensorTypeError. Device upload itself needs
// a CUDA backend and is covered by the hardware witness.
func TestInkling2NewExpertTypesAcceptedByLoader(t *testing.T) {
	for _, typ := range []TensorType{TensorIQ2_XXS, TensorIQ1_M, TensorQ2_0} {
		n, err := inkling2RowBytes(typ, 256)
		var typed *UnsupportedInkling2LoopTensorTypeError
		if errors.As(err, &typed) {
			t.Fatalf("%s refused by inkling2 allowlist: %v", typ, err)
		}
		if err != nil || n <= 0 {
			t.Fatalf("%s row bytes = %d, %v", typ, n, err)
		}
	}
}
