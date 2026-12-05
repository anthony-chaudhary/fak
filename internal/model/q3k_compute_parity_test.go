package model

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func TestQ3KComputeAndModelDequantParity(t *testing.T) {
	const blocks = 4
	const n = blocks * 256
	raw := make([]byte, blocks*110)
	for i := range raw {
		raw[i] = byte((i*37 + 11) & 0xff)
	}
	for b := 0; b < blocks; b++ {
		binary.LittleEndian.PutUint16(raw[b*110+108:], 0x3000)
	}

	want := make([]float32, n)
	DequantQ3K(want, raw)

	got := make([]float32, n)
	compute.DequantQ3K(got, raw)

	nonzero := 0
	for i := range want {
		if want[i] != 0 && !math.IsNaN(float64(want[i])) {
			nonzero++
		}
	}
	if nonzero == 0 {
		t.Fatal("fixture decoded to all-zero; parity test would be vacuous")
	}

	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("compute Q3_K dequant differs from model.DequantQ3K at weight %d: compute=%v model=%v", i, got[i], want[i])
		}
	}

	qt := quantizeKQuantFromRaw(append([]byte(nil), raw...), 1, n, kindQ3K)
	if qt == nil || !bytes.Equal(qt.raw, raw) {
		t.Fatal("quantizeKQuantFromRaw did not preserve the Q3_K raw bytes")
	}
	if qt.kind.blockBytes() != 110 || qt.kind.blockWeights() != 256 {
		t.Fatalf("Q3_K geometry drift: blockBytes=%d blockWeights=%d", qt.kind.blockBytes(), qt.kind.blockWeights())
	}
}
