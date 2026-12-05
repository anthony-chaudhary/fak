package v41kv

import (
	"testing"
)

func TestHotpathNext20FP4ScaleOverflow(t *testing.T) {
	t.Run("quantize_and_dequantize_tile_above_2688_does_not_zero", func(t *testing.T) {
		l, ok := V41KVCacheLayoutFor(V41KVFP4)
		if !ok {
			t.Fatal("fp4 layout not found")
		}
		nope := make([]float32, l.DNoPE)
		rope := make([]float32, l.DRoPE)
		nope[0] = 3000.0
		nope[1] = 1000.0
		rope[0] = -3000.0

		record, err := l.V41KVQuantizeRow(nope, rope)
		if err != nil {
			t.Fatalf("V41KVQuantizeRow failed: %v", err)
		}
		row, err := l.V41KVDequantizeRow(record)
		if err != nil {
			t.Fatalf("V41KVDequantizeRow failed: %v", err)
		}
		if row.NoPEScales[0] <= 0 {
			t.Fatalf("NoPEScales[0] = %v, want > 0", row.NoPEScales[0])
		}
		if row.RoPEScales[0] <= 0 {
			t.Fatalf("RoPEScales[0] = %v, want > 0", row.RoPEScales[0])
		}
		if row.NoPE[0] <= 0 {
			t.Fatalf("NoPE[0] = %v, want > 0", row.NoPE[0])
		}
		if row.NoPE[1] <= 0 {
			t.Fatalf("NoPE[1] = %v, want > 0", row.NoPE[1])
		}
		if row.RoPE[0] >= 0 {
			t.Fatalf("RoPE[0] = %v, want < 0", row.RoPE[0])
		}
	})

	t.Run("encodeE4M3Scale_saturates_at_max_finite_above_2688", func(t *testing.T) {
		got := encodeE4M3Scale([]float32{3000.0})
		if got == 0 {
			t.Fatalf("encodeE4M3Scale([3000]) = 0, want non-zero saturation byte")
		}
		if e4m3ScaleToF32(got) != v41KVE4M3Max {
			t.Fatalf("e4m3ScaleToF32(%#x) = %v, want %v", got, e4m3ScaleToF32(got), v41KVE4M3Max)
		}
	})

	t.Run("encodeE4M3Scale_zero_tile_remains_zero", func(t *testing.T) {
		if got := encodeE4M3Scale([]float32{0, 0}); got != 0 {
			t.Fatalf("encodeE4M3Scale([0,0]) = %#x, want 0", got)
		}
	})
}
