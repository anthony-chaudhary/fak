package compute

import (
	"math"
	"testing"
)

func TestHotPathNext100Bug31_Cascade2DF32ToF16BitsNaN(t *testing.T) {
	got := cascade2DF32ToF16Bits(float32(math.NaN()))
	if got != 0x7E00 {
		t.Fatalf("cascade2DF32ToF16Bits(NaN) = 0x%04X, want 0x7E00", got)
	}
	negNaN := math.Float32frombits(0xFFC00000)
	gotNeg := cascade2DF32ToF16Bits(negNaN)
	if (gotNeg & 0x7FFF) < 0x7C01 {
		t.Fatalf("cascade2DF32ToF16Bits(-NaN) = 0x%04X, want FP16 NaN (exp=31, mant!=0)", gotNeg)
	}
	if !math.IsNaN(float64(cascade2DF16BitsToF32(got))) {
		t.Fatalf("roundtrip cascade2DF16BitsToF32(0x%04X) is not NaN", got)
	}
}
