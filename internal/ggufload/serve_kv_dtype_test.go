package ggufload

import (
	"math"
	"strings"
	"testing"
)

func TestServeKVDTypeQ4_0ParseFormatAndBytesPerElement(t *testing.T) {
	for _, raw := range []string{"q4_0", "Q4_0", " q4 ", "q4"} {
		dt, err := ParseServeKVDType(raw)
		if err != nil {
			t.Fatalf("ParseServeKVDType(%q): %v", raw, err)
		}
		if dt != ServeKVQ4_0 {
			t.Fatalf("ParseServeKVDType(%q) = %v, want ServeKVQ4_0", raw, dt)
		}
		if got := dt.String(); got != "q4_0" {
			t.Fatalf("ServeKVQ4_0.String() = %q, want q4_0", got)
		}
		tok, ok := ParseServeKVDTypeToken(raw)
		if !ok || tok != ServeKVQ4_0 {
			t.Fatalf("ParseServeKVDTypeToken(%q) = (%v, %t), want (ServeKVQ4_0, true)", raw, tok, ok)
		}
	}

	if got := ServeKVQ4_0.BytesPerElement(); math.Abs(got-0.75) > 1e-12 {
		t.Fatalf("ServeKVQ4_0.BytesPerElement() = %g, want 0.75", got)
	}
	if got := ServeKVF32.BytesPerElement(); got != 4.0 {
		t.Fatalf("ServeKVF32.BytesPerElement() = %g, want 4.0", got)
	}
	if got := ServeKVF16.BytesPerElement(); got != 2.0 {
		t.Fatalf("ServeKVF16.BytesPerElement() = %g, want 2.0", got)
	}
	if got := ServeKVQ8_0.BytesPerElement(); math.Abs(got-1.125) > 1e-12 {
		t.Fatalf("ServeKVQ8_0.BytesPerElement() = %g, want 1.125", got)
	}

	_, err := ParseServeKVDType("q3_0")
	if err == nil || !strings.Contains(err.Error(), "q4_0") {
		t.Fatalf("ParseServeKVDType(q3_0) err = %v, want error listing q4_0", err)
	}
}
