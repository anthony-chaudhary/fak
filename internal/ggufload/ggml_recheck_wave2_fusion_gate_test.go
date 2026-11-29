package ggufload

import "testing"

func TestGGMLRecheckWave2DecodeFusionGate(t *testing.T) {
	t.Parallel()
	if d := ShouldFuseDecodeUnaryEpilogue(true, true); d.AllowFuse {
		t.Fatalf("expected fusion refusal when overlap exists on critical path: %+v", d)
	}
	if d := ShouldFuseDecodeUnaryEpilogue(false, true); !d.AllowFuse {
		t.Fatalf("expected fusion allowed without overlap: %+v", d)
	}
}
