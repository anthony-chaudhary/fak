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

func TestGGMLRecheckWave2DefaultMoEDispatch(t *testing.T) {
	t.Parallel()
	if !DefaultWave2MoEFusionAndMVEnabled {
		t.Fatal("expected DefaultWave2MoEFusionAndMVEnabled to be true")
	}
	p1 := SelectWave2MoEDispatch(1, false, true)
	if !p1.DefaultPolicyActive || p1.Kernel != Q4KDispatchMVSingle || !p1.FuseUnaryEpilogue {
		t.Fatalf("batch=1 plan = %+v, want MVSingle + FuseUnaryEpilogue", p1)
	}
	p4 := SelectWave2MoEDispatch(4, true, true)
	if !p4.DefaultPolicyActive || p4.Kernel != Q4KDispatchMVExtSmallBatch || p4.FuseUnaryEpilogue {
		t.Fatalf("batch=4 with overlap plan = %+v, want MVExtSmallBatch + no critical-path fuse", p4)
	}
	p16 := SelectWave2MoEDispatch(16, false, false)
	if !p16.DefaultPolicyActive || p16.Kernel != Q4KDispatchMatMul {
		t.Fatalf("batch=16 plan = %+v, want MatMul crossover", p16)
	}
}
