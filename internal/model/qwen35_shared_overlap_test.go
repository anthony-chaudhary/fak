package model

import (
	"reflect"
	"testing"
)

func TestQwen35SharedExpertOverlapAndEPDelta(t *testing.T) {
	m := buildQwen35SharedExpertModel(t, 2, nil)
	mat := residentKernel{m}
	xn := []float32{1.25, -0.75}
	picks := route(m, 0, xn, mat)

	mono := moeFFN{}.apply(m, 0, xn, mat)

	plan1, err := ExpertParallelPlan(m.Cfg.NumExperts, 1)
	if err != nil {
		t.Fatalf("ExpertParallelPlan(1): %v", err)
	}
	routedOnly, err := m.ExpertParallelDelta(0, xn, mat, picks, plan1, nil)
	if err != nil {
		t.Fatalf("ExpertParallelDelta: %v", err)
	}
	sharedOnly := qwen35SharedExpert(m, 0, xn, mat)
	want := make([]float32, len(routedOnly))
	for i := range want {
		want[i] = routedOnly[i] + sharedOnly[i]
	}
	if !reflect.DeepEqual(mono, want) {
		t.Fatalf("moeFFN.apply = %v, want %v", mono, want)
	}

	ep1, err := m.expertParallelGLMMoEDelta(0, xn, mat, picks, plan1, nil)
	if err != nil {
		t.Fatalf("expertParallelGLMMoEDelta(ranks=1): %v", err)
	}
	if !reflect.DeepEqual(ep1, mono) {
		t.Fatalf("EP(ranks=1) = %v, want %v", ep1, mono)
	}

	plan2, err := ExpertParallelPlan(m.Cfg.NumExperts, 2)
	if err != nil {
		t.Fatalf("ExpertParallelPlan(2): %v", err)
	}
	ep2, err := m.expertParallelGLMMoEDelta(0, xn, mat, picks, plan2, nil)
	if err != nil {
		t.Fatalf("expertParallelGLMMoEDelta(ranks=2): %v", err)
	}
	if mx := epMaxAbs(ep2, mono); mx > 1e-6 {
		t.Fatalf("EP(ranks=2) max|Δ| = %g, want <= 1e-6", mx)
	}

	rankLocal, err := m.expertParallelRankLocalGLMMoEDelta(0, xn, mat, picks, plan2, 0, nil)
	if err != nil || len(rankLocal) != m.Cfg.HiddenSize {
		t.Fatalf("expertParallelRankLocalGLMMoEDelta: err=%v len=%d", err, len(rankLocal))
	}
}
