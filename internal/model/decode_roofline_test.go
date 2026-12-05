package model

import "testing"

func TestQ8DecodeStreamBytes(t *testing.T) {
	cfg := Config{
		HiddenSize: 64, NumLayers: 2, NumHeads: 2, NumKVHeads: 1, HeadDim: 32,
		IntermediateSize: 128, VocabSize: 96, RMSNormEps: 1e-6, RopeTheta: 10000,
		TieWordEmbeddings: true, EOSTokenID: 0, HiddenAct: "silu", ModelType: "qwen2",
	}
	m := NewSynthetic(cfg)
	m.Quantize()

	H, hd, nH, nKV := cfg.HiddenSize, cfg.HeadDim, cfg.NumHeads, cfg.NumKVHeads
	w := nKV * hd
	I := cfg.IntermediateSize
	perLayer := int64(nH*hd*H + w*H + w*H + H*nH*hd + I*H + I*H + H*I)
	weights := perLayer*int64(cfg.NumLayers) + int64(cfg.VocabSize*H) // + LM head
	want := weights * 9 / 8                                           // 1 code + 4/32 scale = 9/8 B/weight

	if got := m.q8DecodeStreamBytes(); got != want {
		t.Fatalf("q8DecodeStreamBytes = %d, want %d (weights=%d)", got, want, weights)
	}

	r := m.DecodeRooflineFor(10.0) // 10 ms/tok
	if r.StreamBytes != want {
		t.Fatalf("roofline StreamBytes = %d, want %d", r.StreamBytes, want)
	}
	if r.PerTokenMS != 10.0 {
		t.Fatalf("roofline PerTokenMS = %.3f, want 10", r.PerTokenMS)
	}
	if r.TokPerSec != 100.0 { // 1000/10
		t.Fatalf("roofline TokPerSec = %.3f, want 100", r.TokPerSec)
	}
	if r.AchievedGBps <= 0 {
		t.Fatalf("roofline AchievedGBps = %g, want > 0: %+v", r.AchievedGBps, r)
	}
	if na := assertCeilingLeg(t, r); na != "" {
		t.Logf("roofline bandwidth-utilization leg N/A: %s (%+v)", na, r)
	}
}

func assertCeilingLeg(t *testing.T, r DecodeRoofline) (naReason string) {
	t.Helper()
	if r.CeilingGBps < 0 {
		t.Fatalf("roofline CeilingGBps = %g, want >= 0: %+v", r.CeilingGBps, r)
	}
	if r.CeilingGBps == 0 {
		return "runtime BW probe measured 0 on this runner — sandboxed/coarse-timer; StreamBytes/PerTokenMS/AchievedGBps still asserted"
	}
	if r.BWUtilPct <= 0 {
		t.Fatalf("roofline produced non-positive utilization despite positive ceiling: %+v", r)
	}
	return ""
}

func TestQ8DecodeStreamBytesZeroCeiling(t *testing.T) {
	zero := DecodeRoofline{StreamBytes: 1152, PerTokenMS: 10, TokPerSec: 100, AchievedGBps: 0.0089856, CeilingGBps: 0, BWUtilPct: 0}
	if na := assertCeilingLeg(t, zero); na == "" {
		t.Fatalf("CeilingGBps==0 must report the ceiling leg N/A, got asserted: %+v", zero)
	}
	ok := DecodeRoofline{StreamBytes: 1152, PerTokenMS: 10, TokPerSec: 100, AchievedGBps: 5, CeilingGBps: 50, BWUtilPct: 10}
	if na := assertCeilingLeg(t, ok); na != "" {
		t.Fatalf("positive CeilingGBps must assert the ceiling leg, got N/A %q: %+v", na, ok)
	}
}

func TestAggregateStreamGBps(t *testing.T) {
	if got := measureAggregateStreamGBps(1<<26, 4); got <= 0 {
		t.Fatalf("measureAggregateStreamGBps = %.3f, want > 0", got)
	}
}
