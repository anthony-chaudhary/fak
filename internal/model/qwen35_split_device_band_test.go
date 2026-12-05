package model

import (
	"context"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type qwen35SplitKVLen struct {
	compute.KVStore
	n int
}

func (k *qwen35SplitKVLen) Len() int { return k.n }

type qwen35SplitDeviceDouble struct {
	compute.Backend
	s     *Session
	kv    *qwen35SplitKVLen
	calls int
	last  compute.Qwen35SequencePrefillRequest
}

func (d *qwen35SplitDeviceDouble) Name() string { return "cuda" }

func (d *qwen35SplitDeviceDouble) Qwen35SequencePrefillPath() string {
	return compute.Qwen35SequencePrefillPath
}

func (d *qwen35SplitDeviceDouble) Qwen35SequenceSplitBandPath() string {
	return compute.Qwen35SequenceSplitBandPath
}

func (d *qwen35SplitDeviceDouble) Qwen35SequencePrefill(req compute.Qwen35SequencePrefillRequest) (compute.Qwen35SequencePrefillResult, error) {
	d.calls++
	d.last = req
	P := len(req.TokenIDs)
	panel := d.s.prefillQwen35HybridQ4KBandRange(req.TokenIDs, nil, 0, len(req.Layers), d.s.newQwen35PrefillNormWorkspace(P), qwen35GDNHostBuildSelected)
	d.kv.n += P
	return compute.Qwen35SequencePrefillResult{
		RawHiddenRows: compute.NewF32(d.Backend, []int{P, d.s.M.Cfg.HiddenSize}, panel),
		Tokens:        P,
	}, nil
}

func pinQwen35SplitBandParityKernelsForTest(t *testing.T) {
	t.Helper()
	prevSDOT := q4kSDOTForce
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { q4kSDOTForce = prevSDOT })
	pinQwen35SplitBandGEMMForTest(t)
}

func TestQwen35SplitDeviceBandMatchesTokenLoop(t *testing.T) {
	pinQwen35SplitBandParityKernelsForTest(t)
	SetQwen35SplitPrefill(true)
	t.Cleanup(func() { SetQwen35SplitPrefill(false) })

	cfg := qwen35SplitTestCfg8()
	m := NewSynthetic(cfg)
	m.Quantize()
	fillQ4KMajority(t, m, cfg)
	prompt := []int{3, 7, 11, 5, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61}
	const boundary = 4

	ref := m.NewSession()
	ref.Q4K = true
	var refHidden []float32
	for _, id := range prompt {
		refHidden = ref.tokenHiddenQ(id, ref.Cache.Len())
	}
	want := ref.headResident(refHidden)

	got := m.NewSession()
	got.Q4K = true
	got.DenseGPULayers = boundary
	kv := &qwen35SplitKVLen{}
	dev := &qwen35SplitDeviceDouble{Backend: compute.Pick("cpu-ref"), s: got, kv: kv}
	got.Backend = dev
	got.halKV = kv
	got.qwen35HAL = &qwen35HALState{layers: make([]qwen35HALLayerState, cfg.NumLayers)}

	logits := got.prefillHALContext(context.Background(), prompt, true)

	if dev.calls != 1 {
		t.Fatalf("device band calls = %d, want 1", dev.calls)
	}
	if last := dev.last; !last.SplitBand || !last.CaptureRawHidden || len(last.Layers) != 4 ||
		len(last.RoPEThetaForLayer) != 4 || last.Output.Buf() != nil {
		t.Fatalf("device band request: split_band=%v raw=%v layers=%d thetas=%d output=%v, want true true 4 4 absent",
			last.SplitBand, last.CaptureRawHidden, len(last.Layers), len(last.RoPEThetaForLayer), last.Output.Buf() != nil)
	}
	if len(dev.last.Layers) != boundary || len(dev.last.States) != boundary || len(dev.last.RoPEThetaForLayer) != boundary {
		t.Fatalf("device band request covers %d layers / %d states, want prefix %d", len(dev.last.Layers), len(dev.last.States), boundary)
	}
	if !dev.last.CaptureRawHidden || dev.last.NeedLogits || dev.last.NeedAllLogits || dev.last.Output.Buf() != nil {
		t.Fatalf("device band request must capture raw hidden with no output head: raw=%v logits=%v all=%v output=%v",
			dev.last.CaptureRawHidden, dev.last.NeedLogits, dev.last.NeedAllLogits, dev.last.Output.Buf() != nil)
	}
	status, ok := got.Qwen35SequencePrefillRouteStatus()
	if !ok || status.RequestedPath != Qwen35SplitSequencePrefillPath || status.EffectivePath != Qwen35SplitSequencePrefillPath || status.FallbackActive || status.DeclineReason != "" {
		t.Fatalf("route status = %+v (ok=%v), want the split route with no decline", status, ok)
	}
	if kv.n != len(prompt) || got.halStep != len(prompt) {
		t.Fatalf("bookkeeping: device KV len = %d, halStep = %d, want %d", kv.n, got.halStep, len(prompt))
	}
	if got.Cache.Len() != len(prompt) {
		t.Fatalf("host cache len = %d, want %d", got.Cache.Len(), len(prompt))
	}

	assertQuantLogitsClose(t, "split device band prefill logits", want, logits)
	if argmaxF32(want) != argmaxF32(logits) {
		t.Fatalf("split device band argmax = %d, token loop = %d", argmaxF32(logits), argmaxF32(want))
	}
	assertKVCacheQuantCloseTol(t, "split device band", ref.Cache, got.Cache, prefillQ4KKTol(), prefillQ4KVTol())
	assertLinearAttnCacheQuantClose(t, "split device band", ref.Cache.linear, got.Cache.linear)

	next := argmaxF32(want)
	for step := 0; step < 4; step++ {
		refStep := ref.headResident(ref.tokenHiddenQ(next, ref.Cache.Len()))
		gotStep := got.headResident(got.tokenHiddenQ(next, got.Cache.Len()))
		assertQuantLogitsClose(t, "split device band decode step", refStep, gotStep)
		if argmaxF32(refStep) != argmaxF32(gotStep) {
			t.Fatalf("decode step %d argmax = %d, token loop = %d", step, argmaxF32(gotStep), argmaxF32(refStep))
		}
		next = argmaxF32(refStep)
	}
}

func TestQwen35SplitDeviceBandSwitchOffNeverRuns(t *testing.T) {
	SetQwen35SplitPrefill(false)
	cfg := qwen35SplitTestCfg8()
	m := NewSynthetic(cfg)
	got := m.NewSession()
	got.Q4K = true
	got.DenseGPULayers = 4
	kv := &qwen35SplitKVLen{}
	dev := &qwen35SplitDeviceDouble{Backend: compute.Pick("cpu-ref"), s: got, kv: kv}
	got.Backend = dev
	got.halKV = kv
	got.qwen35HAL = &qwen35HALState{layers: make([]qwen35HALLayerState, cfg.NumLayers)}

	if _, ran := got.prefillQwen35SplitRoute([]int{3, 7, 11, 5}, true); ran {
		t.Fatal("switch off: split route ran")
	}
	if dev.calls != 0 {
		t.Fatalf("switch off: device band issued %d sequence requests, want 0", dev.calls)
	}
	if _, ok := got.Qwen35SequencePrefillRouteStatus(); ok {
		t.Fatal("switch off: route status recorded, want none")
	}
}

func TestQwen35SplitPrefillDeclinesMoE(t *testing.T) {
	SetQwen35SplitPrefill(true)
	t.Cleanup(func() { SetQwen35SplitPrefill(false) })
	cfg := qwen35SplitTestCfg8()
	cfg.NumExperts = 4
	m := NewSynthetic(cfg)
	got := m.NewSession()
	got.Q4K = true
	got.DenseGPULayers = 4
	kv := &qwen35SplitKVLen{}
	dev := &qwen35SplitDeviceDouble{Backend: compute.Pick("cpu-ref"), s: got, kv: kv}
	got.Backend = dev
	got.halKV = kv
	got.qwen35HAL = &qwen35HALState{layers: make([]qwen35HALLayerState, cfg.NumLayers)}

	if _, ran := got.prefillQwen35SplitRoute([]int{3, 7, 11, 5}, true); ran {
		t.Fatal("MoE: split route ran, want decline")
	}
	if dev.calls != 0 {
		t.Fatalf("MoE: device band issued %d sequence requests, want 0", dev.calls)
	}
	status, ok := got.Qwen35SequencePrefillRouteStatus()
	if !ok || status.DeclineReason != Qwen35SplitPrefillDeclineMoE || !status.FallbackActive {
		t.Fatalf("MoE: route status = %+v (ok=%v), want decline %q", status, ok, Qwen35SplitPrefillDeclineMoE)
	}
}

func TestQwen35SplitDeviceBandContinuationMatchesTokenLoop(t *testing.T) {
	pinQwen35SplitBandParityKernelsForTest(t)
	SetQwen35SplitPrefill(true)
	t.Cleanup(func() { SetQwen35SplitPrefill(false) })

	cfg := qwen35SplitTestCfg8()
	m := NewSynthetic(cfg)
	m.Quantize()
	fillQ4KMajority(t, m, cfg)
	head := []int{3, 7, 11}
	tail := []int{5, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61}
	const boundary = 4

	ref := m.NewSession()
	ref.Q4K = true
	var refHidden []float32
	for _, id := range append(append([]int(nil), head...), tail...) {
		refHidden = ref.tokenHiddenQ(id, ref.Cache.Len())
	}
	want := ref.headResident(refHidden)

	got := m.NewSession()
	got.Q4K = true
	got.DenseGPULayers = boundary
	kv := &qwen35SplitKVLen{}
	dev := &qwen35SplitDeviceDouble{Backend: compute.Pick("cpu-ref"), s: got, kv: kv}
	got.Backend = dev
	got.halKV = kv
	got.qwen35HAL = &qwen35HALState{layers: make([]qwen35HALLayerState, cfg.NumLayers)}

	got.prefillHALContext(context.Background(), head, false)
	logits := got.prefillHALContext(context.Background(), tail, true)

	if dev.calls != 2 {
		t.Fatalf("device band calls = %d, want 2 (head, then the continuation tail)", dev.calls)
	}
	if dev.last.StartPos != len(head) || len(dev.last.TokenIDs) != len(tail) {
		t.Fatalf("continuation request start=%d tokens=%d, want start=%d tokens=%d", dev.last.StartPos, len(dev.last.TokenIDs), len(head), len(tail))
	}
	status, ok := got.Qwen35SequencePrefillRouteStatus()
	if !ok || status.EffectivePath != Qwen35SplitSequencePrefillPath || status.FallbackActive {
		t.Fatalf("route status = %+v (ok=%v), want the split route for the continuation", status, ok)
	}
	if n := len(head) + len(tail); kv.n != n || got.Cache.Len() != n || got.halStep != n {
		t.Fatalf("bookkeeping: device KV %d, host cache %d, halStep %d, want %d", kv.n, got.Cache.Len(), got.halStep, n)
	}
	assertQuantLogitsClose(t, "split continuation prefill logits", want, logits)
	if argmaxF32(want) != argmaxF32(logits) {
		t.Fatalf("split continuation argmax = %d, token loop = %d", argmaxF32(logits), argmaxF32(want))
	}
	assertKVCacheQuantCloseTol(t, "split continuation", ref.Cache, got.Cache, prefillQ4KKTol(), prefillQ4KVTol())
	assertLinearAttnCacheQuantClose(t, "split continuation", ref.Cache.linear, got.Cache.linear)
}

func TestQwen35SplitPrefillDeclinesBandPositionSkew(t *testing.T) {
	SetQwen35SplitPrefill(true)
	t.Cleanup(func() { SetQwen35SplitPrefill(false) })
	cfg := qwen35SplitTestCfg8()
	m := NewSynthetic(cfg)
	m.Quantize()
	fillQ4KMajority(t, m, cfg)
	s := m.NewSession()
	s.Q4K = true
	s.DenseGPULayers = 4
	kv := &qwen35SplitKVLen{n: 2}
	dev := &qwen35SplitDeviceDouble{Backend: compute.Pick("cpu-ref"), s: s, kv: kv}
	s.Backend = dev
	s.halKV = kv
	s.qwen35HAL = &qwen35HALState{layers: make([]qwen35HALLayerState, cfg.NumLayers)}
	if _, ran := s.prefillQwen35SplitRoute([]int{3, 7, 11, 5}, true); ran || dev.calls != 0 {
		t.Fatalf("skewed session ran the split route (ran=%v calls=%d)", ran, dev.calls)
	}
	status, ok := s.Qwen35SequencePrefillRouteStatus()
	if !ok || status.DeclineReason != Qwen35SplitPrefillDeclineBandPositionSkew || !status.FallbackActive {
		t.Fatalf("route status = %+v (ok=%v), want decline %q", status, ok, Qwen35SplitPrefillDeclineBandPositionSkew)
	}
}
