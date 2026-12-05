package ggufload

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

type fakeInk2QuantKVSeqOps struct {
	fakeInk2SeqOps
}

func (fakeInk2QuantKVSeqOps) Ink2BQKVPostFP8(q, r, k, v, qclip, rclip, kcache, vcache, kscale, vscale, overflow, meta compute.Ink2Ref, p compute.Ink2AttnParams, cap int, cv *compute.Ink2KVConv, st compute.Ink2SeqStrides, C int) error {
	return nil
}
func (fakeInk2QuantKVSeqOps) Ink2BAttendFP8(q, r, sinks, relBias, kcache, vcache, kscale, vscale, scores, out, meta compute.Ink2Ref, p compute.Ink2AttnParams, extent, window, cap int, st compute.Ink2SeqStrides, C int) error {
	return nil
}
func (fakeInk2QuantKVSeqOps) Ink2BQKVPostNVFP4(q, r, k, v, qclip, rclip, kcache, vcache, kscale, vscale, overflow, meta compute.Ink2Ref, p compute.Ink2AttnParams, cap int, cv *compute.Ink2KVConv, st compute.Ink2SeqStrides, C int) error {
	return nil
}
func (fakeInk2QuantKVSeqOps) Ink2BAttendNVFP4(q, r, sinks, relBias, kcache, vcache, kscale, vscale, scores, out, meta compute.Ink2Ref, p compute.Ink2AttnParams, extent, window, cap int, st compute.Ink2SeqStrides, C int) error {
	return nil
}

func TestInkling2BatchKVModeSelection(t *testing.T) {
	env := func(v string, set bool) func(string) (string, bool) {
		return func(string) (string, bool) { return v, set }
	}
	qbe := fakeInk2QuantKVSeqOps{}
	for _, tc := range []struct {
		v    string
		want Inkling2KVDType
	}{
		{"f32", Inkling2KVF32},
		{"fp32", Inkling2KVF32},
		{"f16", Inkling2KVF16},
		{"fp16", Inkling2KVF16},
		{"fp8", Inkling2KVFP8},
		{"e4m3", Inkling2KVFP8},
		{"e4m3fn", Inkling2KVFP8},
		{"nvfp4", Inkling2KVNVFP4},
		{"fp4", Inkling2KVNVFP4},
		{"e2m1", Inkling2KVNVFP4},
	} {
		got, err := inkling2BatchKVModeFor(qbe, qbe, env(tc.v, true))
		if err != nil || got != tc.want {
			t.Fatalf("FAK_INKLING2_BATCH_KV=%q: got (%v, %v), want (%v, nil)", tc.v, got, err, tc.want)
		}
	}
	if _, err := inkling2BatchKVModeFor(fakeInk2SeqOps{}, fakeInk2SeqOps{}, env("nvfp4", true)); err == nil {
		t.Fatal("nvfp4 without Inkling2BatchQuantKVDevice must error")
	}
	if _, err := inkling2BatchKVModeFor(fakeInk2SeqOps{}, fakeInk2SeqOps{}, env("fp8", true)); err == nil {
		t.Fatal("fp8 without Inkling2BatchQuantKVDevice must error")
	}
	if _, err := inkling2BatchKVModeFor(qbe, nil, env("nvfp4", true)); err == nil {
		t.Fatal("nvfp4 without seq ops must error")
	}
	if _, err := inkling2BatchKVModeFor(qbe, qbe, env("bf16", true)); err == nil {
		t.Fatal("unknown kv mode must error")
	}
}

func TestInkling2BatchKVQuantStateBytes(t *testing.T) {
	local := make([]bool, 24)
	for i := range local {
		local[i] = i%4 != 3
	}
	hp := model.Inkling2LoopHParams{
		Layers: 24, CoreStart: 6, CoreEnd: 18, Passes: 3,
		KVHeads: 8, HeadDim: 128, Hidden: 2304, Heads: 16, ConvKernel: 4,
		LocalLayer: local,
	}
	slots := hp.Layers + (hp.Passes-1)*(hp.CoreEnd-hp.CoreStart)
	caps := make([]int, slots)
	for slot := range caps {
		if inkling2LocalRing(hp, slot) {
			caps[slot] = 512
		} else {
			caps[slot] = 131072
		}
	}
	f16Bytes := inkling2BatchStateBytesMode(hp, caps, 2, Inkling2KVF16)
	fp8Bytes := inkling2BatchStateBytesMode(hp, caps, 2, Inkling2KVFP8)
	nv4Bytes := inkling2BatchStateBytesMode(hp, caps, 2, Inkling2KVNVFP4)
	if !(nv4Bytes < fp8Bytes && fp8Bytes < f16Bytes) {
		t.Fatalf("expected nvfp4 < fp8 < f16 at ctx=131072, got nvfp4=%d fp8=%d f16=%d", nv4Bytes, fp8Bytes, f16Bytes)
	}
	if nv4Bytes*3 > f16Bytes {
		t.Fatalf("nvfp4 state %d should be <1/3 of f16 state %d at 131k ctx", nv4Bytes, f16Bytes)
	}
}

type fakeInk2FewRowsFusion struct {
	compute.Inkling2VerifyDevice
	compute.Inkling2PrefillDevice
	segsCalls  int
	gatedCalls int
}

func (f *fakeInk2FewRowsFusion) Ink2VQ8Segs(ws []compute.Tensor, xs, ys []compute.Ink2Ref, q compute.Ink2Ref, rows int) (bool, error) {
	f.segsCalls++
	return true, nil
}

func (f *fakeInk2FewRowsFusion) Ink2VQ8Rows(w compute.Tensor, x, gate, q, y compute.Ink2Ref, rows int, quantize bool) (bool, error) {
	if gate.Off > 0 {
		f.gatedCalls++
	}
	return true, nil
}

func TestInkling2BatchFewRowsFusions(t *testing.T) {
	dev := &fakeInk2FewRowsFusion{}
	p := &ink2Prefill{
		s:         &inkling2Resident{},
		vd:        dev,
		T:         2,
		fewRows:   true,
		scrFloats: 1 << 20,
	}
	m := ink2Mat{t: compute.Tensor{Dtype: compute.Q8_0}, rows: 256, cols: 256}
	x := p.tmp(p.T * 256)
	gate := p.tmp(p.T * 256)
	_ = p.mmMany([]ink2Mat{m, m, m}, []compute.Ink2Ref{x, x, x})
	if dev.segsCalls != 1 {
		t.Fatalf("expected mmMany with fewRows=true to dispatch Ink2VQ8Segs once, got %d", dev.segsCalls)
	}
	_ = p.mmGated(m, x, gate, 256)
	if dev.gatedCalls != 1 {
		t.Fatalf("expected mmGated with fewRows=true to dispatch gated Ink2VQ8Rows once, got %d", dev.gatedCalls)
	}
}

func TestInkling2BatchQuantKVSkipsPrefixStore(t *testing.T) {
	for _, mode := range []Inkling2KVDType{Inkling2KVFP8, Inkling2KVNVFP4} {
		b := &inkling2Batch{C: 2, kvMode: mode, pos: []int{4, 4}}
		if !b.kvQuantized() {
			t.Fatalf("mode %v must report kvQuantized=true", mode)
		}
		if _, err := b.saveRow(0); err != errInkling2RowCkptShape {
			t.Fatalf("saveRow(%v) = %v, want errInkling2RowCkptShape", mode, err)
		}
		if err := b.restoreRow(0, &ink2RowCkpt{}); err != errInkling2RowCkptShape {
			t.Fatalf("restoreRow(%v) = %v, want errInkling2RowCkptShape", mode, err)
		}
	}
	for _, mode := range []Inkling2KVDType{Inkling2KVF32, Inkling2KVF16} {
		b := &inkling2Batch{C: 2, kvMode: mode}
		if b.kvQuantized() {
			t.Fatalf("mode %v must report kvQuantized=false", mode)
		}
	}
}
