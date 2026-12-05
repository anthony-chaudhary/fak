package model

import (
	"strings"
	"testing"
)

func freedQ4KTensor(out, in int) *q4kTensor {
	return &q4kTensor{out: out, in: in, nblk: in / qkK, raw: nil}
}

func residentQ4KTensor(out, in int) *q4kTensor {
	nblk := in / qkK
	raw := make([]byte, out*nblk*q4kBlockBytes)
	for i := range raw {
		raw[i] = byte(i * 31)
	}
	for o := 0; o < out; o++ {
		for b := 0; b < nblk; b++ {
			base := (o*nblk + b) * q4kBlockBytes
			raw[base+1] = 0x2C | (raw[base+1] & 0x03)
			raw[base+3] = 0x2C | (raw[base+3] & 0x03)
		}
	}
	return &q4kTensor{out: out, in: in, nblk: nblk, raw: raw}
}

func recoverContains(fn func()) (msg string) {
	defer func() {
		if r := recover(); r != nil {
			if s, ok := r.(string); ok {
				msg = s
			} else if e, ok := r.(error); ok {
				msg = e.Error()
			}
		}
	}()
	fn()
	return ""
}

func TestRequireRawCPU_FreedDecodeGEMVPanicsLegibly(t *testing.T) {
	qt := freedQ4KTensor(8, 256)
	x := make([]float32, qt.in)
	msg := recoverContains(func() { q4kMatRows(qt, x) })
	if msg == "" {
		t.Fatal("decode GEMV on a freed Q4_K weight did not panic — the #1067 guardrail is not wired")
	}
	for _, want := range []string{"freed CPU weight", "decode GEMV", "#1067"} {
		if !strings.Contains(msg, want) {
			t.Errorf("decode panic message missing %q; got: %s", want, msg)
		}
	}
	if strings.Contains(msg, "slice bounds out of range") {
		t.Errorf("guardrail should pre-empt the cryptic slice panic, got: %s", msg)
	}
}

func TestRequireRawCPU_FreedPrefillGEMMPanicsLegibly(t *testing.T) {
	qt := freedQ4KTensor(8, 256)
	const P = 4 // a multi-token prefill batch — the exact path that crashed on an ~8K prompt
	X := make([]float32, P*qt.in)
	msg := recoverContains(func() { q4kGemm(qt, X, P) })
	if msg == "" {
		t.Fatal("prefill GEMM on a freed Q4_K weight did not panic — the #1067 guardrail is not wired")
	}
	for _, want := range []string{"freed CPU weight", "prefill GEMM", "#1067"} {
		if !strings.Contains(msg, want) {
			t.Errorf("prefill panic message missing %q; got: %s", want, msg)
		}
	}
}

func TestRequireRawCPU_EmptyTensorIsNoOp(t *testing.T) {
	qt := &q4kTensor{out: 0, in: 256, nblk: 1, raw: nil}
	if msg := recoverContains(func() { qt.requireRawCPU("decode GEMV") }); msg != "" {
		t.Errorf("requireRawCPU panicked on a degenerate empty tensor: %s", msg)
	}
}

func TestRequireRawCPU_ResidentWeightRunsUnguarded(t *testing.T) {
	qt := residentQ4KTensor(8, 256)
	if msg := recoverContains(func() {
		if y := q4kMatRows(qt, make([]float32, qt.in)); len(y) != qt.out {
			t.Errorf("decode GEMV returned %d rows, want %d", len(y), qt.out)
		}
	}); msg != "" {
		t.Errorf("decode GEMV panicked on a resident weight: %s", msg)
	}
	const P = 4
	if msg := recoverContains(func() {
		if y := q4kGemm(qt, make([]float32, P*qt.in), P); len(y) != P*qt.out {
			t.Errorf("prefill GEMM returned %d entries, want %d", len(y), P*qt.out)
		}
	}); msg != "" {
		t.Errorf("prefill GEMM panicked on a resident weight: %s", msg)
	}
}
