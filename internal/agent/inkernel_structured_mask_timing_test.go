package agent

import (
	"context"
	"encoding/json"
	"testing"
)

var nativeStructuredToolSchemaFormat = json.RawMessage(`{"type":"json_schema","json_schema":{"name":"tool_call","strict":true,"schema":{"type":"object","properties":{"tool":{"type":"string","enum":["read","edit"]},"path":{"type":"string","enum":["a.go","b.go"]}},"required":["tool","path"],"additionalProperties":false}}}`)

// fak-test:runtime fast est=100ms lane=default
func TestNativeStructuredMaskTiming_MultiTurnTrajectory(t *testing.T) {
	p := nativeStructuredTestPlanner(t)
	stops := StopIDs(p.tok, p.m.Cfg)

	turns := []string{
		`{"path":"a.go","tool":"read"}`,
		`{"path":"a.go","tool":"edit"}`,
		`{"path":"b.go","tool":"read"}`,
	}
	for turnIdx, payload := range turns {
		c, err := p.newNativeStructuredConstraint(nativeStructuredToolSchemaFormat, stops)
		if err != nil {
			t.Fatalf("turn %d: constraint: %v", turnIdx, err)
		}
		ids, err := p.tok.Encode(payload)
		if err != nil {
			t.Fatalf("turn %d: encode: %v", turnIdx, err)
		}
		logits := make([]float32, p.m.Cfg.VocabSize)
		for _, tok := range ids {
			eff, err := c.maskLogits(logits, stops)
			if err != nil {
				t.Fatalf("turn %d: maskLogits: %v", turnIdx, err)
			}
			if err := c.accept(tok, eff); err != nil {
				t.Fatalf("turn %d: accept: %v", turnIdx, err)
			}
		}
		if _, err := c.maskLogits(logits, stops); err != nil {
			t.Fatalf("turn %d: stop maskLogits: %v", turnIdx, err)
		}
		got := c.timingSummary()
		wantCalls := len(ids) + 1
		if got == nil {
			t.Fatalf("turn %d: timingSummary nil", turnIdx)
		}
		if got.MaskCalls != wantCalls {
			t.Fatalf("turn %d: mask_calls=%d, want %d", turnIdx, got.MaskCalls, wantCalls)
		}
		if got.MaskNsTotal < 0 {
			t.Fatalf("turn %d: negative mask_ns_total=%d", turnIdx, got.MaskNsTotal)
		}
		if got.MaskNsP50 > got.MaskNsP99 {
			t.Fatalf("turn %d: p50=%d > p99=%d", turnIdx, got.MaskNsP50, got.MaskNsP99)
		}
	}

	temp := 0.0
	msgs := []Message{{Role: "user", Content: "run tool"}}
	for turn := 0; turn < 3; turn++ {
		comp, err := p.Complete(context.Background(), msgs, nil,
			WithResponseFormat(nativeStructuredToolSchemaFormat),
			WithTemperature(&temp),
		)
		if err != nil {
			t.Fatalf("Complete turn %d: %v", turn, err)
		}
		if comp.NativeDecode == nil || comp.NativeDecode.StructuredMask == nil {
			t.Fatalf("Complete turn %d: missing NativeDecode.StructuredMask", turn)
		}
		sm := comp.NativeDecode.StructuredMask
		if sm.MaskCalls < comp.Usage.CompletionTokens || sm.MaskCalls <= 0 {
			t.Fatalf("Complete turn %d: mask_calls=%d completion_tokens=%d", turn, sm.MaskCalls, comp.Usage.CompletionTokens)
		}
		if sm.MaskNsTotal < 0 || sm.MaskNsP50 > sm.MaskNsP99 {
			t.Fatalf("Complete turn %d: invalid timing %+v", turn, *sm)
		}
		msgs = append(msgs, comp.Message, Message{Role: "user", Content: "next"})
	}

	unconstrained, err := p.Complete(context.Background(), []Message{{Role: "user", Content: "hi"}}, nil,
		WithTemperature(&temp),
	)
	if err != nil {
		t.Fatalf("unconstrained Complete: %v", err)
	}
	if unconstrained.NativeDecode == nil {
		t.Fatal("unconstrained NativeDecode nil")
	}
	if unconstrained.NativeDecode.StructuredMask != nil {
		t.Fatalf("unconstrained StructuredMask=%+v, want nil", unconstrained.NativeDecode.StructuredMask)
	}
}

// fak-test:runtime fast est=20ms lane=default
func TestNativeStructuredMaskTiming_ReservoirCap(t *testing.T) {
	c := &nativeStructuredConstraint{}
	const totalCalls = nativeStructuredMaskSampleCap + 1000
	var wantTotal int64
	for i := 1; i <= totalCalls; i++ {
		d := int64(i * 10)
		wantTotal += d
		c.recordMaskNanos(d)
	}
	if len(c.maskNanos) != nativeStructuredMaskSampleCap {
		t.Fatalf("len(maskNanos)=%d, want %d", len(c.maskNanos), nativeStructuredMaskSampleCap)
	}
	got := c.timingSummary()
	if got == nil {
		t.Fatal("timingSummary nil")
	}
	if got.MaskCalls != totalCalls {
		t.Fatalf("mask_calls=%d, want %d", got.MaskCalls, totalCalls)
	}
	if got.MaskNsTotal != wantTotal {
		t.Fatalf("mask_ns_total=%d, want %d", got.MaskNsTotal, wantTotal)
	}
	if got.MaskNsP50 > got.MaskNsP99 || got.MaskNsP50 <= 0 {
		t.Fatalf("invalid quantiles p50=%d p99=%d", got.MaskNsP50, got.MaskNsP99)
	}

	forked := c.fork()
	forked.recordMaskNanos(999999999)
	if c.maskCalls != totalCalls {
		t.Fatalf("parent mutated by fork: %d", c.maskCalls)
	}

	c.reset()
	if c.timingSummary() != nil || len(c.maskNanos) != 0 {
		t.Fatalf("reset did not clear timing: summary=%+v len=%d", c.timingSummary(), len(c.maskNanos))
	}
}
