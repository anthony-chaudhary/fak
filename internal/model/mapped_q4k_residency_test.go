package model

import (
	"bytes"
	"os"
	"testing"
)

// fak-test:runtime fast est=20ms lane=default
func TestMappedQ4KResidencyHotPinAndColdStream(t *testing.T) {
	attnRaw := buildRawQ4K(t, 4, qkK, 16001)
	mlpRaw := buildRawQ4K(t, 4, qkK, 16002)
	coldRaw := buildRawQ4K(t, 4, qkK, 16003)
	hot2Raw := buildRawQ4K(t, 4, qkK, 16004)

	span := makePageAlignedResidentBytes(os.Getpagesize() * 2)
	offAttn := 0
	offMLP := len(attnRaw)
	copy(span[offAttn:], attnRaw)
	copy(span[offMLP:], mlpRaw)

	attnQT := mappedCPUAcceptanceTensor(attnRaw, &mappedCPUAcceptanceReader{data: append(make([]byte, 64), attnRaw...)}, span, offAttn)
	mlpQT := mappedCPUAcceptanceTensor(mlpRaw, &mappedCPUAcceptanceReader{data: append(make([]byte, 64), mlpRaw...)}, span, offMLP)
	hot2QT := mappedCPUAcceptanceTensor(hot2Raw, &mappedCPUAcceptanceReader{data: append(make([]byte, 64), hot2Raw...)}, nil, 0)
	coldQT := mappedCPUAcceptanceTensor(coldRaw, &mappedCPUAcceptanceReader{data: append(make([]byte, 64), coldRaw...)}, nil, 0)

	// Budget allows exactly 2 hot tensors (attn + shared MLP); layer 1 hot tensor and cold routed expert stay streamed.
	budget := int64(len(attnRaw) + len(mlpRaw))
	m := &Model{
		denseResidentBoundBytes: budget,
		q4kw: map[string]*q4kTensor{
			"blk.0.self_attn.q_proj.weight":       attnQT,
			"blk.0.mlp.shared_expert.gate.weight": mlpQT,
			"blk.1.self_attn.k_proj.weight":       hot2QT,
			"blk.0.mlp.experts.0.gate.weight":     coldQT,
		},
	}
	m.SetWeightCloser(closeFunc(func() error { return nil }))
	t.Cleanup(func() { _ = m.CloseWeights() })

	plan, err := m.RetainMappedQ4KHotResidency(0)
	if err != nil {
		t.Fatalf("RetainMappedQ4KHotResidency: %v", err)
	}
	if plan.BudgetBytes != budget {
		t.Fatalf("BudgetBytes = %d, want %d", plan.BudgetBytes, budget)
	}
	if plan.PinnedBytes != budget {
		t.Fatalf("PinnedBytes = %d, want %d", plan.PinnedBytes, budget)
	}
	if len(plan.PinnedNames) != 2 || len(plan.StreamedNames) != 2 {
		t.Fatalf("unexpected plan counts: pinned=%v streamed=%v", plan.PinnedNames, plan.StreamedNames)
	}
	if !bytes.Equal(attnQT.raw, attnRaw) || !bytes.Equal(mlpQT.raw, mlpRaw) {
		t.Fatal("pinned hot projections do not match checkpoint bytes")
	}
	if len(hot2QT.raw) != 0 || hot2QT.lazy == nil {
		t.Fatal("over-budget hot projection should remain lazy-streamed")
	}
	if len(coldQT.raw) != 0 || coldQT.lazy == nil {
		t.Fatal("cold routed expert projection should remain lazy-streamed")
	}
	if m.denseLedger().retained != budget {
		t.Fatalf("denseLedger retained = %d, want %d", m.denseLedger().retained, budget)
	}

	assertMappedCPUAcceptanceLogits(t, attnQT, attnRaw)
	if err := m.CloseWeights(); err != nil {
		t.Fatalf("CloseWeights: %v", err)
	}
	if len(attnQT.raw) != 0 || len(mlpQT.raw) != 0 {
		t.Fatal("CloseWeights did not drop pinned views")
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestMappedQ4KResidencyHotPinRefusesInvalidStates(t *testing.T) {
	var nilModel *Model
	if _, err := nilModel.RetainMappedQ4KHotResidency(1024); err == nil {
		t.Fatal("expected error for nil model")
	}

	raw := buildRawQ4K(t, 2, qkK, 16005)
	qt := mappedCPUAcceptanceTensor(raw, &mappedCPUAcceptanceReader{data: append(make([]byte, 64), raw...)}, nil, 0)
	m := &Model{
		q4kw: map[string]*q4kTensor{"blk.0.self_attn.q_proj.weight": qt},
	}
	if _, err := m.RetainMappedQ4KHotResidency(int64(len(raw))); err == nil {
		t.Fatal("expected error when checkpoint owner is missing")
	}
}
