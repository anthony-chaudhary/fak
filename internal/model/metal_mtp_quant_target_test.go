package model

import (
	"testing"
)

func TestMetalMTPQuantTargetAdmitsResidentDrafter(t *testing.T) {
	m := qwen35MTPEnabledSyntheticModel(t)

	s := m.NewSession()
	s.Metal, s.MetalQ4K, s.Q4K = true, true, true
	if s.Backend != nil {
		t.Fatalf("Metal target unexpectedly has a compute.Backend: %s", s.Backend.Name())
	}
	if !qwen35MTPMetalTargetCapturesRawHidden(s) {
		t.Fatal("expected qwen35MTPMetalTargetCapturesRawHidden to admit the Metal Q4_K target")
	}

	draft, err := NewQwen35MTPDraftSession(s, 2)
	if err != nil {
		t.Fatalf("NewQwen35MTPDraftSession refused an admitted Metal quant target: %v", err)
	}
	defer draft.Close()

	coord, err := NewMetalMTPCoordinator(s, DefaultMetalMTPConfig())
	if err != nil {
		t.Fatalf("NewMetalMTPCoordinator: %v", err)
	}
	defer coord.Close()
	if coord.drafter == nil {
		t.Fatal("expected coordinator to own a resident drafter on the admitted Metal quant target")
	}
	if coord.draftSes == nil {
		t.Fatal("expected coordinator to own a draft session on the admitted Metal quant target")
	}
}

func TestQwen35MTPMetalCapturePredicateRejectsNonMetal(t *testing.T) {
	m := qwen35MTPEnabledSyntheticModel(t)
	s := m.NewSession()
	if qwen35MTPMetalTargetCapturesRawHidden(s) {
		t.Fatal("expected a non-Metal session to be refused by the Metal capture predicate")
	}
}
