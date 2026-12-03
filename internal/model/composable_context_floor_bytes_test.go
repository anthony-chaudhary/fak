package model

import "testing"

func TestComposableContextFloorBytesDefaults(t *testing.T) {
	p := DefaultComposableContextPolicy()
	if p.Enabled {
		t.Fatalf("expected default policy to be disabled")
	}
	if p.FloorTokens != 2048 {
		t.Fatalf("expected FloorTokens=2048, got %d", p.FloorTokens)
	}
	if p.MaxBytes != int64(4)<<30 {
		t.Fatalf("expected MaxBytes=4GiB, got %d", p.MaxBytes)
	}
	dec := p.Evaluate(4096, 1024)
	if dec.Admitted || dec.Reason != "composable_context_disabled" {
		t.Fatalf("expected disabled rejection, got %+v", dec)
	}
}

func TestComposableContextFloorBytesEvaluate(t *testing.T) {
	p := ComposableContextPolicy{Enabled: true}.Normalize()

	if dec := p.Evaluate(1024, 1<<20); dec.Admitted || dec.Reason != "below_token_floor" {
		t.Fatalf("expected below_token_floor, got %+v", dec)
	}
	if dec := p.Evaluate(2048, (int64(4)<<30)+1); dec.Admitted || dec.Reason != "exceeds_byte_budget" {
		t.Fatalf("expected exceeds_byte_budget, got %+v", dec)
	}
	if dec := p.Evaluate(2048, 0); dec.Admitted || dec.Reason != "invalid_byte_budget" {
		t.Fatalf("expected invalid_byte_budget, got %+v", dec)
	}
	if dec := p.Evaluate(2048, 1<<30); !dec.Admitted || dec.Reason != "admitted" {
		t.Fatalf("expected admitted, got %+v", dec)
	}
}
