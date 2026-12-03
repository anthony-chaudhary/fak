package model

import (
	"math"
	"testing"
)

func TestParseMTPConfidenceGateFromEnv(t *testing.T) {
	gate, err := ParseMTPConfidenceGateFromEnv(func(string) string { return "" })
	if err != nil {
		t.Fatalf("empty env should succeed, got %v", err)
	}
	if gate.Threshold != 0 {
		t.Fatalf("expected 0 threshold when unset, got %v", gate.Threshold)
	}

	gate, err = ParseMTPConfidenceGateFromEnv(func(k string) string {
		if k == EnvHalogenMTPGateP {
			return "0.65"
		}
		return ""
	})
	if err != nil {
		t.Fatalf("valid env should succeed, got %v", err)
	}
	if gate.Threshold != 0.65 {
		t.Fatalf("expected 0.65 threshold, got %v", gate.Threshold)
	}

	for _, bad := range []string{"-0.1", "1.2", "NaN", "abc"} {
		_, err := ParseMTPConfidenceGateFromEnv(func(string) string { return bad })
		if err == nil {
			t.Fatalf("expected error for %s=%q", EnvHalogenMTPGateP, bad)
		}
	}
}

func TestMTPConfidenceGateEvaluateChain(t *testing.T) {
	gate, err := NewMTPConfidenceGate(0.5)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	t.Run("first token below threshold ends chain at 0", func(t *testing.T) {
		tokens := []int32{10, 20, 30}
		probs := []float64{0.49, 0.99, 0.99}
		kept, res := gate.TruncateDraftChain(tokens, probs)
		if !res.Gated || res.AcceptedPrefixLen != 0 || res.StoppedAtIndex != 0 || len(kept) != 0 {
			t.Fatalf("unexpected result: kept=%v res=%+v", kept, res)
		}
	})

	t.Run("middle token below threshold ends chain at first failure", func(t *testing.T) {
		tokens := []int32{10, 20, 30, 40}
		probs := []float64{0.8, 0.5, 0.3, 0.95}
		kept, res := gate.TruncateDraftChain(tokens, probs)
		if !res.Gated || res.AcceptedPrefixLen != 2 || res.StoppedAtIndex != 2 || len(kept) != 2 {
			t.Fatalf("unexpected result: kept=%v res=%+v", kept, res)
		}
		if kept[0] != 10 || kept[1] != 20 {
			t.Fatalf("unexpected kept tokens: %v", kept)
		}
	})

	t.Run("all tokens at or above threshold keep full chain", func(t *testing.T) {
		tokens := []int32{10, 20, 30}
		probs := []float64{0.5, 0.75, 0.9}
		kept, res := gate.TruncateDraftChain(tokens, probs)
		if res.Gated || res.AcceptedPrefixLen != 3 || res.StoppedAtIndex != -1 || len(kept) != 3 {
			t.Fatalf("unexpected result: kept=%v res=%+v", kept, res)
		}
	})

	t.Run("NaN probability gates chain", func(t *testing.T) {
		res := gate.EvaluateChain([]float64{0.9, math.NaN(), 0.9})
		if !res.Gated || res.AcceptedPrefixLen != 1 || res.StoppedAtIndex != 1 {
			t.Fatalf("unexpected result: %+v", res)
		}
	})
}
