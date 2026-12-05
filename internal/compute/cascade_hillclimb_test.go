package compute

import (
	"encoding/json"
	"testing"
)

// fak-test:runtime fast est=2s
func TestCascadeHillClimbDeterministicReceipt(t *testing.T) {
	t.Parallel()

	cfg := CascadeClimbConfig{
		ConcurrentAgents: 64,
		PrefixTokens:     16384,
		SuffixTokens:     64,
		NumHeads:         24,
		NumKVHeads:       8,
		HeadDim:          128,
		NumLayers:        24,
		VRAMBudgetBytes:  int64(16) << 30,
		MaxAllowedDiff:   5e-2,
	}

	eval := func(c CascadeClimbConfig, cand CascadeClimbCandidate) (CascadeClimbMeasurement, error) {
		vram := EstimateCascadePrefixVRAM(c.ConcurrentAgents, c.PrefixTokens, c.SuffixTokens, c.NumKVHeads, c.HeadDim, c.NumLayers, cand.PrefixQuant, cand.SuffixQuant)
		base := 10.0
		if cand.QueryTileBM == 32 {
			base *= 1.35
		}
		if cand.NSplits == 16 {
			base *= 1.15
		} else if cand.NSplits == 32 {
			base *= 0.92
		}
		if cand.PrefixQuant == CascadePrefixFP8E4M3 {
			base *= 1.85
		} else if cand.PrefixQuant == CascadePrefixNVFP4 {
			base *= 2.15
		}
		diff := 1e-4
		if cand.PrefixQuant == CascadePrefixNVFP4 {
			diff = 8e-2
		}
		return CascadeClimbMeasurement{
			PerSeqTokPerSec: base,
			AggTokPerSec:    base * float64(c.ConcurrentAgents),
			MaxDiff:         diff,
			VRAMBytes:       vram.TotalVRAMBytes,
		}, nil
	}

	receipt, err := RunCascadeHillClimb(cfg, eval)
	if err != nil {
		t.Fatalf("RunCascadeHillClimb: %v", err)
	}
	if !receipt.ParityPassed || !receipt.MonotonicKept {
		t.Fatalf("expected ParityPassed && MonotonicKept, got %+v", receipt)
	}
	if receipt.Speedup < 2.0 {
		t.Fatalf("expected speedup >= 2.0, got %.2f", receipt.Speedup)
	}
	if receipt.Best.PrefixQuant != CascadePrefixFP8E4M3 {
		t.Fatalf("expected FP8 best (NVFP4 parity gated), got %v", receipt.Best.PrefixQuant)
	}
	raw, err := receipt.MarshalJSONPretty()
	if err != nil {
		t.Fatalf("MarshalJSONPretty: %v", err)
	}
	var decoded CascadeClimbReceipt
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("json roundtrip: %v", err)
	}
	if decoded.Schema != "fak.cascade.climb_receipt/1" || len(decoded.Steps) == 0 {
		t.Fatalf("unexpected decoded receipt: %+v", decoded)
	}
}
