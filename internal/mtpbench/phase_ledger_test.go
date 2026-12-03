package mtpbench

import (
	"errors"
	"math"
	"testing"
	"time"
)

func TestB14PhaseSeparatedLedgerAndWindowRegressionGate(t *testing.T) {
	t.Run("separates_seed_prefill_window_and_composite", func(t *testing.T) {
		ledger, err := BuildPhaseLedger(PhaseLedgerInput{
			SeedPrefillTokens:   512,
			SeedPrefillDuration: 200 * time.Millisecond,
			WindowTokens:        128,
			WindowDuration:      1000 * time.Millisecond,
			Rounds:              32,
			AcceptedTokens:      96,
			DraftedTokens:       128,
		})
		if err != nil {
			t.Fatalf("BuildPhaseLedger failed: %v", err)
		}
		if !ledger.Composite.Folded {
			t.Fatalf("expected Composite.Folded=true")
		}
		if math.Abs(ledger.Window.TokensPerSec-128.0) > 1e-9 {
			t.Fatalf("Window.TokensPerSec = %v, want 128.0", ledger.Window.TokensPerSec)
		}
		if math.Abs(ledger.AcceptanceRate-0.75) > 1e-9 {
			t.Fatalf("AcceptanceRate = %v, want 0.75", ledger.AcceptanceRate)
		}
		if ledger.Rounds != 32 || ledger.AcceptedTokens != 96 || ledger.DraftedTokens != 128 {
			t.Fatalf("unexpected round/acceptance counters: %+v", ledger)
		}
	})

	t.Run("catches_window_regression_masked_by_folded_composite", func(t *testing.T) {
		baseline, err := BuildPhaseLedger(PhaseLedgerInput{
			SeedPrefillTokens:   512,
			SeedPrefillDuration: 400 * time.Millisecond,
			WindowTokens:        128,
			WindowDuration:      1000 * time.Millisecond, // 128 tok/s window
			Rounds:              32,
			AcceptedTokens:      96,
			DraftedTokens:       128,
		})
		if err != nil {
			t.Fatalf("baseline BuildPhaseLedger failed: %v", err)
		}

		// Faster seed prefill makes folded composite look better, even though
		// steady-state window regressed from 128 tok/s to 100 tok/s (-21.875%).
		candidate, err := BuildPhaseLedger(PhaseLedgerInput{
			SeedPrefillTokens:   512,
			SeedPrefillDuration: 50 * time.Millisecond,
			WindowTokens:        128,
			WindowDuration:      1280 * time.Millisecond, // 100 tok/s window
			Rounds:              40,
			AcceptedTokens:      88,
			DraftedTokens:       160,
		})
		if err != nil {
			t.Fatalf("candidate BuildPhaseLedger failed: %v", err)
		}

		comp, err := ComparePhaseLedgers(baseline, candidate, 2.0)
		if !errors.Is(err, ErrWindowRegression) {
			t.Fatalf("err = %v, want ErrWindowRegression", err)
		}
		if !comp.WindowRegressed || !comp.CompositeImproved {
			t.Fatalf("expected WindowRegressed=true and CompositeImproved=true, got %+v", comp)
		}
	})

	t.Run("rejects_invalid_inputs", func(t *testing.T) {
		_, err := BuildPhaseLedger(PhaseLedgerInput{
			WindowTokens:   0,
			WindowDuration: time.Second,
		})
		if !errors.Is(err, ErrInvalidPhaseInput) {
			t.Fatalf("err = %v, want ErrInvalidPhaseInput", err)
		}
		_, err = BuildPhaseLedger(PhaseLedgerInput{
			WindowTokens:   64,
			WindowDuration: time.Second,
			AcceptedTokens: 10,
			DraftedTokens:  5,
		})
		if !errors.Is(err, ErrInvalidPhaseInput) {
			t.Fatalf("err = %v, want ErrInvalidPhaseInput", err)
		}
	})
}
