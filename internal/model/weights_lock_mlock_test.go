package model

import (
	"errors"
	"strings"
	"testing"
)

func TestParseWeightsLockMode(t *testing.T) {
	tests := []struct {
		raw     string
		want    WeightsLockMode
		wantErr bool
	}{
		{raw: "", want: WeightsLockOff},
		{raw: "off", want: WeightsLockOff},
		{raw: "false", want: WeightsLockOff},
		{raw: "warn", want: WeightsLockWarn},
		{raw: "soft", want: WeightsLockWarn},
		{raw: "1", want: WeightsLockWarn},
		{raw: "strict", want: WeightsLockStrict},
		{raw: "require", want: WeightsLockStrict},
		{raw: "bogus", wantErr: true},
	}

	for _, tc := range tests {
		got, err := ParseWeightsLockMode(tc.raw)
		if tc.wantErr {
			if err == nil {
				t.Fatalf("expected error for %q", tc.raw)
			}
			continue
		}
		if err != nil || got != tc.want {
			t.Fatalf("ParseWeightsLockMode(%q) = (%q, %v), want (%q, nil)", tc.raw, got, err, tc.want)
		}
	}
}

func TestEvaluateWeightsLock(t *testing.T) {
	// Off mode allows without attempting mlock.
	dec, err := EvaluateWeightsLock(WeightsLockPolicy{Mode: WeightsLockOff, BudgetBytes: 100}, 500, nil)
	if err != nil || !dec.Allowed || dec.AttemptMlock {
		t.Fatalf("off mode unexpected: dec=%+v err=%v", dec, err)
	}

	// Warn mode over budget: soft-warn, allowed, no mlock attempt.
	dec, err = EvaluateWeightsLock(WeightsLockPolicy{Mode: WeightsLockWarn, BudgetBytes: 1024}, 2048, nil)
	if err != nil || !dec.Allowed || dec.AttemptMlock || dec.WithinBudget || dec.Warning == "" {
		t.Fatalf("warn over-budget unexpected: dec=%+v err=%v", dec, err)
	}

	// Strict mode over budget: fail.
	dec, err = EvaluateWeightsLock(WeightsLockPolicy{Mode: WeightsLockStrict, BudgetBytes: 1024}, 2048, nil)
	if err == nil || dec.Allowed {
		t.Fatalf("strict over-budget should fail: dec=%+v err=%v", dec, err)
	}

	// Warn mode with mlock error: soft-warn, allowed.
	mlockFail := errors.New("ENOMEM")
	dec, err = EvaluateWeightsLock(WeightsLockPolicy{Mode: WeightsLockWarn, BudgetBytes: 4096}, 2048, mlockFail)
	if err != nil || !dec.Allowed || !dec.AttemptMlock || !strings.Contains(dec.Warning, "ENOMEM") {
		t.Fatalf("warn mlock error unexpected: dec=%+v err=%v", dec, err)
	}

	// Strict mode with mlock error: fail.
	dec, err = EvaluateWeightsLock(WeightsLockPolicy{Mode: WeightsLockStrict, BudgetBytes: 4096}, 2048, mlockFail)
	if err == nil || dec.Allowed {
		t.Fatalf("strict mlock error should fail: dec=%+v err=%v", dec, err)
	}

	// Strict mode within budget and no error: allowed.
	dec, err = EvaluateWeightsLock(WeightsLockPolicy{Mode: WeightsLockStrict, BudgetBytes: 4096}, 2048, nil)
	if err != nil || !dec.Allowed || !dec.AttemptMlock || !dec.WithinBudget {
		t.Fatalf("strict happy path unexpected: dec=%+v err=%v", dec, err)
	}
}
