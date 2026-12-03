package perfledger

import (
	"context"
	"encoding/json"
	"errors"
	"testing"
)

func TestAiperfOps10PreflightCheckContainment(t *testing.T) {
	checks := []NamedPreflightCheck{
		{
			Name: "connectivity",
			Fn: func(ctx context.Context) (CheckResult, error) {
				return CheckResult{
					Status:  PreflightPass,
					Message: "ok",
				}, nil
			},
		},
		{
			Name: "panicking_probe",
			Fn: func(ctx context.Context) (CheckResult, error) {
				panic("boom")
			},
		},
		{
			Name: "erroring_probe",
			Fn: func(ctx context.Context) (CheckResult, error) {
				return CheckResult{}, errors.New("rbac denied")
			},
		},
		{
			Name: "quota_warn",
			Fn: func(ctx context.Context) (CheckResult, error) {
				return CheckResult{
					Status:  PreflightWarn,
					Message: "headroom tight",
					Hints:   []string{"reduce concurrency"},
				}, nil
			},
		},
	}

	res := RunPreflightChecks(context.Background(), checks)
	if len(res.Checks) != 4 {
		t.Fatalf("len(Checks) = %d, want 4", len(res.Checks))
	}
	if res.Passed() {
		t.Fatalf("expected Passed()=false when probes failed/panicked")
	}
	if !res.HasWarnings() {
		t.Fatalf("expected HasWarnings()=true")
	}
	if res.Checks[1].Status != PreflightFail || res.Checks[2].Status != PreflightFail {
		t.Fatalf("expected panic and error probes to be contained as fail: %+v", res.Checks)
	}
	if res.Checks[3].Status != PreflightWarn {
		t.Fatalf("expected fourth probe to still run after panic/error, got %+v", res.Checks[3])
	}

	raw, err := json.Marshal(res)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	var decoded map[string]any
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("json.Unmarshal: %v", err)
	}
	if decoded["passed"] != false || decoded["has_warnings"] != true {
		t.Fatalf("unexpected JSON dict: %v", decoded)
	}
}
