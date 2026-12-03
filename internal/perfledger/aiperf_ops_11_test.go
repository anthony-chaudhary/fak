package perfledger

import (
	"errors"
	"strings"
	"testing"
)

func TestQuotaAdmissionAdmitsWithinLimits(t *testing.T) {
	quotas := []ResourceQuotaSpec{
		{
			Name:      "compute-quota",
			Namespace: "bench",
			Hard: ResourceLimits{
				CPUMillis:   QuotaLimit(8000),
				MemoryBytes: QuotaLimit(16 << 30),
				Pods:        QuotaLimit(10),
			},
			Used: ResourceUsage{
				CPUMillis:   2000,
				MemoryBytes: 4 << 30,
				Pods:        3,
			},
		},
	}
	planned := PlannedWorkload{
		CPUMillis:   6000,
		MemoryBytes: 12 << 30,
		Pods:        7,
	}

	res, err := EvaluateQuotaAdmission(quotas, planned)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !res.Admitted {
		t.Fatalf("expected admitted=true, got violations: %+v", res.Violations)
	}
	if res.EvaluatedQuotas != 1 {
		t.Fatalf("expected EvaluatedQuotas=1, got %d", res.EvaluatedQuotas)
	}
}

func TestQuotaAdmissionRejectsWithDetailLines(t *testing.T) {
	quotas := []ResourceQuotaSpec{
		{
			Name:      "tight-quota",
			Namespace: "prod",
			Hard: ResourceLimits{
				CPUMillis:   QuotaLimit(4000),
				MemoryBytes: QuotaLimit(8 << 30),
				Pods:        QuotaLimit(4),
			},
			Used: ResourceUsage{
				CPUMillis:   3000,
				MemoryBytes: 4 << 30,
				Pods:        3,
			},
		},
	}
	planned := PlannedWorkload{
		CPUMillis:   2000,
		MemoryBytes: 2 << 30,
		Pods:        2,
	}

	res, err := EvaluateQuotaAdmission(quotas, planned)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if res.Admitted {
		t.Fatal("expected admitted=false")
	}
	if len(res.Violations) != 2 {
		t.Fatalf("expected 2 violations (cpu_millis, pods), got %d: %+v", len(res.Violations), res.Violations)
	}
	if res.Violations[0].Resource != "cpu_millis" || !strings.Contains(res.Violations[0].Detail, "tight-quota") {
		t.Fatalf("unexpected first violation: %+v", res.Violations[0])
	}
	if res.Violations[1].Resource != "pods" || res.Violations[1].RequestedTotal != 5 {
		t.Fatalf("unexpected second violation: %+v", res.Violations[1])
	}
}

func TestQuotaAdmissionUnsetHardLimitsIgnored(t *testing.T) {
	quotas := []ResourceQuotaSpec{
		{
			Name:      "pods-only",
			Namespace: "default",
			Hard: ResourceLimits{
				Pods: QuotaLimit(2),
			},
			Used: ResourceUsage{
				CPUMillis:   10000,
				MemoryBytes: 64 << 30,
				Pods:        1,
			},
		},
	}
	planned := PlannedWorkload{
		CPUMillis:   50000,
		MemoryBytes: 128 << 30,
		Pods:        1,
	}

	res, err := EvaluateQuotaAdmission(quotas, planned)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !res.Admitted {
		t.Fatalf("expected admitted=true when only pods is capped, got %+v", res.Violations)
	}
}

func TestQuotaAdmissionRejectsNegativeInputs(t *testing.T) {
	_, err := EvaluateQuotaAdmission(nil, PlannedWorkload{CPUMillis: -1})
	if !errors.Is(err, ErrInvalidQuotaSpec) {
		t.Fatalf("expected ErrInvalidQuotaSpec, got %v", err)
	}

	_, err = EvaluateQuotaAdmission([]ResourceQuotaSpec{
		{Name: "bad", Hard: ResourceLimits{Pods: QuotaLimit(-1)}},
	}, PlannedWorkload{})
	if !errors.Is(err, ErrInvalidQuotaSpec) {
		t.Fatalf("expected ErrInvalidQuotaSpec for negative hard limit, got %v", err)
	}
}
