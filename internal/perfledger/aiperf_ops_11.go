package perfledger

import (
	"errors"
	"fmt"
)

var (
	// ErrInvalidQuotaSpec is returned when a quota specification or planned workload has negative values.
	ErrInvalidQuotaSpec = errors.New("perfledger: invalid quota specification")
)

// QuotaLimit returns a pointer to v for use in ResourceLimits.
func QuotaLimit(v int64) *int64 {
	return &v
}

// ResourceLimits specifies optional hard limits for cpu (millicores), memory (bytes), and pods.
// A nil field indicates no limit is enforced for that resource.
type ResourceLimits struct {
	CPUMillis   *int64
	MemoryBytes *int64
	Pods        *int64
}

// ResourceUsage represents consumed or planned resource quantities.
type ResourceUsage struct {
	CPUMillis   int64
	MemoryBytes int64
	Pods        int64
}

// ResourceQuotaSpec describes a single quota's hard limits and current usage.
type ResourceQuotaSpec struct {
	Name      string
	Namespace string
	Hard      ResourceLimits
	Used      ResourceUsage
}

// PlannedWorkload describes the additional resources requested by a planned run.
type PlannedWorkload struct {
	CPUMillis   int64
	MemoryBytes int64
	Pods        int64
}

// QuotaViolation records a single resource limit breach with a human-readable detail line.
type QuotaViolation struct {
	QuotaName      string
	Namespace      string
	Resource       string
	Hard           int64
	Used           int64
	Planned        int64
	RequestedTotal int64
	Detail         string
}

// QuotaAdmissionResult summarizes whether a planned workload fits within all evaluated quotas.
type QuotaAdmissionResult struct {
	Admitted        bool
	EvaluatedQuotas int
	Violations      []QuotaViolation
}

// EvaluateQuotaAdmission checks each ResourceQuota's hard-vs-used capacity against the planned
// cpu, memory, and pod counts, returning all violations with detail lines.
func EvaluateQuotaAdmission(quotas []ResourceQuotaSpec, planned PlannedWorkload) (QuotaAdmissionResult, error) {
	if planned.CPUMillis < 0 || planned.MemoryBytes < 0 || planned.Pods < 0 {
		return QuotaAdmissionResult{}, fmt.Errorf("%w: planned resources must be non-negative", ErrInvalidQuotaSpec)
	}

	result := QuotaAdmissionResult{
		Admitted:        true,
		EvaluatedQuotas: len(quotas),
	}

	for _, q := range quotas {
		if q.Used.CPUMillis < 0 || q.Used.MemoryBytes < 0 || q.Used.Pods < 0 {
			return QuotaAdmissionResult{}, fmt.Errorf("%w: quota %q has negative used resource", ErrInvalidQuotaSpec, q.Name)
		}
		checks := []struct {
			name    string
			hard    *int64
			used    int64
			planned int64
		}{
			{name: "cpu_millis", hard: q.Hard.CPUMillis, used: q.Used.CPUMillis, planned: planned.CPUMillis},
			{name: "memory_bytes", hard: q.Hard.MemoryBytes, used: q.Used.MemoryBytes, planned: planned.MemoryBytes},
			{name: "pods", hard: q.Hard.Pods, used: q.Used.Pods, planned: planned.Pods},
		}

		for _, c := range checks {
			if c.hard == nil {
				continue
			}
			hard := *c.hard
			if hard < 0 {
				return QuotaAdmissionResult{}, fmt.Errorf("%w: quota %q %s hard limit must be non-negative", ErrInvalidQuotaSpec, q.Name, c.name)
			}
			if c.used > hard-c.planned {
				total := c.used + c.planned
				detail := fmt.Sprintf("quota %s (%s) exceeded %s: used %d + planned %d = %d > hard %d",
					q.Name, q.Namespace, c.name, c.used, c.planned, total, hard)
				result.Violations = append(result.Violations, QuotaViolation{
					QuotaName:      q.Name,
					Namespace:      q.Namespace,
					Resource:       c.name,
					Hard:           hard,
					Used:           c.used,
					Planned:        c.planned,
					RequestedTotal: total,
					Detail:         detail,
				})
			}
		}
	}

	result.Admitted = len(result.Violations) == 0
	return result, nil
}
