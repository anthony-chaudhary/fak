package perfledger

import (
	"context"
	"encoding/json"
	"fmt"
	"time"
)

// PreflightStatus is the closed status vocabulary for preflight checks.
type PreflightStatus string

const (
	PreflightPass PreflightStatus = "pass"
	PreflightFail PreflightStatus = "fail"
	PreflightWarn PreflightStatus = "warn"
	PreflightSkip PreflightStatus = "skip"
	PreflightInfo PreflightStatus = "info"
)

// CheckResult captures the outcome of a single preflight probe.
type CheckResult struct {
	Name       string          `json:"name"`
	Status     PreflightStatus `json:"status"`
	Message    string          `json:"message"`
	Details    []string        `json:"details,omitempty"`
	Hints      []string        `json:"hints,omitempty"`
	DurationMS float64         `json:"duration_ms"`
}

// PreflightResults aggregates all CheckResult records from a preflight run.
type PreflightResults struct {
	Checks []CheckResult `json:"checks"`
}

// Passed reports true when no check has status PreflightFail.
func (r PreflightResults) Passed() bool {
	for _, c := range r.Checks {
		if c.Status == PreflightFail {
			return false
		}
	}
	return true
}

// HasWarnings reports true when at least one check has status PreflightWarn.
func (r PreflightResults) HasWarnings() bool {
	for _, c := range r.Checks {
		if c.Status == PreflightWarn {
			return true
		}
	}
	return false
}

// ToDict returns a machine-parseable map representation of PreflightResults.
func (r PreflightResults) ToDict() map[string]any {
	return map[string]any{
		"passed":       r.Passed(),
		"has_warnings": r.HasWarnings(),
		"checks":       r.Checks,
	}
}

// MarshalJSON implements json.Marshaler including derived passed/has_warnings fields.
func (r PreflightResults) MarshalJSON() ([]byte, error) {
	return json.Marshal(r.ToDict())
}

// NamedPreflightCheck pairs a check name with its probe function.
type NamedPreflightCheck struct {
	Name string
	Fn   func(ctx context.Context) (CheckResult, error)
}

// RunPreflightChecks executes every check with per-check error and panic
// containment so one failing or panicking probe cannot abort the remaining suite.
func RunPreflightChecks(ctx context.Context, checks []NamedPreflightCheck) PreflightResults {
	results := PreflightResults{
		Checks: make([]CheckResult, 0, len(checks)),
	}
	for _, chk := range checks {
		res := runContainedCheck(ctx, chk)
		results.Checks = append(results.Checks, res)
	}
	return results
}

func runContainedCheck(ctx context.Context, chk NamedPreflightCheck) (res CheckResult) {
	start := time.Now()
	defer func() {
		elapsed := float64(time.Since(start).Microseconds()) / 1000.0
		if r := recover(); r != nil {
			res = CheckResult{
				Name:       chk.Name,
				Status:     PreflightFail,
				Message:    fmt.Sprintf("preflight check panicked: %v", r),
				DurationMS: elapsed,
			}
			return
		}
		if res.Name == "" {
			res.Name = chk.Name
		}
		if res.DurationMS == 0 {
			res.DurationMS = elapsed
		}
	}()

	if chk.Fn == nil {
		return CheckResult{
			Name:    chk.Name,
			Status:  PreflightSkip,
			Message: "nil check function",
		}
	}
	out, err := chk.Fn(ctx)
	if err != nil {
		return CheckResult{
			Name:    chk.Name,
			Status:  PreflightFail,
			Message: err.Error(),
		}
	}
	return out
}
