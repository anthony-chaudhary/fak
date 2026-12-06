package looptrigger

import (
	"errors"
	"math"
	"strings"
	"time"
)

const Schema = "fak-loop-trigger/1"

type Decision string
type Reason string

const (
	Run     Decision = "RUN"
	Skip    Decision = "SKIP"
	Defer   Decision = "DEFER"
	Merge   Decision = "MERGE"
	Reroute Decision = "REROUTE"

	NoDemand        Reason = "NO_DEMAND"
	Cooldown        Reason = "COOLDOWN"
	InputStale      Reason = "INPUT_STALE"
	AlreadyOwned    Reason = "ALREADY_OWNED"
	NoCapacity      Reason = "NO_CAPACITY"
	BelowValueFloor Reason = "BELOW_VALUE_FLOOR"
	Deadline        Reason = "DEADLINE"
	DemandReady     Reason = "DEMAND_READY"
)

type Input struct {
	Loop               string
	ObservedAt         time.Time
	EligibleUnits      int
	OldestAge          time.Duration
	SourceAge          time.Duration
	MaxSourceAge       time.Duration
	OverlapCount       int
	OfferedCapacity    int
	RequiredCapacity   int
	SinceLastRun       time.Duration
	Cooldown           time.Duration
	ServiceWindow      time.Duration
	ExpectedValue      float64
	ValueFloor         float64
	EstimatedWall      time.Duration
	EstimatedAttention time.Duration
	EvidenceRefs       []string
}

type Demand struct {
	EligibleUnits    int   `json:"eligible_units"`
	OldestAgeSeconds int64 `json:"oldest_age_s"`
}
type Freshness struct {
	State            string `json:"state"`
	SourceAgeSeconds int64  `json:"source_age_s"`
	MaxAgeSeconds    int64  `json:"max_age_s"`
}
type Ownership struct {
	State        string `json:"state"`
	OverlapCount int    `json:"overlap_count"`
}
type Capacity struct {
	Offered  int `json:"offered"`
	Required int `json:"required"`
}
type Timing struct {
	State                string `json:"state"`
	SinceLastRunSeconds  int64  `json:"since_last_run_s"`
	CooldownSeconds      int64  `json:"cooldown_s"`
	ServiceWindowSeconds int64  `json:"service_window_s"`
	LatenessSeconds      int64  `json:"lateness_s"`
}
type Cost struct {
	ExpectedValue             float64 `json:"expected_value"`
	ValueFloor                float64 `json:"value_floor"`
	EstimatedWallSeconds      int64   `json:"estimated_wall_s"`
	EstimatedAttentionSeconds int64   `json:"estimated_attention_s"`
}
type Receipt struct {
	Schema       string    `json:"schema"`
	Loop         string    `json:"loop"`
	ObservedAt   string    `json:"observed_at"`
	Decision     Decision  `json:"decision"`
	Reason       Reason    `json:"reason"`
	Demand       Demand    `json:"demand"`
	Freshness    Freshness `json:"freshness"`
	Ownership    Ownership `json:"ownership"`
	Capacity     Capacity  `json:"capacity"`
	Timing       Timing    `json:"timing"`
	Cost         Cost      `json:"cost"`
	EvidenceRefs []string  `json:"evidence_refs,omitempty"`
}

func Validate(in Input) error {
	if strings.TrimSpace(in.Loop) == "" {
		return errors.New("looptrigger: loop identity is required")
	}
	if in.ObservedAt.IsZero() {
		return errors.New("looptrigger: observed_at timestamp is required")
	}
	if in.EligibleUnits < 0 {
		return errors.New("looptrigger: eligible_units cannot be negative")
	}
	if in.OverlapCount < 0 {
		return errors.New("looptrigger: overlap_count cannot be negative")
	}
	if in.OfferedCapacity < 0 || in.RequiredCapacity <= 0 {
		return errors.New("looptrigger: capacity requires offered >= 0 and required >= 1")
	}
	if in.OldestAge < 0 || in.SourceAge < 0 || in.MaxSourceAge < 0 || in.SinceLastRun < 0 || in.Cooldown < 0 || in.ServiceWindow < 0 || in.EstimatedWall < 0 || in.EstimatedAttention < 0 {
		return errors.New("looptrigger: durations cannot be negative")
	}
	if !finiteFloat(in.ExpectedValue) || !finiteFloat(in.ValueFloor) {
		return errors.New("looptrigger: expected_value and value_floor must be finite")
	}
	for _, ref := range in.EvidenceRefs {
		if strings.TrimSpace(ref) == "" {
			return errors.New("looptrigger: evidence reference cannot be blank")
		}
	}
	return nil
}

// Evaluate is pure and applies fail-closed precedence: demand, freshness,
// ownership, capacity, cooldown, value, then deadline/readiness.
func Evaluate(in Input) Receipt {
	loop := strings.TrimSpace(in.Loop)
	eligible := max(0, in.EligibleUnits)
	overlap := max(0, in.OverlapCount)
	offered := max(0, in.OfferedCapacity)
	required := max(0, in.RequiredCapacity)
	oldest := clampDuration(in.OldestAge)
	sourceAge := clampDuration(in.SourceAge)
	maxSourceAge := clampDuration(in.MaxSourceAge)
	sinceLastRun := clampDuration(in.SinceLastRun)
	cooldown := clampDuration(in.Cooldown)
	serviceWindow := clampDuration(in.ServiceWindow)
	estWall := clampDuration(in.EstimatedWall)
	estAttention := clampDuration(in.EstimatedAttention)
	expectedVal, valFloor, nonFiniteVal := sanitizeValues(in.ExpectedValue, in.ValueFloor)
	refs := cleanEvidenceRefs(in.EvidenceRefs)

	late := time.Duration(0)
	if serviceWindow > 0 && oldest > serviceWindow {
		late = oldest - serviceWindow
	}
	r := Receipt{
		Schema:       Schema,
		Loop:         loop,
		ObservedAt:   in.ObservedAt.UTC().Format(time.RFC3339Nano),
		Decision:     Run,
		Reason:       DemandReady,
		Demand:       Demand{eligible, seconds(oldest)},
		Freshness:    Freshness{"FRESH", seconds(sourceAge), seconds(maxSourceAge)},
		Ownership:    Ownership{"FREE", overlap},
		Capacity:     Capacity{offered, required},
		Timing:       Timing{"TIMELY", seconds(sinceLastRun), seconds(cooldown), seconds(serviceWindow), seconds(late)},
		Cost:         Cost{expectedVal, valFloor, seconds(estWall), seconds(estAttention)},
		EvidenceRefs: refs,
	}
	switch {
	case loop == "" || in.ObservedAt.IsZero() || eligible <= 0:
		r.Decision, r.Reason = Skip, NoDemand
	case maxSourceAge > 0 && sourceAge > maxSourceAge:
		r.Decision, r.Reason, r.Freshness.State = Defer, InputStale, "STALE"
	case overlap > 0:
		r.Decision, r.Reason, r.Ownership.State = Merge, AlreadyOwned, "OWNED"
	case required <= 0 || required > offered:
		r.Decision, r.Reason = Defer, NoCapacity
	case sinceLastRun < cooldown:
		r.Decision, r.Reason, r.Timing.State = Defer, Cooldown, "EARLY"
	case nonFiniteVal || expectedVal < valFloor:
		r.Decision, r.Reason = Skip, BelowValueFloor
	case late > 0:
		r.Decision, r.Reason, r.Timing.State = Run, Deadline, "OVERDUE"
	}
	return r
}

func seconds(d time.Duration) int64 { return int64(d / time.Second) }

func clampDuration(d time.Duration) time.Duration {
	if d < 0 {
		return 0
	}
	return d
}

func finiteFloat(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

func sanitizeValues(expected, floor float64) (float64, float64, bool) {
	bad := false
	if !finiteFloat(expected) {
		expected = 0
		bad = true
	}
	if !finiteFloat(floor) {
		floor = 0
		bad = true
	}
	return expected, floor, bad
}

func cleanEvidenceRefs(refs []string) []string {
	if len(refs) == 0 {
		return nil
	}
	out := make([]string, 0, len(refs))
	for _, ref := range refs {
		if t := strings.TrimSpace(ref); t != "" {
			out = append(out, t)
		}
	}
	if len(out) == 0 {
		return nil
	}
	return out
}
