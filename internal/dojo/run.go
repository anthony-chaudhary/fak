package dojo

import (
	"fmt"
	"sort"
	"sync"
)

// run.go holds the environment/lever contract and the pure orchestration that
// turns (scenarios x levers) into scored episodes. A Scenario is the workload
// (an offline corpus of real transcripts today, a live feed later); a Lever is
// one optimization under test that declares a theory and measures reality over a
// scenario. The concrete levers (which read transcripts) live in the
// cmd/fak/dojo.go shell — this file stays pure so the loop is unit-testable with
// fake levers.

// Scenario is a workload the gym runs a lever against. Offline mode replays a
// corpus of recorded transcripts (deterministic, hardware-free, CI-able); the
// live mode (a running session feed) is the same shape with a different source.
type Scenario struct {
	Name   string `json:"name"`
	Mode   string `json:"mode"`   // "offline" (replay corpus) | "live" (future)
	Corpus string `json:"corpus"` // directory of transcripts, for offline mode
	Note   string `json:"note"`
}

// ScoredInput is one (prediction, outcome) pair a lever emits for one metric: the
// theory it declared and the billed reality it measured. Run scores it.
type ScoredInput struct {
	Prediction Prediction `json:"prediction"`
	Outcome    Outcome    `json:"outcome"`
}

// Lever is one optimization under test. Episodes runs it against a scenario and
// returns one ScoredInput per metric it scores (a single lever can score several
// metrics — e.g. posture accuracy AND cold-cost calibration). A lever that
// produced no comparable metric on this scenario returns an empty slice, not an
// error.
type Lever interface {
	Name() string
	Episodes(s Scenario) ([]ScoredInput, error)
}

var (
	leverRegistryMu sync.RWMutex
	leverRegistry   = map[string]Lever{}
)

// RegisterLever registers a Lever in the package-level registry so it is recognized
// across the dojo gym. It panics on a nil lever, an empty name, or a duplicate name.
func RegisterLever(l Lever) Lever {
	if l == nil {
		panic("dojo: cannot register nil lever")
	}
	name := l.Name()
	if name == "" {
		panic("dojo: cannot register lever with empty name")
	}
	leverRegistryMu.Lock()
	defer leverRegistryMu.Unlock()
	if _, exists := leverRegistry[name]; exists {
		panic("dojo: lever already registered: " + name)
	}
	leverRegistry[name] = l
	return l
}

// LookupLever retrieves a registered Lever by name.
func LookupLever(name string) (Lever, bool) {
	leverRegistryMu.RLock()
	defer leverRegistryMu.RUnlock()
	l, ok := leverRegistry[name]
	return l, ok
}

// RegisteredLevers returns all registered levers sorted by name.
func RegisteredLevers() []Lever {
	leverRegistryMu.RLock()
	defer leverRegistryMu.RUnlock()
	res := make([]Lever, 0, len(leverRegistry))
	for _, l := range leverRegistry {
		res = append(res, l)
	}
	sort.Slice(res, func(i, j int) bool {
		return res[i].Name() < res[j].Name()
	})
	return res
}

// RunError records a lever that failed to run against a scenario, so a single
// broken lever degrades to a recorded error rather than aborting the whole run.
type RunError struct {
	Lever    string `json:"lever"`
	Scenario string `json:"scenario"`
	Err      string `json:"err"`
}

// Run drives every lever over every scenario and scores each emitted input into
// an episode. It is deterministic in scenario-then-lever order and total: a
// lever error is collected (never fatal), and a lever with nothing comparable
// simply contributes no episodes.
func Run(scenarios []Scenario, levers []Lever, band CalibBand) ([]Episode, []RunError) {
	var episodes []Episode
	var errs []RunError
	for _, s := range scenarios {
		for _, lv := range levers {
			ins, err := lv.Episodes(s)
			if err != nil {
				errs = append(errs, RunError{Lever: lv.Name(), Scenario: s.Name, Err: err.Error()})
				continue
			}
			for _, in := range ins {
				episodes = append(episodes, Score(s.Name, in.Prediction, in.Outcome, band))
			}
		}
	}
	return episodes, errs
}

// LoopDecision is the automated KEEP/REVERT verdict emitted by the dojo loop gate.
type LoopDecision string

const (
	DecisionKeep   LoopDecision = "KEEP"
	DecisionRevert LoopDecision = "REVERT"
)

// RunGateResult records the automated FoldCalibrable KEEP/REVERT decision for a
// candidate dojo run against a baseline episode slice, with no plan-mode scaffold.
type RunGateResult struct {
	Decision  LoopDecision `json:"decision"`
	Kept      bool         `json:"kept"`
	Baseline  FoldResult   `json:"baseline"`
	Candidate FoldResult   `json:"candidate"`
	Delta     float64      `json:"delta"`
	EstDelta  float64      `json:"estimate_delta"`
	Reason    string       `json:"reason"`
	Episodes  []Episode    `json:"episodes,omitempty"`
	Errors    []RunError   `json:"errors,omitempty"`
}

// EvaluateKeepRevert applies the automated FoldCalibrable KEEP/REVERT gate:
// any non-floor estimate regression, floor-breach regression, or non-improving
// fold auto-reverts to baseline.
func EvaluateKeepRevert(baseline, candidate []Episode) RunGateResult {
	baseFold := FoldCalibrable(baseline)
	candFold := FoldCalibrable(candidate)
	delta := candFold.Value - baseFold.Value
	estDelta := candFold.EstimateMeanCalibErr - baseFold.EstimateMeanCalibErr

	res := RunGateResult{
		Baseline:  baseFold,
		Candidate: candFold,
		Delta:     delta,
		EstDelta:  estDelta,
		Episodes:  baseline,
	}

	switch {
	case candFold.Measured == 0 || candFold.EstimateCount == 0:
		res.Decision = DecisionRevert
		res.Reason = "REVERT: candidate produced no measured non-floor estimates; retaining baseline"
	case candFold.FloorBreachErr > baseFold.FloorBreachErr:
		res.Decision = DecisionRevert
		res.Reason = fmt.Sprintf("REVERT: floor breach regressed %.4g -> %.4g; auto-reverted to baseline", baseFold.FloorBreachErr, candFold.FloorBreachErr)
	case baseFold.Measured == 0:
		if candFold.FloorBreachErr > 0 {
			res.Decision = DecisionRevert
			res.Reason = fmt.Sprintf("REVERT: initial baseline has floor breach %.4g", candFold.FloorBreachErr)
		} else {
			res.Decision = DecisionKeep
			res.Kept = true
			res.Episodes = candidate
			res.Reason = "KEEP: initial measured baseline admitted with zero floor breach"
		}
	case baseFold.EstimateCount > 0 && candFold.EstimateMeanCalibErr > baseFold.EstimateMeanCalibErr:
		res.Decision = DecisionRevert
		res.Reason = fmt.Sprintf("REVERT: non-floor FoldCalibrable regressed %.4g -> %.4g (delta %+.4g); auto-reverted to baseline", baseFold.EstimateMeanCalibErr, candFold.EstimateMeanCalibErr, estDelta)
	case candFold.Value >= baseFold.Value:
		res.Decision = DecisionRevert
		res.Reason = fmt.Sprintf("REVERT: FoldCalibrable did not strictly improve (%.4g -> %.4g, delta %+.4g); retaining baseline", baseFold.Value, candFold.Value, delta)
	default:
		res.Decision = DecisionKeep
		res.Kept = true
		res.Episodes = candidate
		res.Reason = fmt.Sprintf("KEEP: non-floor FoldCalibrable improved %.4g -> %.4g (delta %+.4g)", baseFold.EstimateMeanCalibErr, candFold.EstimateMeanCalibErr, estDelta)
	}
	return res
}

// RunWithGate executes levers across scenarios and gates the resulting episodes
// through EvaluateKeepRevert so non-floor FoldCalibrable regressions or runner
// errors auto-revert to baseline without plan-mode scaffolds.
func RunWithGate(scenarios []Scenario, levers []Lever, band CalibBand, baseline []Episode) RunGateResult {
	candEpisodes, errs := Run(scenarios, levers, band)
	if len(errs) > 0 {
		baseFold := FoldCalibrable(baseline)
		candFold := FoldCalibrable(candEpisodes)
		return RunGateResult{
			Decision:  DecisionRevert,
			Kept:      false,
			Baseline:  baseFold,
			Candidate: candFold,
			Delta:     candFold.Value - baseFold.Value,
			EstDelta:  candFold.EstimateMeanCalibErr - baseFold.EstimateMeanCalibErr,
			Reason:    fmt.Sprintf("REVERT: %d lever error(s) during run; retaining baseline", len(errs)),
			Episodes:  baseline,
			Errors:    errs,
		}
	}
	return EvaluateKeepRevert(baseline, candEpisodes)
}
