package enginekit

import (
	"errors"
	"fmt"
	"slices"
)

// SensorReading captures runtime telemetry fed into the cybernetics controller.
type SensorReading struct {
	TauMsPerTok   float64 `json:"tau_ms_per_tok"`
	FSpecMsPerTok float64 `json:"f_spec_ms_per_tok"`
	TTFTMs        float64 `json:"ttft_ms"`
	KVPressure    float64 `json:"kv_pressure"`
	ErrorRate     float64 `json:"error_rate"`
	QueueDepth    int     `json:"queue_depth"`
	Step          int     `json:"step"`
}

// ControlState represents the current operating point of the engine.
type ControlState struct {
	BatchSize      int    `json:"batch_size"`
	DraftDepth     int    `json:"draft_depth"`
	KVTier         string `json:"kv_tier"`
	MaxConcurrency int    `json:"max_concurrency"`
}

// ControlAction represents a proposed adjustment emitted by a cybernetics controller.
type ControlAction struct {
	BatchSize      int    `json:"batch_size"`
	DraftDepth     int    `json:"draft_depth"`
	KVTier         string `json:"kv_tier"`
	MaxConcurrency int    `json:"max_concurrency"`
	Reason         string `json:"reason,omitempty"`
}

// ControlGuardrails bounds every cybernetics control action.
type ControlGuardrails struct {
	Enabled              bool     `json:"enabled"`
	MinBatchSize         int      `json:"min_batch_size"`
	MaxBatchSize         int      `json:"max_batch_size"`
	MinDraftDepth        int      `json:"min_draft_depth"`
	MaxDraftDepth        int      `json:"max_draft_depth"`
	MinConcurrency       int      `json:"min_concurrency"`
	MaxConcurrency       int      `json:"max_concurrency"`
	AllowedKVTIers       []string `json:"allowed_kv_tiers,omitempty"`
	CooldownSteps        int      `json:"cooldown_steps"`
	HysteresisPct        float64  `json:"hysteresis_pct"`
	RollbackOnRegression bool     `json:"rollback_on_regression"`
}

// CyberneticsPolicy configures closed-loop control for the engine.
type CyberneticsPolicy struct {
	Enabled    bool              `json:"enabled"`
	Mode       string            `json:"mode,omitempty"`
	Guardrails ControlGuardrails `json:"guardrails"`
	Objective  string            `json:"objective,omitempty"`
}

// ClampAction enforces ControlGuardrails on a proposed ControlAction.
// When guardrails are disabled, action is returned unchanged.
func ClampAction(action ControlAction, g ControlGuardrails) ControlAction {
	if !g.Enabled {
		return action
	}
	if action.BatchSize < g.MinBatchSize {
		action.BatchSize = g.MinBatchSize
	}
	if g.MaxBatchSize > 0 && action.BatchSize > g.MaxBatchSize {
		action.BatchSize = g.MaxBatchSize
	}
	if action.DraftDepth < g.MinDraftDepth {
		action.DraftDepth = g.MinDraftDepth
	}
	if g.MaxDraftDepth >= g.MinDraftDepth && action.DraftDepth > g.MaxDraftDepth {
		action.DraftDepth = g.MaxDraftDepth
	}
	if action.MaxConcurrency < g.MinConcurrency {
		action.MaxConcurrency = g.MinConcurrency
	}
	if g.MaxConcurrency > 0 && action.MaxConcurrency > g.MaxConcurrency {
		action.MaxConcurrency = g.MaxConcurrency
	}
	if len(g.AllowedKVTIers) > 0 && !slices.Contains(g.AllowedKVTIers, action.KVTier) {
		action.KVTier = g.AllowedKVTIers[0]
	}
	return action
}

// ValidateGuardrails checks that enabled guardrails have coherent min/max bounds
// and positive cooldown/hysteresis parameters.
func ValidateGuardrails(g ControlGuardrails) error {
	if !g.Enabled {
		return nil
	}
	if g.MinBatchSize < 0 || g.MaxBatchSize <= 0 || g.MinBatchSize > g.MaxBatchSize {
		return &Error{
			Code: CodeInvalid,
			Op:   "cybernetics.guardrails",
			Err:  fmt.Errorf("invalid batch size bounds [%d, %d]", g.MinBatchSize, g.MaxBatchSize),
		}
	}
	if g.MinDraftDepth < 0 || g.MaxDraftDepth < g.MinDraftDepth {
		return &Error{
			Code: CodeInvalid,
			Op:   "cybernetics.guardrails",
			Err:  fmt.Errorf("invalid draft depth bounds [%d, %d]", g.MinDraftDepth, g.MaxDraftDepth),
		}
	}
	if g.MinConcurrency < 0 || g.MaxConcurrency <= 0 || g.MinConcurrency > g.MaxConcurrency {
		return &Error{
			Code: CodeInvalid,
			Op:   "cybernetics.guardrails",
			Err:  fmt.Errorf("invalid concurrency bounds [%d, %d]", g.MinConcurrency, g.MaxConcurrency),
		}
	}
	if g.CooldownSteps <= 0 {
		return &Error{
			Code: CodeInvalid,
			Op:   "cybernetics.guardrails",
			Err:  errors.New("cooldown_steps must be positive when guardrails are enabled"),
		}
	}
	if g.HysteresisPct <= 0 {
		return &Error{
			Code: CodeInvalid,
			Op:   "cybernetics.guardrails",
			Err:  errors.New("hysteresis_pct must be positive when guardrails are enabled"),
		}
	}
	return nil
}
