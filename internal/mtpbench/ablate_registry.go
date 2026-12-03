package mtpbench

import (
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
)

// ExactnessClass classifies the numerical equivalence contract of an
// optimization kill-switch.
type ExactnessClass string

const (
	ExactnessBitExact              ExactnessClass = "bit_exact"
	ExactnessNumericallyEquivalent ExactnessClass = "numerically_equivalent"
	ExactnessApproximate           ExactnessClass = "approximate"
)

var (
	// ErrInvalidSwitch is returned when an optimization switch definition is invalid.
	ErrInvalidSwitch = errors.New("mtpbench: invalid optimization switch")
	// ErrDuplicateSwitch is returned when registering a duplicate switch ID or env var.
	ErrDuplicateSwitch = errors.New("mtpbench: duplicate optimization switch")
)

// OptimizationSwitch describes a single runtime optimization kill-switch.
type OptimizationSwitch struct {
	ID             string         `json:"id"`
	EnvVar         string         `json:"env_var"`
	Description    string         `json:"description,omitempty"`
	DefaultEnabled bool           `json:"default_enabled"`
	Exactness      ExactnessClass `json:"exactness_class"`
}

// Validate checks that the OptimizationSwitch has a valid ID, EnvVar, and ExactnessClass.
func (s OptimizationSwitch) Validate() error {
	if strings.TrimSpace(s.ID) == "" {
		return fmt.Errorf("%w: empty switch id", ErrInvalidSwitch)
	}
	if strings.TrimSpace(s.EnvVar) == "" {
		return fmt.Errorf("%w: empty env_var for %q", ErrInvalidSwitch, s.ID)
	}
	switch s.Exactness {
	case ExactnessBitExact, ExactnessNumericallyEquivalent, ExactnessApproximate:
	default:
		return fmt.Errorf("%w: unknown exactness class %q", ErrInvalidSwitch, s.Exactness)
	}
	return nil
}

// AblationArm represents one arm in a leave-one-out N+1 ablation sweep.
type AblationArm struct {
	Name          string            `json:"name"`
	DisabledID    string            `json:"disabled_id,omitempty"`
	Exactness     ExactnessClass    `json:"exactness_class,omitempty"`
	EnvOverrides  map[string]string `json:"env_overrides"`
	EnabledSwitch map[string]bool   `json:"enabled_switches"`
}

// AblationArmResult pairs an AblationArm with its observed window throughput.
type AblationArmResult struct {
	Arm                AblationArm `json:"arm"`
	WindowTokensPerSec float64     `json:"window_tokens_per_second"`
}

// AttributionDelta quantifies the isolated throughput impact of one optimization
// by comparing the all-on arm against the arm with that optimization disabled.
type AttributionDelta struct {
	SwitchID       string         `json:"switch_id"`
	Exactness      ExactnessClass `json:"exactness_class"`
	AllOnTokPerSec float64        `json:"all_on_tokens_per_second"`
	WithoutTokSec  float64        `json:"without_tokens_per_second"`
	DeltaTokPerSec float64        `json:"delta_tokens_per_second"`
	GainPct        float64        `json:"gain_pct"`
}

// AblationRegistry holds registered optimization kill-switches in deterministic
// registration order and builds leave-one-out N+1 ablation arms.
type AblationRegistry struct {
	switches []OptimizationSwitch
	byID     map[string]int
	byEnv    map[string]int
}

// NewAblationRegistry creates an empty AblationRegistry.
func NewAblationRegistry() *AblationRegistry {
	return &AblationRegistry{
		byID:  make(map[string]int),
		byEnv: make(map[string]int),
	}
}

// Register adds an OptimizationSwitch to the registry.
func (r *AblationRegistry) Register(sw OptimizationSwitch) error {
	if r == nil {
		return errors.New("mtpbench: nil ablation registry")
	}
	if err := sw.Validate(); err != nil {
		return err
	}
	if r.byID == nil {
		r.byID = make(map[string]int)
	}
	if r.byEnv == nil {
		r.byEnv = make(map[string]int)
	}
	if _, exists := r.byID[sw.ID]; exists {
		return fmt.Errorf("%w: id %q", ErrDuplicateSwitch, sw.ID)
	}
	if _, exists := r.byEnv[sw.EnvVar]; exists {
		return fmt.Errorf("%w: env_var %q", ErrDuplicateSwitch, sw.EnvVar)
	}
	idx := len(r.switches)
	r.switches = append(r.switches, sw)
	r.byID[sw.ID] = idx
	r.byEnv[sw.EnvVar] = idx
	return nil
}

// Switches returns a copy of all registered switches in registration order.
func (r *AblationRegistry) Switches() []OptimizationSwitch {
	if r == nil {
		return nil
	}
	return slices.Clone(r.switches)
}

// BuildLeaveOneOutArms generates N+1 arms: one "all_on" baseline arm plus N
// arms where each registered optimization is disabled one at a time.
func (r *AblationRegistry) BuildLeaveOneOutArms() ([]AblationArm, error) {
	if r == nil || len(r.switches) == 0 {
		return nil, errors.New("mtpbench: ablation registry has no registered switches")
	}

	baseEnv := make(map[string]string, len(r.switches))
	baseEnabled := make(map[string]bool, len(r.switches))
	for _, sw := range r.switches {
		baseEnv[sw.EnvVar] = "1"
		baseEnabled[sw.ID] = true
	}

	arms := make([]AblationArm, 0, len(r.switches)+1)
	arms = append(arms, AblationArm{
		Name:          "all_on",
		EnvOverrides:  maps.Clone(baseEnv),
		EnabledSwitch: maps.Clone(baseEnabled),
	})

	for _, sw := range r.switches {
		env := maps.Clone(baseEnv)
		enabled := maps.Clone(baseEnabled)
		env[sw.EnvVar] = "0"
		enabled[sw.ID] = false
		arms = append(arms, AblationArm{
			Name:          "without_" + sw.ID,
			DisabledID:    sw.ID,
			Exactness:     sw.Exactness,
			EnvOverrides:  env,
			EnabledSwitch: enabled,
		})
	}
	return arms, nil
}

// ComputeLeaveOneOutAttribution computes the isolated throughput contribution of
// each optimization from the N+1 arm results.
func ComputeLeaveOneOutAttribution(results []AblationArmResult) ([]AttributionDelta, error) {
	var allOn *AblationArmResult
	for i := range results {
		if results[i].Arm.Name == "all_on" && results[i].Arm.DisabledID == "" {
			allOn = &results[i]
			break
		}
	}
	if allOn == nil || allOn.WindowTokensPerSec <= 0 {
		return nil, errors.New("mtpbench: missing valid all_on baseline arm result")
	}

	deltas := make([]AttributionDelta, 0, len(results))
	for _, res := range results {
		if res.Arm.DisabledID == "" {
			continue
		}
		if res.WindowTokensPerSec <= 0 {
			return nil, fmt.Errorf("mtpbench: arm %q has non-positive throughput %v", res.Arm.Name, res.WindowTokensPerSec)
		}
		diff := allOn.WindowTokensPerSec - res.WindowTokensPerSec
		gainPct := (diff / res.WindowTokensPerSec) * 100.0
		deltas = append(deltas, AttributionDelta{
			SwitchID:       res.Arm.DisabledID,
			Exactness:      res.Arm.Exactness,
			AllOnTokPerSec: allOn.WindowTokensPerSec,
			WithoutTokSec:  res.WindowTokensPerSec,
			DeltaTokPerSec: diff,
			GainPct:        gainPct,
		})
	}
	return deltas, nil
}
