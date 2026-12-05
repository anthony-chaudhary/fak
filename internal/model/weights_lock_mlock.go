package model

import (
	"fmt"
	"os"
	"strings"
)

const EnvWeightsLock = "FAK_WEIGHTS_LOCK"

// WeightsLockMode controls how mlock budget or OS lock failures are handled.
type WeightsLockMode string

const (
	WeightsLockOff    WeightsLockMode = "off"
	WeightsLockWarn   WeightsLockMode = "warn"
	WeightsLockStrict WeightsLockMode = "strict"
)

// WeightsLockPolicy defines the mlock enforcement mode and registration budget in bytes.
type WeightsLockPolicy struct {
	Mode        WeightsLockMode
	BudgetBytes int64 // <= 0 means unlimited
}

// WeightsLockDecision captures the outcome of evaluating a weights mlock request.
type WeightsLockDecision struct {
	Mode          WeightsLockMode
	AttemptMlock  bool
	WithinBudget  bool
	RequiredBytes int64
	BudgetBytes   int64
	Warning       string
	Allowed       bool
}

func ParseWeightsLockMode(raw string) (WeightsLockMode, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", "off", "0", "false":
		return WeightsLockOff, nil
	case "warn", "soft", "1", "true":
		return WeightsLockWarn, nil
	case "strict", "hard", "require":
		return WeightsLockStrict, nil
	default:
		return "", fmt.Errorf("invalid %s value %q: expected off, warn, or strict", EnvWeightsLock, raw)
	}
}

func WeightsLockModeFromEnv(getenv func(string) string) (WeightsLockMode, error) {
	if getenv == nil {
		getenv = os.Getenv
	}
	return ParseWeightsLockMode(getenv(EnvWeightsLock))
}

// EvaluateWeightsLock checks the registration budget and any mlock error under the policy mode.
func EvaluateWeightsLock(policy WeightsLockPolicy, requiredBytes int64, mlockErr error) (WeightsLockDecision, error) {
	if requiredBytes < 0 {
		return WeightsLockDecision{}, fmt.Errorf("requiredBytes must be non-negative, got %d", requiredBytes)
	}
	mode := policy.Mode
	if mode == "" {
		mode = WeightsLockOff
	}

	decision := WeightsLockDecision{
		Mode:          mode,
		RequiredBytes: requiredBytes,
		BudgetBytes:   policy.BudgetBytes,
		WithinBudget:  policy.BudgetBytes <= 0 || requiredBytes <= policy.BudgetBytes,
	}

	if mode == WeightsLockOff {
		decision.Allowed = true
		return decision, nil
	}

	if !decision.WithinBudget {
		msg := fmt.Sprintf("weights mlock request (%d bytes) exceeds registration budget (%d bytes)", requiredBytes, policy.BudgetBytes)
		if mode == WeightsLockStrict {
			decision.Allowed = false
			return decision, fmt.Errorf("%s", msg)
		}
		decision.Allowed = true
		decision.Warning = msg
		return decision, nil
	}

	decision.AttemptMlock = true
	if mlockErr != nil {
		if mode == WeightsLockStrict {
			decision.Allowed = false
			return decision, fmt.Errorf("weights mlock failed in strict mode: %w", mlockErr)
		}
		decision.Allowed = true
		decision.Warning = fmt.Sprintf("weights mlock failed (continuing in warn mode): %v", mlockErr)
		return decision, nil
	}

	decision.Allowed = true
	return decision, nil
}
