package model

import (
	"fmt"
	"os"
	"strconv"
	"strings"
)

const (
	// EnvHalogenIndexerBudget configures the indexer token budget.
	EnvHalogenIndexerBudget = "HALOGEN_INDEXER_BUDGET"

	// DefaultIndexerBudget is the default indexer budget when unset.
	DefaultIndexerBudget = 2048

	// MinIndexerBudget is the minimum allowed indexer budget.
	MinIndexerBudget = 2048

	// MaxIndexerBudget is the maximum allowed indexer budget.
	MaxIndexerBudget = 8192

	// IndexerBudgetAlignment is the required alignment for the indexer budget.
	IndexerBudgetAlignment = 16
)

// NormalizeIndexerBudget clamps raw to [MinIndexerBudget, MaxIndexerBudget]
// and rounds down to a multiple of IndexerBudgetAlignment.
// Non-positive inputs resolve to DefaultIndexerBudget.
func NormalizeIndexerBudget(raw int) int {
	if raw <= 0 {
		return DefaultIndexerBudget
	}
	v := raw
	if v < MinIndexerBudget {
		v = MinIndexerBudget
	}
	if v > MaxIndexerBudget {
		v = MaxIndexerBudget
	}
	return (v / IndexerBudgetAlignment) * IndexerBudgetAlignment
}

// ResolveIndexerBudget reads HALOGEN_INDEXER_BUDGET via lookupEnv and returns
// the normalized budget. When unset or blank, DefaultIndexerBudget is returned.
func ResolveIndexerBudget(lookupEnv func(string) (string, bool)) (int, error) {
	if lookupEnv == nil {
		return DefaultIndexerBudget, nil
	}
	raw, ok := lookupEnv(EnvHalogenIndexerBudget)
	if !ok {
		return DefaultIndexerBudget, nil
	}
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return DefaultIndexerBudget, nil
	}
	parsed, err := strconv.Atoi(trimmed)
	if err != nil {
		return DefaultIndexerBudget, fmt.Errorf("invalid %s=%q: %w", EnvHalogenIndexerBudget, raw, err)
	}
	return NormalizeIndexerBudget(parsed), nil
}

// IndexerBudgetFromEnv resolves the indexer budget from process environment variables.
func IndexerBudgetFromEnv() (int, error) {
	return ResolveIndexerBudget(os.LookupEnv)
}
