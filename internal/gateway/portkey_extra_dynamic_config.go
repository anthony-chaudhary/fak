package gateway

import (
	"errors"
	"fmt"
	"strings"
)

// ProviderFamilyConfig describes a model-family-specific configuration under a
// multi-model provider host.
type ProviderFamilyConfig struct {
	Family      string
	EndpointFmt string
	SupportsSys bool
	MaxTokens   int
}

// ErrUnknownModelFamily is returned when no dynamic provider config matches.
var ErrUnknownModelFamily = errors.New("gateway: unknown provider model family")

// DynamicProviderSelector resolves model-family configs by prefix match.
type DynamicProviderSelector struct {
	entries []familyEntry
}

type familyEntry struct {
	prefix string
	cfg    ProviderFamilyConfig
}

// NewDynamicProviderSelector constructs a selector from prefix-to-config pairs.
func NewDynamicProviderSelector(prefixes map[string]ProviderFamilyConfig) *DynamicProviderSelector {
	entries := make([]familyEntry, 0, len(prefixes))
	for p, c := range prefixes {
		entries = append(entries, familyEntry{prefix: strings.ToLower(p), cfg: c})
	}
	return &DynamicProviderSelector{entries: entries}
}

// SelectConfig returns the ProviderFamilyConfig matching modelID by longest prefix.
func (s *DynamicProviderSelector) SelectConfig(modelID string) (ProviderFamilyConfig, error) {
	m := strings.ToLower(strings.TrimSpace(modelID))
	var best *familyEntry
	for i := range s.entries {
		e := &s.entries[i]
		if strings.HasPrefix(m, e.prefix) {
			if best == nil || len(e.prefix) > len(best.prefix) {
				best = e
			}
		}
	}
	if best == nil {
		return ProviderFamilyConfig{}, fmt.Errorf("%w: %s", ErrUnknownModelFamily, modelID)
	}
	return best.cfg, nil
}
