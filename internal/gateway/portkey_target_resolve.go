package gateway

import (
	"errors"
	"fmt"
)

// TargetStrategy selects how a routing node dispatches across its child targets.
type TargetStrategy string

const (
	StrategySingle      TargetStrategy = "single"
	StrategyFallback    TargetStrategy = "fallback"
	StrategyLoadBalance TargetStrategy = "loadbalance"
)

// TargetConfig holds inherited routing parameters for a target node.
type TargetConfig struct {
	Provider      string            `json:"provider,omitempty"`
	Model         string            `json:"model,omitempty"`
	RetryAttempts *int              `json:"retry_attempts,omitempty"`
	TimeoutMS     *int              `json:"timeout_ms,omitempty"`
	CacheMode     string            `json:"cache_mode,omitempty"`
	Weight        float64           `json:"weight,omitempty"`
	Metadata      map[string]string `json:"metadata,omitempty"`
}

// TargetNode represents a node in a recursive target tree.
type TargetNode struct {
	ID       string         `json:"id"`
	Strategy TargetStrategy `json:"strategy,omitempty"`
	Config   TargetConfig   `json:"config"`
	Targets  []*TargetNode  `json:"targets,omitempty"`
}

// ResolvedTarget is a leaf target with all ancestor configs merged.
type ResolvedTarget struct {
	ID            string
	Provider      string
	Model         string
	RetryAttempts int
	TimeoutMS     int
	CacheMode     string
	Weight        float64
	Metadata      map[string]string
	Path          []string
}

var (
	ErrTargetCycle    = errors.New("gateway: cycle detected in target resolution")
	ErrTargetMaxDepth = errors.New("gateway: max recursion depth exceeded in target resolution")
	ErrNoLeafTargets  = errors.New("gateway: no leaf targets resolved")
)

const defaultMaxTargetDepth = 16

// ResolveTargets flattens a recursive TargetNode tree into ordered leaf targets,
// inheriting parent config fields when child fields are unset.
func ResolveTargets(root *TargetNode) ([]ResolvedTarget, error) {
	if root == nil {
		return nil, ErrNoLeafTargets
	}
	var out []ResolvedTarget
	seen := make(map[string]bool)
	if err := resolveNode(root, TargetConfig{}, nil, seen, 0, &out); err != nil {
		return nil, err
	}
	if len(out) == 0 {
		return nil, ErrNoLeafTargets
	}
	return out, nil
}

func resolveNode(node *TargetNode, inherited TargetConfig, path []string, seen map[string]bool, depth int, out *[]ResolvedTarget) error {
	if depth > defaultMaxTargetDepth {
		return ErrTargetMaxDepth
	}
	if node.ID != "" {
		if seen[node.ID] {
			return fmt.Errorf("%w: %s", ErrTargetCycle, node.ID)
		}
		seen[node.ID] = true
		defer delete(seen, node.ID)
	}

	merged := mergeTargetConfig(inherited, node.Config)
	nextPath := append(append([]string(nil), path...), node.ID)

	if len(node.Targets) == 0 {
		retries := 0
		if merged.RetryAttempts != nil {
			retries = *merged.RetryAttempts
		}
		timeout := 0
		if merged.TimeoutMS != nil {
			timeout = *merged.TimeoutMS
		}
		*out = append(*out, ResolvedTarget{
			ID:            node.ID,
			Provider:      merged.Provider,
			Model:         merged.Model,
			RetryAttempts: retries,
			TimeoutMS:     timeout,
			CacheMode:     merged.CacheMode,
			Weight:        merged.Weight,
			Metadata:      merged.Metadata,
			Path:          nextPath,
		})
		return nil
	}

	for _, child := range node.Targets {
		if child == nil {
			continue
		}
		if err := resolveNode(child, merged, nextPath, seen, depth+1, out); err != nil {
			return err
		}
	}
	return nil
}

func mergeTargetConfig(parent, child TargetConfig) TargetConfig {
	out := parent
	if child.Provider != "" {
		out.Provider = child.Provider
	}
	if child.Model != "" {
		out.Model = child.Model
	}
	if child.RetryAttempts != nil {
		v := *child.RetryAttempts
		out.RetryAttempts = &v
	}
	if child.TimeoutMS != nil {
		v := *child.TimeoutMS
		out.TimeoutMS = &v
	}
	if child.CacheMode != "" {
		out.CacheMode = child.CacheMode
	}
	if child.Weight != 0 {
		out.Weight = child.Weight
	}
	if len(parent.Metadata) > 0 || len(child.Metadata) > 0 {
		meta := make(map[string]string, len(parent.Metadata)+len(child.Metadata))
		for k, v := range parent.Metadata {
			meta[k] = v
		}
		for k, v := range child.Metadata {
			meta[k] = v
		}
		out.Metadata = meta
	}
	return out
}
