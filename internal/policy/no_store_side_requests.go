package policy

import (
	"fmt"
	"strings"
)

// PromptCachePolicyKey is the request/parameter key controlling prompt cache storage.
const PromptCachePolicyKey = "prompt_cache_policy"

// PromptCachePolicy defines how prompt cache reads and writes behave for a request.
type PromptCachePolicy string

const (
	PromptCacheDefault PromptCachePolicy = "default"
	PromptCacheNoStore PromptCachePolicy = "no_store"
	PromptCacheBypass  PromptCachePolicy = "bypass"
)

// CacheAccessDecision records whether cache lookups and cache insertions are permitted.
type CacheAccessDecision struct {
	Policy     PromptCachePolicy
	AllowRead  bool
	AllowWrite bool
}

// ParsePromptCachePolicy parses a raw prompt_cache_policy value.
func ParsePromptCachePolicy(raw string) (PromptCachePolicy, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", "default", "read_write":
		return PromptCacheDefault, nil
	case "no_store":
		return PromptCacheNoStore, nil
	case "bypass", "no_cache":
		return PromptCacheBypass, nil
	default:
		return "", fmt.Errorf("unknown %s=%q", PromptCachePolicyKey, raw)
	}
}

// EvaluatePromptCacheAccess returns the read/write permissions for policy.
// Under no_store, cache read hits remain allowed while new cache writes are suppressed.
func EvaluatePromptCacheAccess(policy PromptCachePolicy) (CacheAccessDecision, error) {
	switch policy {
	case "", PromptCacheDefault:
		return CacheAccessDecision{Policy: PromptCacheDefault, AllowRead: true, AllowWrite: true}, nil
	case PromptCacheNoStore:
		return CacheAccessDecision{Policy: PromptCacheNoStore, AllowRead: true, AllowWrite: false}, nil
	case PromptCacheBypass:
		return CacheAccessDecision{Policy: PromptCacheBypass, AllowRead: false, AllowWrite: false}, nil
	default:
		return CacheAccessDecision{}, fmt.Errorf("unknown %s=%q", PromptCachePolicyKey, policy)
	}
}

// ResolvePromptCacheAccess parses raw and evaluates its cache access decision.
func ResolvePromptCacheAccess(raw string) (CacheAccessDecision, error) {
	p, err := ParsePromptCachePolicy(raw)
	if err != nil {
		return CacheAccessDecision{}, err
	}
	return EvaluatePromptCacheAccess(p)
}
