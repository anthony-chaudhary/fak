package main

import (
	"fmt"
	"strings"
)

// serveDefaultReasoningEffortEnv is the env fallback for --default-reasoning-effort.
const serveDefaultReasoningEffortEnv = "FAK_DEFAULT_REASONING_EFFORT"

// resolveServeDefaultReasoningEffort returns the normalised server default
// effort. The flag wins over the env fallback; empty means no default.
func resolveServeDefaultReasoningEffort(flagValue string, getenv func(string) string) (string, error) {
	raw := strings.TrimSpace(flagValue)
	if raw == "" {
		raw = strings.TrimSpace(getenv(serveDefaultReasoningEffortEnv))
	}
	if raw == "" {
		return "", nil
	}
	effort := strings.ToLower(raw)
	switch effort {
	case "none", "minimal", "low", "medium", "high", "xhigh", "max":
		return effort, nil
	}
	return "", fmt.Errorf("--default-reasoning-effort: %q, want one of none|minimal|low|medium|high|xhigh|max", raw)
}
