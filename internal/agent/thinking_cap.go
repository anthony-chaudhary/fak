package agent

import (
	"os"
	"strconv"
	"strings"
)

const (
	ThinkingCapEnv           = "FAK_THINKING_CAP"
	ThinkingCapRoutineBudget = 256
	ThinkingCapWorkBudget    = 512
	ThinkingCapMaxTokens     = 1024
)

func ThinkingCapEnabled() bool {
	v := strings.ToLower(strings.TrimSpace(os.Getenv(ThinkingCapEnv)))
	return v == "1" || v == "true" || v == "on"
}

func ThinkingCapBudget(messages []Message) int {
	ta, ok := AssessTranscriptTurn(messages)
	if ok && ta.IsRoutine() && !ta.IsError() {
		return ThinkingCapRoutineBudget
	}
	return ThinkingCapWorkBudget
}

func ThinkingCapSampleOpts(messages []Message) []SampleOpt {
	b := ThinkingCapBudget(messages)
	if n, err := strconv.Atoi(strings.TrimSpace(os.Getenv("FAK_THINKING_CAP_MAX_TOKENS"))); err == nil && n > 0 {
		return []SampleOpt{WithThinkingBudget(b), WithMaxTokens(n)}
	}
	return []SampleOpt{WithThinkingBudget(b), WithMaxTokens(ThinkingCapMaxTokens)}
}
