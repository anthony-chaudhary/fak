package cohortbatch

import (
	"fmt"
	"sync"
)

const (
	defaultWatchMinPromptTokens = 4096
	defaultWatchAlertAfter      = 2
	defaultWatchAlertEvery      = 10
	defaultWatchHint            = "default multi-turn usage is re-prefilling every turn from scratch; check prefix cache sizing, reuse mode, or dynamic prompt/tool jitter"
)

// PrefixHitWatch tracks consecutive large prompts with zero cached prefix
// tokens and emits a rate-limited red-flag alert on the AlertAfter-th miss and
// every AlertEvery misses thereafter. Its zero value is ready to use with
// defaults (MinPromptTokens=4096, AlertAfter=2, AlertEvery=10).
type PrefixHitWatch struct {
	mu              sync.Mutex
	streak          int
	MinPromptTokens int
	AlertAfter      int
	AlertEvery      int
	Hint            string
}

// Observe records one completed turn's prompt and cached-prefix token counts.
// A non-empty return value is a rate-limited red-flag alert string.
func (w *PrefixHitWatch) Observe(promptTokens, cachedTokens int, cacheEnabled bool) string {
	w.mu.Lock()
	defer w.mu.Unlock()
	if cachedTokens > 0 {
		w.streak = 0
		return ""
	}
	minPrompt := w.MinPromptTokens
	if minPrompt <= 0 {
		minPrompt = defaultWatchMinPromptTokens
	}
	if promptTokens < minPrompt {
		return ""
	}
	alertAfter := w.AlertAfter
	if alertAfter <= 0 {
		alertAfter = defaultWatchAlertAfter
	}
	alertEvery := w.AlertEvery
	if alertEvery <= 0 {
		alertEvery = defaultWatchAlertEvery
	}
	hint := w.Hint
	if hint == "" {
		hint = defaultWatchHint
	}
	w.streak++
	if w.streak == alertAfter || (w.streak > alertAfter && (w.streak-alertAfter)%alertEvery == 0) {
		return fmt.Sprintf("RED FLAG: kv_prefix_zero_hit_streak turns=%d last_prompt_tokens=%d batch_prefix_cache=%t — %s", w.streak, promptTokens, cacheEnabled, hint)
	}
	return ""
}
