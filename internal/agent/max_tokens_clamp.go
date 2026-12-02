package agent

import (
	"fmt"
	"log"
)

// Clamp sources recorded for every output-token ceiling that passes the window
// choke point. "fits" means the caller's ceiling already fit; "window" means it
// was reduced to the room left after the prompt; "window_unknown" means no
// context window was known, so the ceiling was passed through unbounded and that
// fact is recorded rather than silently assumed safe.
const (
	maxTokensClampFits          = "fits"
	maxTokensClampWindow        = "window"
	maxTokensClampWindowUnknown = "window_unknown"
)

// defaultUnsetOutputTokens mirrors the Anthropic adapter's default when a caller
// leaves max_tokens unset (the API requires a value).
const defaultUnsetOutputTokens = 1024

// clampOutputTokensToWindow is the single choke point that bounds an output-token
// ceiling by the context window: effective = min(maxTokens, window - promptTokens).
//
//   - window <= 0 returns the ceiling unchanged with source window_unknown.
//   - An unset ceiling (<= 0) is treated as the adapter default, then bounded.
//   - When the prompt alone fills the window (no room for one output token),
//     it returns ErrContextOverflow rather than clamping to an unusable value.
func clampOutputTokensToWindow(maxTokens, window, promptTokens int) (int, string, error) {
	if window <= 0 {
		return maxTokens, maxTokensClampWindowUnknown, nil
	}
	if promptTokens < 0 {
		promptTokens = 0
	}
	room := window - promptTokens
	if room < 1 {
		return 0, maxTokensClampWindow, fmt.Errorf("%w: prompt tokens %d fill context window %d",
			ErrContextOverflow, promptTokens, window)
	}
	requested := maxTokens
	if requested <= 0 {
		requested = defaultUnsetOutputTokens
	}
	if requested <= room {
		return maxTokens, maxTokensClampFits, nil
	}
	return room, maxTokensClampWindow, nil
}

// logMaxTokensClamp records a non-fitting clamp decision. Unknown windows are
// logged too, so an unbounded request is visible in the operator log.
func logMaxTokensClamp(source string, requested, effective, window, promptTokens int) {
	if source == maxTokensClampFits {
		return
	}
	log.Printf("max_tokens clamp: clamp_source=%s max_tokens %d -> %d (prompt_tokens=%d context_window=%d)",
		source, requested, effective, promptTokens, window)
}
