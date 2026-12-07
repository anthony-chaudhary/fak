package agent

import "log"

// windowHistoryResidentSharePercent is the share of the room left after the
// output and tool-definition reserve that conversation history may occupy
// before the oldest middle turns are compacted. Matches the native path's
// NativeCompactResidentSharePercent so both layers agree on one doctrine: the
// advertised window is a hard cap, not a target.
const windowHistoryResidentSharePercent = NativeCompactResidentSharePercent

// historyBudgetForWindow derives the resident-history token budget from a
// model's advertised context window. It returns 0 (no compaction) when the
// window is unknown, so planners without a window behave exactly as before.
// The reserve is the output ceiling (default adapter ceiling when unset), the
// local reply headroom and the tool definitions, so history never crowds out
// the reply the clamp promises.
func historyBudgetForWindow(window, maxTokens, toolDefTokens int) int {
	if window <= 0 {
		return 0
	}
	if maxTokens <= 0 {
		maxTokens = defaultUnsetOutputTokens
	}
	room := window - maxTokens - localReplyReserveTokens - toolDefTokens
	if room <= 0 {
		return 0
	}
	return room * windowHistoryResidentSharePercent / 100
}

// compactHistoryToWindow bounds the outbound conversation by the planner's
// advertised context window (the one the max_tokens clamp already uses). The
// agent keeps the whole conversation client-side and re-sends it every turn;
// without this the transcript grows until the backend answers 400
// context_length_exceeded. A per-request WithCompactHistoryBudget override
// wins; an unknown window (0) leaves the messages untouched.
func (p *HTTPPlanner) compactHistoryToWindow(messages []Message, tools []ToolDef, sp SampleParams) []Message {
	budget := 0
	if sp.CompactHistoryBudget != nil && *sp.CompactHistoryBudget > 0 {
		budget = *sp.CompactHistoryBudget
	} else {
		maxTokens := p.MaxTokens
		if sp.MaxTokens != nil && *sp.MaxTokens > 0 {
			maxTokens = *sp.MaxTokens
		}
		if p.MaxTokensCap > 0 && maxTokens > p.MaxTokensCap {
			maxTokens = p.MaxTokensCap
		}
		budget = historyBudgetForWindow(p.ContextWindow, maxTokens, estimateToolDefTokens(tools))
	}
	if budget <= 0 {
		return messages
	}
	compacted, outcome := CompactMessagesWithOptions(messages, CompactOptions{Budget: budget})
	if outcome.Reason == CompactReasonNone && outcome.Dropped > 0 {
		log.Printf("history compact: budget=%d context_window=%d dropped_messages=%d shed_tokens=%d",
			budget, p.ContextWindow, outcome.Dropped, outcome.ShedTokens)
		return compacted
	}
	return messages
}
