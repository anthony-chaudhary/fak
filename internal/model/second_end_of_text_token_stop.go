package model

// EOTStopAction describes the generation state transition for an observed token.
type EOTStopAction int

const (
	// EOTActionContinue indicates a normal non-EOT token.
	EOTActionContinue EOTStopAction = iota
	// EOTActionFirstEOTAllowed indicates the first end-of-text token was observed and allowed.
	EOTActionFirstEOTAllowed
	// EOTActionHardStop indicates the second (or subsequent) end-of-text token triggered a hard stop.
	EOTActionHardStop
)

// SecondEOTStopTracker tracks end-of-text tokens during generation so that
// the first EOT token is allowed per state, and the second EOT triggers a hard stop.
type SecondEOTStopTracker struct {
	eotTokens map[int]bool
	seenCount int
	stopped   bool
}

// NewSecondEOTStopTracker constructs a tracker for the given end-of-text token IDs.
func NewSecondEOTStopTracker(eotTokenIDs ...int) *SecondEOTStopTracker {
	tokens := make(map[int]bool, len(eotTokenIDs))
	for _, id := range eotTokenIDs {
		tokens[id] = true
	}
	return &SecondEOTStopTracker{eotTokens: tokens}
}

// Observe evaluates tokenID and returns the resulting EOTStopAction.
func (t *SecondEOTStopTracker) Observe(tokenID int) EOTStopAction {
	if t.stopped {
		return EOTActionHardStop
	}
	if !t.eotTokens[tokenID] {
		return EOTActionContinue
	}
	t.seenCount++
	if t.seenCount == 1 {
		return EOTActionFirstEOTAllowed
	}
	t.stopped = true
	return EOTActionHardStop
}

// SeenCount returns the number of EOT tokens observed so far.
func (t *SecondEOTStopTracker) SeenCount() int {
	return t.seenCount
}

// Stopped reports whether a hard stop has been triggered.
func (t *SecondEOTStopTracker) Stopped() bool {
	return t.stopped
}

// Reset clears the observed EOT count and stopped state.
func (t *SecondEOTStopTracker) Reset() {
	t.seenCount = 0
	t.stopped = false
}
