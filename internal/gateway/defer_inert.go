package gateway

const deferInertMinTurns = 3

func (s AdjudicationSummary) DeferAttempts() uint64 {
	return s.DeferColdTurns + s.DeferStandDownTurns
}

func (s AdjudicationSummary) DeferEnabledButInert() bool {
	return s.DeferColdCount == 0 && s.DeferAttempts() >= deferInertMinTurns
}
