package gateway

const upgradeNeverFiredMinTurns = 3

func (s AdjudicationSummary) TTLUpgradeAttempts() uint64 {
	n := s.CacheTTLUpgraded
	for _, c := range s.CacheTTLUpgradeReasons {
		n += c
	}
	return n
}

func (s AdjudicationSummary) UpgradeNeverFired() bool {
	return s.CacheTTLUpgraded == 0 && s.TTLUpgradeAttempts() >= upgradeNeverFiredMinTurns
}
