package gateway

type LifecycleSignals struct {
	DenyAllConsecutive         int
	DenyAllSameConsecutive     int
	DenyAllSameConsecutiveSeen bool
	ToolFeedbackConsecutive    int
	FakVerbCalls               int
	FakVerbCallsSeen           bool
	HarnessPosture             string
	RelayWouldRotate           bool
	RelayWouldRotateSeen       bool
}

func (s *Server) LifecycleSignalsSnapshot() LifecycleSignals {
	if s == nil || s.metrics == nil {
		return LifecycleSignals{
			DenyAllSameConsecutiveSeen: true,
			FakVerbCallsSeen:           true,
			HarnessPosture:             "block",
		}
	}
	_, deny := s.metrics.denyAllSnapshot()
	same := s.metrics.denyAllSameSnapshot()
	_, feedback := s.metrics.toolFeedbackSnapshot()
	verbs := s.metrics.fakVerbCallsSnapshot()
	coherence := s.metrics.harnessCoherenceSummary()
	return LifecycleSignals{
		DenyAllConsecutive:         int(deny),
		DenyAllSameConsecutive:     int(same),
		DenyAllSameConsecutiveSeen: true,
		ToolFeedbackConsecutive:    int(feedback),
		FakVerbCalls:               int(verbs),
		FakVerbCallsSeen:           true,
		HarnessPosture:             coherence.Posture,
	}
}
