package gateway

import "encoding/json"

const maxResetHealthSessions = 8192

const resetHealthWindow = 8

const neverResetSentinel = 1 << 30

type sessionResetHealth struct {
	observedTurns   int  // compacted turns seen for this session (the ResetScore warmup gate)
	turnsSinceReset int  // turns since this session last reset (neverResetSentinel until it has)
	hasSignal       bool // a provider reported non-zero prompt/cache counters on some observed turn

	ring         [resetHealthWindow]resetTurnTokens
	count        int // turns pushed (caps at resetHealthWindow once full)
	next         int // next ring slot to overwrite (circular)
	sumCacheRead int
	sumInput     int
	sumCreation  int
}

// resetTurnTokens is one compacted turn's OBSERVED prompt-token split, relayed from the provider.
type resetTurnTokens struct {
	cacheRead int
	input     int
	creation  int
}

func (h *sessionResetHealth) push(t resetTurnTokens) {
	if h.count == resetHealthWindow {
		old := h.ring[h.next]
		h.sumCacheRead -= old.cacheRead
		h.sumInput -= old.input
		h.sumCreation -= old.creation
	} else {
		h.count++
	}
	h.ring[h.next] = t
	h.sumCacheRead += t.cacheRead
	h.sumInput += t.input
	h.sumCreation += t.creation
	h.next = (h.next + 1) % resetHealthWindow
}

func (h *sessionResetHealth) state() CacheHealthState {
	total := h.sumCacheRead + h.sumInput + h.sumCreation
	ratio := 0.0
	if total > 0 {
		ratio = float64(h.sumCacheRead) / float64(total)
	}
	return CacheHealthState{
		ObservedTurns:     h.observedTurns,
		RecentReadRatio:   ratio,
		HasProviderSignal: h.hasSignal,
		ProviderIdleHint:  false, // no provider exposes a TTL/idle hint today; leave it off
		TurnsSinceReset:   h.turnsSinceReset,
	}
}

func (s *Server) resetHealthForLocked(trace string) *sessionResetHealth {
	if trace == "" {
		return nil
	}
	if s.resetHealth == nil {
		s.resetHealth = make(map[string]*sessionResetHealth)
	}
	if h, ok := s.resetHealth[trace]; ok {
		return h
	}
	if len(s.resetHealth) >= maxResetHealthSessions {
		s.resetHealth = make(map[string]*sessionResetHealth) // generational reset, like sessionPlanners
	}
	h := &sessionResetHealth{turnsSinceReset: neverResetSentinel}
	s.resetHealth[trace] = h
	return h
}

func (s *Server) observeResetHealth(trace string, input, cacheRead, creation int) (ResetDecision, CacheHealthState) {
	if s == nil || trace == "" {
		return ResetDecision{Reason: ResetReasonUnknown}, CacheHealthState{}
	}
	s.resetHealthMu.Lock()
	h := s.resetHealthForLocked(trace)
	if h == nil {
		s.resetHealthMu.Unlock()
		return ResetDecision{Reason: ResetReasonUnknown}, CacheHealthState{}
	}
	h.observedTurns++
	if h.turnsSinceReset < neverResetSentinel {
		h.turnsSinceReset++
	}
	if input+cacheRead+creation > 0 {
		h.hasSignal = true
	}
	h.push(resetTurnTokens{cacheRead: cacheRead, input: input, creation: creation})
	st := h.state()
	s.resetHealthMu.Unlock()

	d := DefaultResetPolicy().ResetScore(st)
	s.metrics.recordResetShadow(d)
	s.logResetShadow(trace, d, st)
	return d, st
}

func (s *Server) resetHealthReset(trace string) {
	if s == nil || trace == "" {
		return
	}
	s.resetHealthMu.Lock()
	if h := s.resetHealthForLocked(trace); h != nil {
		h.turnsSinceReset = 0
	}
	s.resetHealthMu.Unlock()
}

func (s *Server) logResetShadow(trace string, d ResetDecision, st CacheHealthState) {
	if s == nil || s.logf == nil || trace == "" {
		return
	}
	b, err := json.Marshal(map[string]any{
		"event":               "gateway_reset_shadow",
		"trace_id":            trace,
		"recommend_reset":     d.ShouldReset, // SHADOW: a recommendation; nothing acts on it
		"reset_score":         d.Score,
		"reset_reason":        string(d.Reason),
		"observed_turns":      st.ObservedTurns,
		"recent_read_ratio":   st.RecentReadRatio,
		"turns_since_reset":   st.TurnsSinceReset,
		"has_provider_signal": st.HasProviderSignal,
	})
	if err != nil {
		return
	}
	s.logf("%s", b)
}
