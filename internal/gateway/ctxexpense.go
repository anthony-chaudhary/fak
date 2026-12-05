package gateway

import (
	"fmt"
	"strings"
)

type ExpenseLevel string

const (
	ExpenseOK    ExpenseLevel = "ok"
	ExpenseWarn  ExpenseLevel = "warn"
	ExpenseBlock ExpenseLevel = "block"
)

const (
	ctxExpenseWarnTokensDefault  = 120_000
	ctxExpenseBlockTokensDefault = 180_000
)

type CtxExpense struct {
	Level       ExpenseLevel `json:"level"` // ok | warn | block
	Basis       string       `json:"basis"` // per_turn_volume | none
	Reason      string       `json:"reason"`
	TurnTokens  int          `json:"turn_tokens"` // ESTIMATED total as-sent volume (system+tools+history+tail)
	WarnTokens  int          `json:"warn_tokens"`
	BlockTokens int          `json:"block_tokens"`
	Provenance  string       `json:"provenance"` // DECISION (over an ESTIMATED per-turn volume)
}

type ctxExpenseState struct {
	TurnTokens  int
	WarnTokens  int
	BlockTokens int
}

func assessCtxExpense(st ctxExpenseState) CtxExpense {
	e := CtxExpense{
		Level:       ExpenseOK,
		Basis:       "none",
		TurnTokens:  maxNonNeg(st.TurnTokens),
		WarnTokens:  maxNonNeg(st.WarnTokens),
		BlockTokens: maxNonNeg(st.BlockTokens),
		Provenance:  "DECISION",
	}
	switch {
	case st.TurnTokens <= 0:
		e.Reason = "no as-sent footprint observed yet; per-turn volume is not measurable"
		return e
	case st.WarnTokens <= 0 && st.BlockTokens <= 0:
		e.Reason = "no expense thresholds configured; the per-turn cost edge is not judged"
		return e
	}
	e.Basis = "per_turn_volume"
	vol := HumanTokenEquiv(float64(st.TurnTokens))
	switch {
	case st.BlockTokens > 0 && st.TurnTokens >= st.BlockTokens:
		e.Level = ExpenseBlock
		e.Reason = fmt.Sprintf("per-turn as-sent volume %s tok >= block line %s; every reply re-ships this floor — checkpoint durable state and end the turn",
			vol, HumanTokenEquiv(float64(st.BlockTokens)))
	case st.WarnTokens > 0 && st.TurnTokens >= st.WarnTokens:
		e.Level = ExpenseWarn
		e.Reason = fmt.Sprintf("per-turn as-sent volume %s tok >= warn line %s; the session is getting expensive — keep new residency deliberate",
			vol, HumanTokenEquiv(float64(st.WarnTokens)))
	default:
		line := st.WarnTokens
		if line <= 0 {
			line = st.BlockTokens
		}
		e.Reason = fmt.Sprintf("per-turn as-sent volume %s tok below the %s expense line", vol, HumanTokenEquiv(float64(line)))
	}
	return e
}

func ctxExpenseThresholdOr(cfg, def int) int {
	switch {
	case cfg == 0:
		return def
	case cfg < 0:
		return 0
	default:
		return cfg
	}
}

func ctxExpenseStateFrom(fp *ctxFootprintBytes, warn, block int) ctxExpenseState {
	turnTokens := 0
	if r := fp.report(); r != nil {
		turnTokens = r.TotalBytes / estBytesPerToken
	}
	return ctxExpenseState{TurnTokens: turnTokens, WarnTokens: warn, BlockTokens: block}
}

func (s *Server) ctxExpenseForLocked(v *sessionCtxValue) CtxExpense {
	return assessCtxExpense(ctxExpenseStateFrom(v.footprint, s.ctxExpenseWarn, s.ctxExpenseBlock))
}

func (s *Server) peekCtxExpense(trace string) (CtxExpense, bool) {
	if s == nil || strings.TrimSpace(trace) == "" {
		return CtxExpense{}, false
	}
	s.ctxValueMu.Lock()
	defer s.ctxValueMu.Unlock()
	v, ok := s.ctxValue[trace]
	if !ok {
		return CtxExpense{}, false
	}
	return s.ctxExpenseForLocked(v), true
}

func (s *Server) ctxExpenseNoteOnce(trace string) string {
	if s == nil || !s.ctxExpenseGate || strings.TrimSpace(trace) == "" {
		return ""
	}
	e, ok := s.peekCtxExpense(trace)
	if !ok || e.Level != ExpenseBlock {
		return ""
	}
	s.ctxExpenseNotedMu.Lock()
	defer s.ctxExpenseNotedMu.Unlock()
	if s.ctxExpenseNoted == nil {
		s.ctxExpenseNoted = map[string]struct{}{}
	}
	if _, seen := s.ctxExpenseNoted[trace]; seen {
		return ""
	}
	if len(s.ctxExpenseNoted) >= maxResetHealthSessions {
		for k := range s.ctxExpenseNoted {
			delete(s.ctxExpenseNoted, k)
			break
		}
	}
	s.ctxExpenseNoted[trace] = struct{}{}
	return "[fak] " + e.Reason + " (context-expense gate)"
}

func formatExpenseField(e CtxExpense, have bool) string {
	if !have || e.Level == ExpenseOK || e.Basis != "per_turn_volume" {
		return ""
	}
	line := e.WarnTokens
	if e.Level == ExpenseBlock && e.BlockTokens > 0 {
		line = e.BlockTokens
	}
	return fmt.Sprintf(" expense=%s vol=%s/%s", e.Level,
		HumanTokenEquiv(float64(e.TurnTokens)), HumanTokenEquiv(float64(line)))
}
