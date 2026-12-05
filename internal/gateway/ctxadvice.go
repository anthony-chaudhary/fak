package gateway

import (
	"fmt"
	"net/http"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/lifecycle"
	"github.com/anthony-chaudhary/fak/internal/numfmt"
)

const ReasonCompactionThrash = "COMPACTION_THRASH"

const ctxThrashConsecutiveRefills = 3

const envCompactionThrashStop = "FAK_COMPACTION_THRASH_STOP"

func ctxAdviceNote(a CtxStepAdvice) string {
	if a.StepClass != StepClassCheckpoint && a.StepClass != StepClassRebuild {
		return ""
	}
	return fmt.Sprintf("[fak] context step advice: step_class=%s basis=%s — %s. %s",
		a.StepClass, a.Basis, a.Reason, a.Affordance)
}

func (s *Server) ctxAdviceNoteOnce(trace string) string {
	trace = strings.TrimSpace(trace)
	if s == nil || trace == "" {
		return ""
	}
	s.ctxValueMu.Lock()
	defer s.ctxValueMu.Unlock()
	v, ok := s.ctxValue[trace]
	if !ok || v.turns == 0 {
		return ""
	}
	advice := adviseCtxStep(s.ctxValueStateLocked(v))
	if advice.StepClass == v.noticedClass {
		return "" // same state as the last look — already said
	}
	v.noticedClass = advice.StepClass
	return ctxAdviceNote(advice)
}

func (s *Server) compactionThrashStreak(trace string) int {
	trace = strings.TrimSpace(trace)
	if s == nil || trace == "" {
		return 0
	}
	s.ctxValueMu.Lock()
	defer s.ctxValueMu.Unlock()
	if v, ok := s.ctxValue[trace]; ok {
		return v.consecutiveEvents
	}
	return 0
}

func (s *Server) compactionThrashRefusal(trace string) *SessionState {
	if !envEnabled(envCompactionThrashStop) {
		return nil
	}
	if s.compactionThrashStreak(trace) < ctxThrashConsecutiveRefills {
		return nil
	}
	return &SessionState{TraceID: trace, Run: lifecycle.TokenStopped, Reason: ReasonCompactionThrash}
}

func compactionThrashRefusalBody(st SessionState) map[string]any {
	return map[string]any{
		"error": map[string]any{
			"message": "session " + st.TraceID + " stopped: the context window refilled to the compaction limit " +
				numfmt.ItoaInt(ctxThrashConsecutiveRefills) + " consecutive turns (compaction thrash) — compaction is no longer buying headroom; " +
				"restart from durable state in a fresh window",
			"type":  errType(http.StatusConflict),
			"code":  "session_compaction_thrash",
			"param": nil,
		},
		"reason": st.Reason,
	}
}
