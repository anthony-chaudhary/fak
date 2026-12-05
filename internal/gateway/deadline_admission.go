package gateway

import (
	"context"
	"errors"
	"net/http"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/pkg/deadlineadmit"
)

type deadlineAdmissionError struct {
	verdict deadlineadmit.Verdict
}

func (e *deadlineAdmissionError) Error() string {
	return "deadline admission: " + string(e.verdict.Reason)
}

func bindClientDeadline(r *http.Request, arrived time.Time) (*http.Request, context.CancelFunc) {
	budget, has := deadlineadmit.Budget(r.Header)
	if !has {
		return r, func() {}
	}
	ctx, cancel := context.WithDeadline(r.Context(), arrived.Add(budget))
	return r.WithContext(ctx), cancel
}

func (s *Server) admitRoutedClientDeadline(w http.ResponseWriter, r *http.Request, arrived time.Time, messages []agent.Message, maxTokens int) (*http.Request, func(), bool) {
	return s.admitRoutedClientDeadlineModel(w, r, arrived, "", messages, maxTokens)
}

func (s *Server) admitRoutedClientDeadlineModel(w http.ResponseWriter, r *http.Request, arrived time.Time, model string, messages []agent.Message, maxTokens int) (*http.Request, func(), bool) {
	planner, native := s.chatPlanner(r.Context()).(*agent.InKernelPlanner)
	budget, hasBudget := deadlineadmit.Budget(r.Header)
	if !native || !hasBudget || !planner.ExecutionDeadlineAdmissionSupported() {
		return s.admitClientDeadlineChat(w, r, arrived, model, messages, maxTokens)
	}
	est := s.metrics.deadlineEstimator()
	if est == nil {
		return r, func() {}, true
	}
	var mu sync.Mutex
	var end func()
	released := false
	requestContext := r.Context()
	check := func(ctx context.Context, prompt, cached, output int) error {
		mu.Lock()
		defer mu.Unlock()
		if released {
			return context.Canceled
		}
		if err := ctx.Err(); err != nil && !errors.Is(err, context.DeadlineExceeded) {
			return err
		}
		if errors.Is(ctx.Err(), context.DeadlineExceeded) && !errors.Is(requestContext.Err(), context.DeadlineExceeded) {
			return context.DeadlineExceeded
		}
		deadline, bound := ctx.Deadline()
		if !bound {
			return context.DeadlineExceeded
		}
		v := est.AdmitCachedBudget(prompt, cached, output, budget, time.Until(deadline), true)
		if !v.Admit {
			s.logf("gateway: deadline admission refused: reason=%s estimate=%s remaining=%s in_flight=%d prompt_tokens=%d predicted_cached=%d credit_source=execution-owned-prefix",
				v.Reason, v.Estimate, v.Remaining, v.Evidence.InFlight, prompt, cached)
			return &deadlineAdmissionError{verdict: v}
		}
		if end == nil {
			end = est.Begin()
		}
		return nil
	}
	release := func() {
		mu.Lock()
		defer mu.Unlock()
		if !released {
			released = true
			if end != nil {
				end()
			}
		}
	}
	return r.WithContext(planner.WithExecutionDeadlineAdmission(r.Context(), check)), release, true
}

func (m *gatewayMetrics) deadlineEstimator() *deadlineadmit.Estimator {
	if m == nil {
		return nil
	}
	m.deadlineOnce.Do(func() {
		if m.deadlineEst == nil {
			m.deadlineEst = deadlineadmit.NewEstimator(deadlineadmit.Config{}, nil)
		}
	})
	return m.deadlineEst
}

func (m *gatewayMetrics) observeDeadlineTiming(promptTok, cachedTok, complTok int, dur, ttft time.Duration) {
	est := m.deadlineEstimator()
	if est == nil || dur <= 0 {
		return
	}
	o := deadlineadmit.Observation{PromptTokens: promptTok, CachedTokens: cachedTok, CompletionTokens: complTok, Decode: dur}
	if ttft > 0 && ttft < dur {
		o.Prefill = ttft
		o.Decode = dur - ttft
	}
	est.Observe(o)
}

func (s *Server) admitClientDeadline(w http.ResponseWriter, r *http.Request, arrived time.Time, promptTok, maxTokens int) (*http.Request, func(), bool) {
	return s.admitClientDeadlineCached(w, r, arrived, promptTok, 0, maxTokens)
}

func (s *Server) admitClientDeadlineMessages(w http.ResponseWriter, r *http.Request, arrived time.Time, messages []agent.Message, maxTokens int) (*http.Request, func(), bool) {
	return s.admitClientDeadlineChat(w, r, arrived, "", messages, maxTokens)
}

func (s *Server) admitClientDeadlineChat(w http.ResponseWriter, r *http.Request, arrived time.Time, model string, messages []agent.Message, maxTokens int) (*http.Request, func(), bool) {
	promptTok := estimateMessageContentTokens(messages)
	chain := deadlinePrefixChain(messages)
	if len(chain) == 0 {
		return s.admitClientDeadlineCached(w, r, arrived, promptTok, 0, maxTokens)
	}
	planner, _ := s.chatPlanner(r.Context()).(*agent.HTTPPlanner)
	ticket := &deadlineResidencyTicket{key: chain[len(chain)-1], estTok: promptTok, model: model, planner: planner}
	r, preparedRelease, deferred := s.prepareDeadlineSoftSlot(r, ticket, chain, arrived, maxTokens)
	if deferred {
		r = r.WithContext(context.WithValue(r.Context(), deadlineResidencyCtxKey{}, ticket))
		ctx := r.Context()
		return r, func() { s.releaseDeadlineResidency(ctx, ticket); preparedRelease() }, true
	}
	ticket.credited = s.deadlineResidencyCredit(r, ticket, chain, arrived, maxTokens)
	r, release, ok := s.admitClientDeadlineCached(w, r, arrived, promptTok, ticket.credited, maxTokens)
	if !ok {
		return r, release, false
	}
	r = r.WithContext(context.WithValue(r.Context(), deadlineResidencyCtxKey{}, ticket))
	ctx := r.Context()
	return r, func() {
		s.releaseDeadlineResidency(ctx, ticket)
		release()
	}, true
}

func (s *Server) admitClientDeadlineCached(w http.ResponseWriter, r *http.Request, arrived time.Time, promptTok, cachedTok, maxTokens int) (*http.Request, func(), bool) {
	est := s.metrics.deadlineEstimator()
	if est == nil {
		return r, func() {}, true
	}
	budget, has := deadlineadmit.Budget(r.Header)
	remaining := budget - time.Since(arrived)
	v := est.AdmitCachedBudget(promptTok, cachedTok, maxTokens, budget, remaining, has)
	if !v.Admit {
		s.logf("gateway: deadline admission refused: reason=%s estimate=%s remaining=%s in_flight=%d prompt_tokens=%d predicted_cached=%d",
			v.Reason, v.Estimate, v.Remaining, v.Evidence.InFlight, promptTok, cachedTok)
		deadlineadmit.WriteRefusal(w, v)
		return r, nil, false
	}
	end := est.Begin()
	if !has {
		return r, end, true
	}
	ctx, cancel := context.WithDeadline(r.Context(), arrived.Add(budget))
	return r.WithContext(ctx), func() { end(); cancel() }, true
}
