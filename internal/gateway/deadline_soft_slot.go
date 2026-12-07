package gateway

import (
	"context"
	"crypto/sha256"
	"errors"
	"net/http"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/pkg/deadlineadmit"
)

func (s *Server) prepareDeadlineSoftSlot(r *http.Request, t *deadlineResidencyTicket, chain [][sha256.Size]byte, arrived time.Time, maxTokens int) (*http.Request, func(), bool) {
	if t.planner == nil {
		return r, nil, false
	}
	est := s.metrics.deadlineEstimator()
	e, found := s.metrics.deadlineResidencyMem().lookup(chain, t.model, t.planner, arrived)
	budget, hasBudget := deadlineadmit.Budget(r.Header)
	remaining := budget - time.Since(arrived)
	deferred := found && e.soft != nil && hasBudget && remaining > 0 && est != nil
	if deferred {
		cold := est.AdmitCached(t.estTok, 0, maxTokens, remaining, true)
		deferred = cold.Estimate.Seconds() <= remaining.Seconds()*(1+deadlineCacheCreditMaxColdOverrun)
	}
	var check func(context.Context, []agent.Message, agent.LlamaSlotTask, bool) error
	var previous *agent.LlamaSoftSlotResidency
	var release func()
	ctx := r.Context()
	if deferred {
		previous = e.soft
		var cancel context.CancelFunc
		ctx, cancel = context.WithDeadline(ctx, arrived.Add(budget))
		var mu sync.Mutex
		var end func()
		released := false
		check = func(callContext context.Context, prepared []agent.Message, slot agent.LlamaSlotTask, proven bool) error {
			mu.Lock()
			defer mu.Unlock()
			if released {
				return context.Canceled
			}
			if err := callContext.Err(); err != nil && !errors.Is(err, context.DeadlineExceeded) {
				return err
			}
			if errors.Is(callContext.Err(), context.DeadlineExceeded) && !errors.Is(ctx.Err(), context.DeadlineExceeded) {
				return context.DeadlineExceeded
			}
			remaining := budget - time.Since(arrived)
			if deadline, ok := callContext.Deadline(); ok && time.Until(deadline) < remaining {
				remaining = time.Until(deadline)
			}
			promptTok := max(t.estTok, estimateMessageContentTokens(prepared))
			credit := 0
			cold := est.AdmitCached(promptTok, 0, maxTokens, remaining, true)
			if proven && time.Since(e.at) <= deadlineResidencyTTL && cold.Estimate.Seconds() <= remaining.Seconds()*(1+deadlineCacheCreditMaxColdOverrun) {
				credit = min(e.tokens, slot.PromptTokens)
			}
			t.mu.Lock()
			t.credited = credit
			t.mu.Unlock()
			v := est.AdmitCachedBudget(promptTok, credit, maxTokens, budget, remaining, true)
			if !v.Admit {
				s.logf("gateway: deadline admission refused: reason=%s estimate=%s remaining=%s in_flight=%d prompt_tokens=%d predicted_cached=%d credit_source=prepared-soft-slot",
					v.Reason, v.Estimate, v.Remaining, v.Evidence.InFlight, promptTok, credit)
				return &deadlineAdmissionError{verdict: v}
			}
			if end == nil {
				end = est.Begin()
			}
			return nil
		}
		release = func() {
			mu.Lock()
			defer mu.Unlock()
			if !released {
				released = true
				if end != nil {
					end()
				}
				cancel()
			}
		}
	}
	bound, observer := t.planner.WithLlamaSoftSlotResidency(ctx, previous, check)
	if observer == nil {
		if release != nil {
			release()
		}
		return r, nil, false
	}
	t.soft = observer
	return r.WithContext(bound), release, deferred
}

// TerminalRetry marks a deadline admission refusal as terminal for the upstream retry
// loop: the proof for the soft slot failed (busy, changed, or evicted) and no backoff
// can make the same request admissible inside its budget, so it must surface as the
// cold 503 refusal immediately rather than being retried until the time budget drains.
func (e *deadlineAdmissionError) TerminalRetry() bool { return true }
