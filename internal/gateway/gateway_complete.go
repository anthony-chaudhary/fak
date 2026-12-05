package gateway

import (
	"context"
	"errors"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func (s *Server) maybePlanMessages(ctx context.Context, trace string, messages []agent.Message) []agent.Message {
	if s.ctxView == nil || !s.ctxView.Enabled {
		return messages
	}
	if hasStructuredToolContinuation(messages) {
		return messages
	}
	if sp := s.sessionPlannerFor(trace); sp != nil {
		planned := sp.RenderTurn(ctx, messages)
		if len(planned) == 0 {
			return messages
		}
		return planned
	}
	planned, err := s.ctxView.RenderTurn(ctx, messages)
	if err != nil || len(planned) == 0 {
		s.logf("gateway: ctxplan view planning fell back to full history: %v", err)
		return messages
	}
	return planned
}

func hasStructuredToolContinuation(messages []agent.Message) bool {
	for _, m := range messages {
		if len(m.ToolCalls) > 0 || m.FunctionCall != nil || m.ToolCallID != "" {
			return true
		}
	}
	return false
}

func (s *Server) observeDecodedCtxViewRewrite(trace string, full, planned []agent.Message) {
	if s == nil || len(planned) >= len(full) {
		return
	}
	fullTokens := estimateMessageContentTokens(full)
	plannedTokens := estimateMessageContentTokens(planned)
	shed := 0
	if fullTokens > plannedTokens {
		shed = fullTokens - plannedTokens
	}
	s.metrics.observeCtxViewRewrite(agent.CompactOutcome{
		Reason:     agent.CompactReasonNone,
		Dropped:    len(full) - len(planned),
		ShedTokens: shed,
	})
	trace = strings.TrimSpace(trace)
	if trace == "" {
		return
	}
	s.ctxViewPendingMu.Lock()
	if s.ctxViewPending == nil {
		s.ctxViewPending = map[string]int{}
	}
	s.ctxViewPending[trace]++
	s.ctxViewPendingMu.Unlock()
}

func (s *Server) consumeDecodedCtxViewEvent(trace string) bool {
	if s == nil {
		return false
	}
	trace = strings.TrimSpace(trace)
	if trace == "" {
		return false
	}
	s.ctxViewPendingMu.Lock()
	defer s.ctxViewPendingMu.Unlock()
	n := s.ctxViewPending[trace]
	if n <= 0 {
		return false
	}
	if n == 1 {
		delete(s.ctxViewPending, trace)
	} else {
		s.ctxViewPending[trace] = n - 1
	}
	return true
}

func estimateMessageContentTokens(messages []agent.Message) int {
	total := 0
	for _, m := range messages {
		if m.Content == "" {
			continue
		}
		total += (len(m.Content) + 3) / 4
	}
	return total
}

type suppressDecodedCtxViewKey struct{}

func withDecodedCtxViewSuppressed(ctx context.Context) context.Context {
	return context.WithValue(ctx, suppressDecodedCtxViewKey{}, true)
}

func decodedCtxViewSuppressed(ctx context.Context) bool {
	v, _ := ctx.Value(suppressDecodedCtxViewKey{}).(bool)
	return v
}

func (s *Server) maybeElideKVResidency(fullHistory, planned []agent.Message) {
	elider, ok := s.planner.(agent.KVSpanElider)
	if !ok {
		return
	}
	elided, ok := elidedPrefixMask(fullHistory, planned)
	if !ok {
		return
	}
	plan := agent.SegElisionPlan(fullHistory, elided)
	if len(plan.Elided) == 0 {
		return
	}
	if freed, exact := elider.ElideKVSpans(fullHistory, plan); freed > 0 {
		s.logf("gateway: in-kernel KV residency shrank to planned view elided=%d freed=%dpos reposition_exact=%v", len(plan.Elided), freed, exact)
	}
}

func elidedPrefixMask(fullHistory, planned []agent.Message) (mask []bool, ok bool) {
	if len(planned) == 0 || len(planned) >= len(fullHistory) {
		return nil, false
	}
	off := len(fullHistory) - len(planned)
	for i := range planned {
		if planned[i].Role != fullHistory[off+i].Role || planned[i].Content != fullHistory[off+i].Content {
			return nil, false
		}
	}
	mask = make([]bool, len(fullHistory))
	for i := 0; i < off; i++ {
		mask[i] = true
	}
	return mask, true
}

func (s *Server) maybeElideMessages(messages []agent.Message) []agent.Message {
	return s.maybeElideMessagesWithContext(context.Background(), messages)
}

func (s *Server) maybeElideMessagesWithContext(ctx context.Context, messages []agent.Message, trace ...string) []agent.Message {
	if s.elideResultBytes <= 0 || s.anthropicPassthrough() {
		return messages
	}
	restoreTrace := agent.RequestTraceID(ctx)
	if len(trace) > 0 {
		restoreTrace = trace[0]
	} else if restoreTrace == "" {
		restoreTrace = s.traceFor("")
	}
	out, outcome := agent.ElideMessages(messages, s.elideResultBytes, restoreTrace)
	for _, r := range outcome.Restores {
		s.stashRestore(restoreTrace, r.ID, r.Excerpt, r.Bytes)
	}
	s.metrics.observeUncachedTrim(outcome)
	if outcome.Elided > 0 && outcome.ShedBytes > 0 {
		FeatureActivationTrackerFromContext(ctx).RecordActivation(FeatureElideResults, FeatureOutcomeUsed)
	}
	return out
}

const maxSessionPlanners = 8192

func (s *Server) sessionPlannerFor(trace string) *agent.SessionPlanner {
	if s.ctxView == nil || !s.ctxView.Enabled || trace == "" {
		return nil
	}
	s.sessionPlannerMu.Lock()
	defer s.sessionPlannerMu.Unlock()
	if s.sessionPlanners == nil {
		s.sessionPlanners = make(map[string]*agent.SessionPlanner)
	}
	if sp, ok := s.sessionPlanners[trace]; ok {
		return sp
	}
	if len(s.sessionPlanners) >= maxSessionPlanners {
		s.sessionPlanners = make(map[string]*agent.SessionPlanner)
	}
	sp := s.ctxView.NewSession()
	s.sessionPlanners[trace] = sp
	return sp
}

func (s *Server) existingSessionPlanner(trace string) *agent.SessionPlanner {
	if trace == "" {
		return nil
	}
	s.sessionPlannerMu.Lock()
	defer s.sessionPlannerMu.Unlock()
	return s.sessionPlanners[trace]
}

func (s *Server) complete(ctx context.Context, trace string, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (comp *agent.Completion, err error) {
	ctx = plannerTurnContext(ctx, nil, messages, s.contextEpoch)
	defer func() {
		if r := recover(); r != nil {
			if evictErr, ok := recoverRecurrentEvictUnsupported(r); ok {
				comp, err = nil, evictErr
				return
			}
			panic(r)
		}
	}()
	fullHistory := messages
	messages = s.maybeElideStaleReadMessages(trace, messages)
	messages = s.maybePlanMessages(ctx, trace, messages)
	if !decodedCtxViewSuppressed(ctx) {
		s.observeDecodedCtxViewRewrite(trace, fullHistory, messages)
	}
	s.maybeElideKVResidency(fullHistory, messages)
	messages = s.maybeElideMessagesWithContext(ctx, messages, trace)
	start := time.Now()
	comp, err = s.chatPlanner(ctx).Complete(ctx, messages, tools, chatRouteOpts(ctx, opts)...)
	dur := time.Since(start)
	if err != nil {
		if _, _, _, ok := inKernelOOMObservation(err); ok {
			s.observePlannerRequestMemory()
		}
		return comp, err
	}
	var sample agent.SampleParams
	for _, opt := range opts {
		if opt != nil {
			opt(&sample)
		}
	}
	s.metrics.observeCompletionServedStreamFrom(perfSourceFrom(ctx), s.chatServingLocality(ctx, sample.Model), comp, dur, 0)
	s.noteDeadlineResidency(ctx, comp)
	s.observePrefixReuseTurn(ctx, fullHistory, comp)
	s.observePlannerRequestMemory()
	s.maybeRelieveKVPressure(ctx)
	return comp, nil
}

func recurrentEvictUnsupported(err error) bool {
	var evictErr *model.RecurrentEvictUnsupportedError
	return errors.As(err, &evictErr)
}

func recoverRecurrentEvictUnsupported(r any) (error, bool) {
	err, ok := r.(error)
	if !ok || !recurrentEvictUnsupported(err) {
		return nil, false
	}
	return err, true
}

func (s *Server) completeServed(ctx context.Context, turn servedSessionTurn, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	ctx = withTextToolOffer(ctx, tools)
	ctx = providerSpanContext(ctx, s.otlp)
	messages = applyNegframeRequestPass(messages, turn.traceID)
	began := time.Now()
	s.activity.beginTurn(turn.traceID, began)
	defer s.activity.endTurn(turn.traceID)
	lease, err := s.beginServedAdmission(ctx, turn, messages, tools, sampleMaxTokens(opts))
	if err != nil {
		return nil, err
	}
	defer lease.Release()
	plannerBegan := time.Now()
	comp, err := s.completeWithFirstTokenWatchdog(ctx, turn.traceID, messages, tools, opts...)
	s.recordBufferedTurnCost(turn, comp, plannerBegan)
	if err != nil {
		s.recordFailedTurn(ctx, s.chatServingLocality(ctx, sampleModelOf(opts)), err, plannerBegan, 0, false, comp)
		return comp, err
	}
	var reminted int
	comp.Message.ToolCalls, reminted = agent.UniqueToolCallIDs(comp.Message.ToolCalls, messages, "")
	s.metrics.recordToolCallRemints("served", reminted)
	lease.SettleUsage(comp.Usage)
	s.debitServedSessionTurn(ctx, turn, comp.Usage, time.Since(began), messages)
	return comp, nil
}

func sampleModelOf(opts []agent.SampleOpt) string {
	var sample agent.SampleParams
	for _, opt := range opts {
		if opt != nil {
			opt(&sample)
		}
	}
	return sample.Model
}

func (s *Server) completeWithFirstTokenWatchdog(ctx context.Context, traceID string, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	window := agent.FirstTokenWatchdogTimeout()
	if s.firstTokenWatchdog != nil {
		window = s.firstTokenWatchdog()
	}
	wctx, cancel := context.WithTimeout(ctx, window)
	defer cancel()
	comp, err := s.complete(wctx, traceID, messages, tools, opts...)
	if err != nil && ctx.Err() == nil && errors.Is(wctx.Err(), context.DeadlineExceeded) &&
		(errors.Is(err, context.DeadlineExceeded) || errors.Is(err, agent.ErrUpstreamStalled)) {
		return nil, agent.NewFirstTokenStalledError(window)
	}
	return comp, err
}
