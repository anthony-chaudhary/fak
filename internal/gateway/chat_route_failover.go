package gateway

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/modelroute"
)

const defaultRouteCircuitCooldown = 30 * time.Second

const CodeChatTemplateRequestRejected = "CHAT_TEMPLATE_REQUEST_REJECTED"

type accountCircuitState struct {
	failures           int
	cooldownUntil      time.Time
	lastErr            string
	lastReason         string
	totalAttempts      int64
	totalFailovers     int64
	totalSuccesses     int64
	totalTemplateSkips int64
}

type accountCircuitSnapshot struct {
	accountCircuitState
	cooldownRemaining time.Duration
}

type routeCircuitSnapshot struct {
	accounts           map[string]accountCircuitSnapshot
	totalAttempts      int64
	totalSuccesses     int64
	totalFailovers     int64
	totalTemplateSkips int64
}

type routeCircuitTracker struct {
	mu          sync.Mutex
	cooldown    time.Duration
	now         func() time.Time
	accounts    map[string]*accountCircuitState
	ttftSamples []time.Duration
}

func newRouteCircuitTracker(cooldown time.Duration, now func() time.Time) *routeCircuitTracker {
	if cooldown <= 0 {
		cooldown = defaultRouteCircuitCooldown
	}
	if now == nil {
		now = time.Now
	}
	return &routeCircuitTracker{
		cooldown: cooldown,
		now:      now,
		accounts: make(map[string]*accountCircuitState),
	}
}

func (s *Server) circuitTracker() *routeCircuitTracker {
	if s == nil {
		return nil
	}
	s.routeCircuitOnce.Do(func() {
		if s.routeCircuit == nil {
			s.routeCircuit = newRouteCircuitTracker(defaultRouteCircuitCooldown, nil)
		}
	})
	return s.routeCircuit
}

func (t *routeCircuitTracker) currentTime() time.Time {
	if t != nil && t.now != nil {
		return t.now()
	}
	return time.Now()
}

func (t *routeCircuitTracker) ensureAccountLocked(accountID string) *accountCircuitState {
	st, ok := t.accounts[accountID]
	if !ok {
		st = &accountCircuitState{}
		t.accounts[accountID] = st
	}
	return st
}

func (t *routeCircuitTracker) isCoolingDown(accountID string) (bool, time.Duration) {
	if t == nil {
		return false, 0
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	st, ok := t.accounts[accountID]
	if !ok || st.cooldownUntil.IsZero() {
		return false, 0
	}
	rem := st.cooldownUntil.Sub(t.currentTime())
	if rem <= 0 {
		return false, 0
	}
	return true, rem
}

func (t *routeCircuitTracker) recordSuccess(accountID string) {
	if t == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	st := t.ensureAccountLocked(accountID)
	st.totalAttempts++
	st.totalSuccesses++
	st.failures = 0
	st.cooldownUntil = time.Time{}
	st.lastErr = ""
	st.lastReason = ""
}

func (t *routeCircuitTracker) recordFailure(accountID string, err error) {
	if t == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	st := t.ensureAccountLocked(accountID)
	st.totalAttempts++
	st.failures++
	st.cooldownUntil = t.currentTime().Add(t.cooldown)
	st.lastReason = routeFailureReasonCode(err)
	if err != nil {
		st.lastErr = err.Error()
	}
}

func routeFailureReasonCode(err error) string {
	if err == nil {
		return "UPSTREAM_ERROR"
	}
	var se *agent.UpstreamStatusError
	if errors.As(err, &se) {
		return fmt.Sprintf("UPSTREAM_STATUS_%d", se.Status)
	}
	var ue *agent.UpstreamUnreachableError
	if errors.As(err, &ue) {
		return "UPSTREAM_UNREACHABLE"
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return "UPSTREAM_TIMEOUT"
	}
	return "UPSTREAM_ERROR"
}

func (t *routeCircuitTracker) recordFailover(fromAccount, toAccount string) {
	if t == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	st := t.ensureAccountLocked(fromAccount)
	st.totalFailovers++
}

func (t *routeCircuitTracker) recordTemplateSkip(accountID string) {
	if t == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	st := t.ensureAccountLocked(accountID)
	st.totalTemplateSkips++
	st.lastReason = CodeChatTemplateRequestRejected
}

const maxTTFTSamples = 64

func (t *routeCircuitTracker) recordTTFT(d time.Duration) {
	if t == nil || d <= 0 {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if len(t.ttftSamples) >= maxTTFTSamples {
		copy(t.ttftSamples, t.ttftSamples[1:])
		t.ttftSamples[len(t.ttftSamples)-1] = d
		return
	}
	t.ttftSamples = append(t.ttftSamples, d)
}

func (t *routeCircuitTracker) ttftP95() time.Duration {
	if t == nil {
		return 0
	}
	t.mu.Lock()
	n := len(t.ttftSamples)
	if n < 5 {
		t.mu.Unlock()
		return 0
	}
	cp := make([]time.Duration, n)
	copy(cp, t.ttftSamples)
	t.mu.Unlock()
	sort.Slice(cp, func(i, j int) bool { return cp[i] < cp[j] })
	idx := (95*n + 99) / 100
	if idx > 0 {
		idx--
	}
	if idx >= n {
		idx = n - 1
	}
	return cp[idx]
}

func (t *routeCircuitTracker) snapshot() routeCircuitSnapshot {
	out := routeCircuitSnapshot{
		accounts: make(map[string]accountCircuitSnapshot),
	}
	if t == nil {
		return out
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	now := t.currentTime()
	for id, st := range t.accounts {
		var rem time.Duration
		if !st.cooldownUntil.IsZero() {
			if d := st.cooldownUntil.Sub(now); d > 0 {
				rem = d
			}
		}
		out.accounts[id] = accountCircuitSnapshot{
			accountCircuitState: *st,
			cooldownRemaining:   rem,
		}
		out.totalAttempts += st.totalAttempts
		out.totalSuccesses += st.totalSuccesses
		out.totalFailovers += st.totalFailovers
		out.totalTemplateSkips += st.totalTemplateSkips
	}
	return out
}

func isFailoverEligibleError(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, context.Canceled) {
		return false
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return true
	}
	var se *agent.UpstreamStatusError
	if errors.As(err, &se) {
		if isChatTemplateRequestRejection(err) {
			return false
		}
		switch se.Status {
		case 400, 401, 403, 404, 422:
			return false
		case 408, 429, 500, 502, 503, 504, 529:
			return true
		default:
			return se.Status >= 500
		}
	}
	var ue *agent.UpstreamUnreachableError
	if errors.As(err, &ue) {
		return true
	}
	var ir *agent.UpstreamIdleResetError
	if errors.As(err, &ir) {
		return true
	}
	if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
		return true
	}
	if errors.Is(err, syscall.ECONNREFUSED) || errors.Is(err, syscall.ECONNRESET) {
		return true
	}
	var ne net.Error
	return errors.As(err, &ne)
}

func isChatTemplateRequestRejection(err error) bool {
	var se *agent.UpstreamStatusError
	if !errors.As(err, &se) {
		return false
	}
	if se.Status != 500 && se.Status != 422 {
		return false
	}
	return agent.IsChatTemplateRejected([]byte(se.Body))
}

type chatTemplateRejectedError struct {
	account string
	cause   error
}

func (e *chatTemplateRejectedError) Error() string {
	return fmt.Sprintf("%s: upstream refused the rendered chat template; no failover: %v",
		CodeChatTemplateRequestRejected, e.cause)
}

func (e *chatTemplateRejectedError) Unwrap() error { return e.cause }

func (p *failoverPlanner) skipChatTemplateRejection(cand failoverCandidate, err error) error {
	if p.circuit != nil {
		p.circuit.recordTemplateSkip(cand.target.Account)
	}
	log.Printf("gateway: chat route failover skipped code=%s model=%q account=%q failover_skip_reason=chat_template_render",
		CodeChatTemplateRequestRejected, p.requestedModel, cand.target.Account)
	return &chatTemplateRejectedError{account: cand.target.Account, cause: err}
}

func isContextOverflowError(err error) (bool, int) {
	if err == nil {
		return false, 0
	}
	if errors.Is(err, agent.ErrContextOverflow) {
		return true, 0
	}
	var ikce *agent.InKernelContextLengthError
	if errors.As(err, &ikce) {
		return true, ikce.PromptTokens
	}
	var coe *agent.ContextOverflowError
	if errors.As(err, &coe) {
		return true, 0
	}
	var use *agent.UpstreamStreamError
	if errors.As(err, &use) {
		if upstreamContextOverflowCodes[strings.ToLower(strings.TrimSpace(use.Code))] ||
			isUpstreamContextOverflow(use.Message) {
			return true, 0
		}
	}
	var se *agent.UpstreamStatusError
	if errors.As(err, &se) {
		d := parseUpstream400(se.Body)
		if d.ContextOverflow {
			return true, d.PromptTokens
		}
	}
	return false, 0
}

func contextRequiredTokens(currentMin, reportedPrompt, failedWindow int) int {
	req := currentMin
	if reportedPrompt > req {
		req = reportedPrompt
	}
	if failedWindow > 0 && failedWindow+1 > req {
		req = failedWindow + 1
	}
	return req
}

func estimatePromptTokens(messages []agent.Message, tools []agent.ToolDef) int {
	return int(estimateServedTokenUsage(messages, tools, 0).InputTokens)
}

type failoverCandidate struct {
	target   modelroute.Target
	planner  agent.Planner
	locality servingLocality
}

type failoverPlanner struct {
	requestedModel string
	residencyFloor string
	candidates     []failoverCandidate
	circuit        *routeCircuitTracker
	hedgeDelay     time.Duration
}

var (
	_ agent.Planner          = (*failoverPlanner)(nil)
	_ agent.StreamingPlanner = (*failoverPlanner)(nil)
)

func (p *failoverPlanner) Model() string {
	if p.requestedModel != "" {
		return p.requestedModel
	}
	if len(p.candidates) > 0 && p.candidates[0].planner != nil {
		return p.candidates[0].planner.Model()
	}
	return ""
}

func (p *failoverPlanner) orderedCandidates() []failoverCandidate {
	if len(p.candidates) <= 1 || p.circuit == nil {
		return p.candidates
	}
	healthy := make([]failoverCandidate, 0, len(p.candidates))
	cooling := make([]failoverCandidate, 0, len(p.candidates))
	for _, cand := range p.candidates {
		if down, _ := p.circuit.isCoolingDown(cand.target.Account); down {
			cooling = append(cooling, cand)
		} else {
			healthy = append(healthy, cand)
		}
	}
	return append(healthy, cooling...)
}

func (p *failoverPlanner) checkResidency(cand failoverCandidate) error {
	if p.residencyFloor == "local_only" && !cand.target.Zone().SelfHosted() {
		return fmt.Errorf("RESIDENCY_FAILOVER_DENIED: model %q has residency_floor=local_only; refusing failover to non-self-hosted account %q (kind=%s)",
			p.requestedModel, cand.target.Account, cand.target.Kind)
	}
	return nil
}

// clampHopMaxTokens re-clamps an explicit output-token ceiling for one failover
// hop. When the prompt fits the hop's declared window but prompt + the requested
// ceiling does not, the ceiling is reduced to the room left after the prompt
// (floor 1) so the hop is not sent an oversize max_tokens. A nil ceiling is left
// to the planner default, and a window <= 0 (unknown / no declared limit) leaves
// the ceiling unchanged. A fresh pointer is assigned so the caller's value is
// never mutated.
func clampHopMaxTokens(params *agent.SampleParams, window, promptTokens int) {
	if params == nil || params.MaxTokens == nil || *params.MaxTokens <= 0 || window <= 0 {
		return
	}
	if promptTokens < 0 {
		promptTokens = 0
	}
	if promptTokens+*params.MaxTokens <= window {
		return
	}
	room := window - promptTokens
	if room < 1 {
		room = 1
	}
	params.MaxTokens = &room
}

// candidateSampleOpts builds the per-hop SampleOpts. It runs after the caller's
// opts, so params.MaxTokens already holds the requested ceiling when the hop
// clamp inspects it. promptTokens is the prompt estimate the hop was admitted on.
func candidateSampleOpts(cand failoverCandidate, opts []agent.SampleOpt, singleAttempt bool, promptTokens int) []agent.SampleOpt {
	out := make([]agent.SampleOpt, 0, len(opts)+1)
	out = append(out, opts...)
	out = append(out, func(params *agent.SampleParams) {
		params.Model = cand.target.UpstreamModel
		params.UpstreamAPIKey = ""
		params.RawRequestBody = nil
		params.UpstreamBeta = ""
		if singleAttempt {
			params.MaxAttempts = 1
		}
		clampHopMaxTokens(params, cand.target.ContextTokens, promptTokens)
	})
	return out
}

func (p *failoverPlanner) Complete(ctx context.Context, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	ordered := p.orderedCandidates()
	if len(ordered) == 0 {
		return nil, fmt.Errorf("gateway: chat route: no admitted candidates for model %q", p.requestedModel)
	}
	minContextTokens := estimatePromptTokens(messages, tools)
	var lastErr error
	var overflowFrom string
	for i, cand := range ordered {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, ctxErr
		}
		if minContextTokens > 0 && !cand.target.FitsContext(minContextTokens) {
			if overflowFrom == "" {
				overflowFrom = cand.target.Account
			}
			continue
		}
		if err := p.checkResidency(cand); err != nil {
			if lastErr != nil {
				return nil, fmt.Errorf("%w (after upstream error: %v)", err, lastErr)
			}
			return nil, err
		}
		if overflowFrom != "" {
			if p.circuit != nil {
				p.circuit.recordFailover(overflowFrom, cand.target.Account)
			}
			overflowFrom = ""
		}
		comp, err := cand.planner.Complete(ctx, messages, tools, candidateSampleOpts(cand, opts, i+1 < len(ordered), minContextTokens)...)
		if err == nil {
			if p.circuit != nil {
				p.circuit.recordSuccess(cand.target.Account)
			}
			return comp, nil
		}
		lastErr = err
		if overflow, reportedPrompt := isContextOverflowError(err); overflow {
			minContextTokens = contextRequiredTokens(minContextTokens, reportedPrompt, cand.target.ContextTokens)
			overflowFrom = cand.target.Account
			continue
		}
		if !isFailoverEligibleError(err) {
			if isChatTemplateRequestRejection(err) {
				return nil, p.skipChatTemplateRejection(cand, err)
			}
			return nil, err
		}
		if p.circuit != nil {
			p.circuit.recordFailure(cand.target.Account, err)
		}
		if i+1 < len(ordered) {
			next := ordered[i+1]
			if resErr := p.checkResidency(next); resErr != nil {
				return nil, fmt.Errorf("%w (after upstream error: %v)", resErr, err)
			}
			if p.circuit != nil {
				p.circuit.recordFailover(cand.target.Account, next.target.Account)
			}
		}
	}
	if lastErr != nil {
		return nil, lastErr
	}
	if overflowFrom != "" {
		return nil, fmt.Errorf("%w: prompt (~%d tokens) exceeds context_tokens on all admitted candidates for model %q",
			agent.ErrContextOverflow, minContextTokens, p.requestedModel)
	}
	return nil, lastErr
}

func (p *failoverPlanner) StreamingSupported() bool {
	for _, cand := range p.candidates {
		if sp, ok := cand.planner.(agent.StreamingPlanner); ok && sp.StreamingSupported() {
			return true
		}
	}
	return false
}

func (p *failoverPlanner) CompleteStream(ctx context.Context, sink agent.StreamSink, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	ordered := p.orderedCandidates()
	if len(ordered) == 0 {
		return nil, fmt.Errorf("gateway: chat route: no admitted candidates for model %q", p.requestedModel)
	}
	minContextTokens := estimatePromptTokens(messages, tools)
	var lastErr error
	var overflowFrom string
	for i, cand := range ordered {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, ctxErr
		}
		if minContextTokens > 0 && !cand.target.FitsContext(minContextTokens) {
			if overflowFrom == "" {
				overflowFrom = cand.target.Account
			}
			continue
		}
		if err := p.checkResidency(cand); err != nil {
			if lastErr != nil {
				return nil, fmt.Errorf("%w (after upstream error: %v)", err, lastErr)
			}
			return nil, err
		}
		sp, ok := cand.planner.(agent.StreamingPlanner)
		if !ok || !sp.StreamingSupported() {
			lastErr = agent.ErrStreamingUnsupported
			continue
		}
		if overflowFrom != "" {
			if p.circuit != nil {
				p.circuit.recordFailover(overflowFrom, cand.target.Account)
			}
			overflowFrom = ""
		}
		if hedgeAfter := p.effectiveHedgeDelay(); hedgeAfter > 0 {
			if sibling, hasSibling := p.warmHedgeSibling(ordered, i, minContextTokens); hasSibling {
				comp, hedgedErr, shouldFailover := p.completeStreamHedged(ctx, sink, messages, tools, opts, cand, sibling, i+1 < len(ordered), hedgeAfter, minContextTokens)
				if hedgedErr == nil {
					return comp, nil
				}
				if !shouldFailover {
					return nil, hedgedErr
				}
				lastErr = hedgedErr
				continue
			}
		}
		var emitted atomic.Bool
		var wrappedSink agent.StreamSink
		if sink != nil {
			wrappedSink = func(part string) error {
				if part != "" {
					emitted.Store(true)
				}
				return sink(part)
			}
		}
		callCtx := agent.WithSerialStreamBoundary(ctx, func() { emitted.Store(true) })
		comp, err := sp.CompleteStream(callCtx, wrappedSink, messages, tools, candidateSampleOpts(cand, opts, i+1 < len(ordered), minContextTokens)...)
		if err == nil {
			if p.circuit != nil {
				p.circuit.recordSuccess(cand.target.Account)
			}
			return comp, nil
		}
		lastErr = err
		if emitted.Load() {
			return nil, err
		}
		if overflow, reportedPrompt := isContextOverflowError(err); overflow {
			minContextTokens = contextRequiredTokens(minContextTokens, reportedPrompt, cand.target.ContextTokens)
			overflowFrom = cand.target.Account
			continue
		}
		if !isFailoverEligibleError(err) {
			if isChatTemplateRequestRejection(err) {
				return nil, p.skipChatTemplateRejection(cand, err)
			}
			return nil, err
		}
		if p.circuit != nil {
			p.circuit.recordFailure(cand.target.Account, err)
		}
		if i+1 < len(ordered) {
			next := ordered[i+1]
			if resErr := p.checkResidency(next); resErr != nil {
				return nil, fmt.Errorf("%w (after upstream error: %v)", resErr, err)
			}
			if p.circuit != nil {
				p.circuit.recordFailover(cand.target.Account, next.target.Account)
			}
		}
	}
	if lastErr == nil && overflowFrom != "" {
		return nil, fmt.Errorf("%w: prompt (~%d tokens) exceeds context_tokens on all admitted candidates for model %q",
			agent.ErrContextOverflow, minContextTokens, p.requestedModel)
	}
	if lastErr == nil {
		return nil, agent.ErrStreamingUnsupported
	}
	return nil, lastErr
}

func (p *failoverPlanner) effectiveHedgeDelay() time.Duration {
	if p.hedgeDelay > 0 {
		return p.hedgeDelay
	}
	if p.circuit != nil {
		return p.circuit.ttftP95()
	}
	return 0
}

func (p *failoverPlanner) warmHedgeSibling(ordered []failoverCandidate, excludeIdx, minContextTokens int) (failoverCandidate, bool) {
	for j, cand := range ordered {
		if j == excludeIdx {
			continue
		}
		if minContextTokens > 0 && !cand.target.FitsContext(minContextTokens) {
			continue
		}
		if p.checkResidency(cand) != nil {
			continue
		}
		if p.circuit != nil {
			if down, _ := p.circuit.isCoolingDown(cand.target.Account); down {
				continue
			}
		}
		if sp, ok := cand.planner.(agent.StreamingPlanner); ok && sp.StreamingSupported() {
			return cand, true
		}
	}
	return failoverCandidate{}, false
}

type hedgeAttemptResult struct {
	idx  int
	cand failoverCandidate
	comp *agent.Completion
	err  error
	ttft time.Duration
}

func (p *failoverPlanner) completeStreamHedged(
	ctx context.Context,
	sink agent.StreamSink,
	messages []agent.Message,
	tools []agent.ToolDef,
	opts []agent.SampleOpt,
	primary, sibling failoverCandidate,
	singleAttempt bool,
	hedgeAfter time.Duration,
	promptTokens int,
) (*agent.Completion, error, bool) {
	var winnerMu sync.Mutex
	winner := -1
	primaryCtx, cancelPrimary := context.WithCancel(ctx)
	hedgeCtx, cancelHedge := context.WithCancel(ctx)
	defer cancelPrimary()
	defer cancelHedge()

	firstByteCh := make(chan struct{})
	var firstByteOnce sync.Once
	results := make(chan hedgeAttemptResult, 2)

	runAttempt := func(idx int, cand failoverCandidate, callParent context.Context, cancelOther context.CancelFunc) {
		sp := cand.planner.(agent.StreamingPlanner)
		started := time.Now()
		var ttft time.Duration
		var ttftOnce sync.Once
		claimWin := func() bool {
			winnerMu.Lock()
			defer winnerMu.Unlock()
			if winner == -1 {
				winner = idx
				firstByteOnce.Do(func() { close(firstByteCh) })
				cancelOther()
				return true
			}
			return winner == idx
		}
		var wrappedSink agent.StreamSink
		if sink != nil {
			wrappedSink = func(part string) error {
				if part != "" {
					ttftOnce.Do(func() { ttft = time.Since(started) })
					if !claimWin() {
						return context.Canceled
					}
				}
				return sink(part)
			}
		}
		callCtx := agent.WithSerialStreamBoundary(callParent, func() {
			ttftOnce.Do(func() { ttft = time.Since(started) })
			claimWin()
		})
		comp, err := sp.CompleteStream(callCtx, wrappedSink, messages, tools, candidateSampleOpts(cand, opts, singleAttempt, promptTokens)...)
		if err == nil {
			claimWin()
		}
		results <- hedgeAttemptResult{idx: idx, cand: cand, comp: comp, err: err, ttft: ttft}
	}

	go runAttempt(0, primary, primaryCtx, cancelHedge)

	launched := 1
	timer := time.NewTimer(hedgeAfter)
	defer timer.Stop()

	var primaryEarly *hedgeAttemptResult
	select {
	case <-firstByteCh:
	case res := <-results:
		primaryEarly = &res
	case <-timer.C:
		launched = 2
		go runAttempt(1, sibling, hedgeCtx, cancelPrimary)
	case <-ctx.Done():
		cancelPrimary()
		<-results
		return nil, ctx.Err(), false
	}

	var collected [2]*hedgeAttemptResult
	if primaryEarly != nil {
		collected[0] = primaryEarly
	}
	remaining := launched
	if primaryEarly != nil {
		remaining--
	}
	for i := 0; i < remaining; i++ {
		res := <-results
		collected[res.idx] = &res
	}

	winnerMu.Lock()
	winIdx := winner
	winnerMu.Unlock()

	if winIdx >= 0 && collected[winIdx] != nil && collected[winIdx].err == nil {
		winRes := collected[winIdx]
		if p.circuit != nil {
			p.circuit.recordSuccess(winRes.cand.target.Account)
			p.circuit.recordTTFT(winRes.ttft)
			if winIdx == 1 {
				p.circuit.recordFailover(primary.target.Account, sibling.target.Account)
			}
		}
		return winRes.comp, nil, false
	}

	for _, res := range collected {
		if res != nil && res.err != nil && isChatTemplateRequestRejection(res.err) {
			return nil, p.skipChatTemplateRejection(res.cand, res.err), false
		}
	}
	if winIdx >= 0 && collected[winIdx] != nil && collected[winIdx].err != nil {
		return nil, collected[winIdx].err, false
	}
	var lastErr error
	for _, res := range collected {
		if res != nil && res.err != nil {
			lastErr = res.err
			if p.circuit != nil && isFailoverEligibleError(res.err) {
				p.circuit.recordFailure(res.cand.target.Account, res.err)
			}
		}
	}
	return nil, lastErr, isFailoverEligibleError(lastErr)
}
