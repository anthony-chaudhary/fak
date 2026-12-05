package gateway

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/kvbudget"
	"github.com/anthony-chaudhary/fak/internal/model"
)

var ErrWarmupPanic = errors.New("backend startup warmup panicked")

const DefaultWarmupCeiling = 10 * time.Minute

const warmupCeilingEnv = "FAK_WARMUP_CEILING_S"

func warmupCeiling(getenv func(string) string) time.Duration {
	if getenv == nil {
		getenv = os.Getenv
	}
	v := getenv(warmupCeilingEnv)
	if v == "" {
		return DefaultWarmupCeiling
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return DefaultWarmupCeiling
	}
	if n < 0 {
		return 0
	}
	if n == 0 {
		return DefaultWarmupCeiling
	}
	return time.Duration(n) * time.Second
}

const warmupSeparateTurnEnv = "FAK_WARMUP_SEPARATE_TURN"

const DefaultDecodeConfirmTokens = 32

const decodeConfirmTokensEnv = "FAK_DECODE_CONFIRM_TOKENS"

func decodeConfirmTokens(getenv func(string) string) int {
	if getenv == nil {
		getenv = os.Getenv
	}
	v := strings.TrimSpace(getenv(decodeConfirmTokensEnv))
	if v == "" {
		return DefaultDecodeConfirmTokens
	}
	n, err := strconv.Atoi(v)
	if err != nil || n <= 0 {
		return 0
	}
	return n
}

type DecodeConfirmResult struct {
	Tokens    int
	Elapsed   time.Duration
	MsPerStep float64
}

type decodeConfirmState struct {
	lifecycle warmupProbeLifecycle
	mu        sync.Mutex
	sink      func(DecodeConfirmResult)
}

func (s *Server) SetDecodeConfirmSink(sink func(DecodeConfirmResult)) {
	if s == nil {
		return
	}
	s.decodeConfirm.mu.Lock()
	defer s.decodeConfirm.mu.Unlock()
	s.decodeConfirm.sink = sink
}

func (s *Server) runDecodeConfirm(ctx context.Context, ceiling time.Duration) error {
	if s == nil || s.planner == nil {
		return nil
	}
	s.decodeConfirm.mu.Lock()
	hasSink := s.decodeConfirm.sink != nil
	s.decodeConfirm.mu.Unlock()
	if !hasSink {
		return nil
	}
	n := decodeConfirmTokens(os.Getenv)
	if n <= 0 {
		return nil
	}
	start := time.Now()
	type outcome struct {
		comp *agent.Completion
		err  error
	}
	var out outcome
	if err := s.decodeConfirm.lifecycle.run(ctx, ceiling, func(probeCtx context.Context) {
		out.comp, out.err = s.completeBootProbe(probeCtx, []agent.Message{{Role: agent.RoleUser, Content: "decode-confirm"}}, agent.WithMaxTokens(n))
	}); err != nil {
		if s.logf != nil {
			if errors.Is(err, ErrWarmupTimeout) {
				s.logf("[DECODE-CONFIRM] skipped: probe did not return within %s", ceiling)
			} else {
				s.logf("[DECODE-CONFIRM] skipped: %v", err)
			}
		}
		return err
	}
	if out.err != nil {
		if s.logf != nil {
			s.logf("[DECODE-CONFIRM] probe failed (readiness unaffected): %v", out.err)
		}
		return nil
	}
	res := DecodeConfirmResult{Tokens: out.comp.Usage.CompletionTokens, Elapsed: time.Since(start)}
	if t := out.comp.Timings; t != nil && t.PredictedN > 0 && t.PredictedPerTokenMS > 0 {
		res.MsPerStep = t.PredictedPerTokenMS
	} else if res.Tokens > 0 {
		res.MsPerStep = res.Elapsed.Seconds() * 1000 / float64(res.Tokens)
	}
	if res.Tokens < 2 {
		if s.logf != nil {
			s.logf("[DECODE-CONFIRM] probe produced %d token(s); need >= 2 for a step rate (readiness unaffected)", res.Tokens)
		}
		return nil
	}
	if s.logf != nil {
		s.logf("[DECODE-CONFIRM] %d tokens in %s (%.1f ms/step)", res.Tokens, res.Elapsed.Round(time.Millisecond), res.MsPerStep)
	}
	s.decodeConfirm.mu.Lock()
	sink := s.decodeConfirm.sink
	s.decodeConfirm.mu.Unlock()
	if sink != nil {
		sink(res)
	}
	return nil
}

func (s *Server) coherenceProbeIsFirstDecode(getenv func(string) string) bool {
	if s.startupDecode.armedCount() <= 0 {
		return false
	}
	separate, err := strconv.ParseBool(getenv(warmupSeparateTurnEnv))
	return err == nil && !separate
}

type warmupGate struct {
	mu          sync.Mutex
	armed       bool
	complete    bool
	timeToReady time.Duration
	failed      bool
	failReason  string
	failMessage string
	failSite    *model.V41RefusalSite
}

func (g *warmupGate) arm() {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.complete {
		return
	}
	g.armed = true
}

func (g *warmupGate) markComplete(d time.Duration) {
	if d < 0 {
		d = 0
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.complete {
		return
	}
	g.armed, g.complete, g.timeToReady = true, true, d
	g.failed, g.failReason, g.failMessage, g.failSite = false, "", "", nil
}

func (g *warmupGate) pending() bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.armed && !g.complete
}

func (s *Server) completeBootProbe(ctx context.Context, msgs []agent.Message, opts ...agent.SampleOpt) (comp *agent.Completion, err error) {
	// Also fail closed for panic(nil) with legacy GODEBUG=panicnil=1.
	err = ErrWarmupPanic
	defer func() {
		if p := recover(); p != nil {
			comp = nil
			if cause, ok := p.(error); ok {
				err = fmt.Errorf("%w: %w", ErrWarmupPanic, cause)
			} else {
				err = fmt.Errorf("%w: %v", ErrWarmupPanic, p)
			}
		}
	}()
	return s.planner.Complete(agent.WithBootProbe(ctx), msgs, nil, opts...)
}

func (g *warmupGate) ready() (d time.Duration, ok bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if !g.complete {
		return 0, false
	}
	return g.timeToReady, true
}

func (s *Server) ArmWarmupGate() {
	if s == nil {
		return
	}
	s.warmup.arm()
}

func (s *Server) MarkWarmupComplete(d time.Duration) {
	if s == nil {
		return
	}
	s.warmup.markComplete(d)
	if s.logf != nil {
		addr := s.BoundAddr()
		if addr != "" {
			s.logf("[READY] server warmup completed in %v — gateway is ready on http://%s", d.Round(time.Millisecond), addr)
		} else {
			s.logf("[READY] server warmup completed in %v — gateway is ready", d.Round(time.Millisecond))
		}
	}
}

func (s *Server) RunWarmup(ctx context.Context) (time.Duration, error) {
	if s == nil {
		return 0, nil
	}
	if err := s.decodeConfirm.lifecycle.begin(); err != nil {
		return 0, err
	}
	defer s.decodeConfirm.lifecycle.end()
	// Readiness is already published; do not inject fresh synthetic traffic.
	if d, ready := s.warmup.ready(); ready {
		return d, nil
	}
	if s.planner == nil {
		s.MarkWarmupComplete(0)
		return 0, nil
	}
	start := time.Now()
	ceiling := warmupCeiling(os.Getenv)
	probeFailure := WarmupFailureCoherenceProbe
	if s.coherenceProbeIsFirstDecode(os.Getenv) {
		probeFailure = ""
	} else if err := s.runWarmupTurn(ctx, ceiling, start); err != nil {
		return time.Since(start), s.failWarmup(err, "")
	}
	if err := s.runStartupCoherenceProbe(ctx, ceiling); err != nil {
		return time.Since(start), s.failWarmup(err, probeFailure)
	}
	if err := s.runDecodeConfirm(ctx, ceiling); err != nil {
		return time.Since(start), s.failWarmup(err, "")
	}
	d := time.Since(start)

	if rep, ok := s.planner.(agent.KVMemoryReporter); ok {
		s.admissionMu.RLock()
		ctl := s.admissionCtl
		s.admissionMu.RUnlock()
		if cap, found := kvStatsWarmupCapacity(rep.KVMemoryStats(), ctl); found {
			s.SetWarmupCapacity(cap)
		}
	} else if rep, ok := s.planner.(WarmupCapacityReporter); ok {
		if c, okCap := rep.WarmupCapacity(); okCap {
			s.SetWarmupCapacity(c)
		}
	} else if rep, ok := s.planner.(interface {
		WarmupCapacity() kvbudget.WarmupCapacity
	}); ok {
		s.SetWarmupCapacity(rep.WarmupCapacity())
	} else if rep, ok := s.planner.(interface {
		WarmupBlockCapacity() (kvbudget.WarmupBlockCapacity, bool)
	}); ok {
		if bc, okBC := rep.WarmupBlockCapacity(); okBC {
			s.SetWarmupBlockCapacity(bc)
		}
	}
	if err := s.fixedWarmupAdmissionError(); err != nil {
		return d, s.failWarmup(err, "")
	}
	if err := ctx.Err(); err != nil {
		return d, s.failWarmup(err, "")
	}
	s.MarkWarmupComplete(d)
	return d, nil
}

func (s *Server) runWarmupTurn(ctx context.Context, ceiling time.Duration, start time.Time) error {
	msgs := []agent.Message{{Role: agent.RoleUser, Content: "warmup"}}
	done := make(chan struct{})
	var compErr error
	go func() {
		_, compErr = s.completeBootProbe(ctx, msgs, agent.WithMaxTokens(1))
		close(done)
	}()
	var timeout <-chan time.Time
	if ceiling > 0 {
		timer := time.NewTimer(ceiling)
		defer timer.Stop()
		timeout = timer.C
	}
	select {
	case <-done:
		return compErr
	case <-ctx.Done():
		return ctx.Err()
	case <-timeout:
		return fmt.Errorf("%w after %s (ceiling %s); the backend forward never returned its first token — readiness held as warmup_failed",
			ErrWarmupTimeout, time.Since(start).Round(time.Millisecond), ceiling)
	}
}

func (s *Server) checkWarmupPending(w http.ResponseWriter) bool {
	if s == nil {
		return false
	}
	if reason, _, failed := s.warmup.failure(); failed {
		// No Retry-After: nothing re-runs a failed warmup, so a retry cannot succeed.
		writeErrCode(w, http.StatusServiceUnavailable, "warmup_failed", "backend startup warmup failed ("+reason+"); the serve is not ready")
		return true
	}
	if blocked, _, reason := s.agentWarm.admit(); blocked {
		w.Header().Set("Retry-After", "1")
		msg := "server agent cache is warming up; please retry shortly"
		if reason != "" {
			msg = "server agent cache is not warm (" + reason + "); please retry shortly"
		}
		writeErrCode(w, http.StatusServiceUnavailable, "agent_warm_pending", msg)
		return true
	}
	if !s.warmup.pending() {
		return false
	}
	w.Header().Set("Retry-After", "1")
	writeErrCode(w, http.StatusServiceUnavailable, "warmup_pending", "server is warming up; please retry shortly")
	return true
}

const (
	AgentWarmUnconfigured = "unconfigured"
	AgentWarmPending      = "pending"
	AgentWarmReady        = "ready"
	AgentWarmDegraded     = "degraded"
	AgentWarmUnsupported  = "unsupported"
)

type AgentWarmProfile struct {
	Tenant           string
	Agent            string
	Inputs           agent.WarmPrefixInputs
	RequireLiveClaim bool
}

type AgentWarmWarmer interface {
	DeriveWarmPrefix(tenant, agent string, in agent.WarmPrefixInputs) (agent.WarmPrefixSpec, error)
	WarmPrefix(ctx context.Context, spec agent.WarmPrefixSpec) (agent.WarmReceipt, error)
}

type agentWarmInputInstaller interface {
	SetWarmPrefixInputs(agent.WarmPrefixInputs)
}

type agentWarmGate struct {
	mu               sync.Mutex
	configured       bool
	spec             agent.WarmPrefixSpec
	requireLiveClaim bool

	status  string
	reason  string
	receipt *agent.WarmReceipt
}

func (g *agentWarmGate) configure(spec agent.WarmPrefixSpec, requireLiveClaim bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.configured = true
	g.spec = spec
	g.requireLiveClaim = requireLiveClaim
	g.status = AgentWarmPending
	g.reason = ""
	g.receipt = nil
}

func (g *agentWarmGate) observe(receipt agent.WarmReceipt, unsupported bool, err error) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if !g.configured {
		g.status = AgentWarmUnconfigured
		g.receipt = nil
		return
	}
	g.receipt = nil
	switch {
	case unsupported:
		g.status = AgentWarmUnsupported
		g.reason = receipt.Reason
		if g.reason == "" {
			g.reason = "unsupported"
		}
		return
	case err != nil:
		g.status = AgentWarmDegraded
		g.reason = receipt.Reason
		if g.reason == "" {
			g.reason = "warm_error"
		}
		return
	}
	switch {
	case receipt.Identity == "" || receipt.Identity != g.spec.Identity:
		g.status = AgentWarmDegraded
		g.reason = "identity_mismatch"
		return
	case !receipt.Ready:
		g.status = AgentWarmDegraded
		g.reason = receipt.Reason
		if g.reason == "" {
			g.reason = "not_ready"
		}
		return
	case receipt.RestoredTokens < receipt.RequestedTokens || receipt.RestoredTokens <= 0:
		g.status = AgentWarmDegraded
		g.reason = "partial_restore"
		return
	case receipt.Status != agent.WarmStatusReady:
		g.status = AgentWarmDegraded
		g.reason = "status_not_ready"
		return
	}
	if g.requireLiveClaim {
		if receipt.Claim == nil {
			g.status = AgentWarmDegraded
			g.reason = "claim_absent"
			return
		}
		if !receipt.Claim.Live {
			g.status = AgentWarmDegraded
			g.reason = receipt.Claim.Reason
			if g.reason == "" {
				g.reason = "claim_not_live"
			}
			return
		}
	}
	g.status = AgentWarmReady
	g.reason = ""
	r := receipt
	g.receipt = &r
}

func (g *agentWarmGate) admit() (blocked bool, status, reason string) {
	g.mu.Lock()
	defer g.mu.Unlock()
	switch g.status {
	case AgentWarmPending, AgentWarmDegraded:
		return true, g.status, g.reason
	default:
		return false, g.status, g.reason
	}
}

func (g *agentWarmGate) snapshot() (status, reason string, receipt *agent.WarmReceipt, configured bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.status, g.reason, g.receipt, g.configured
}

func (s *Server) SetAgentWarmProfile(spec AgentWarmProfile) (string, error) {
	if s == nil {
		return "", ErrAgentWarmUnconfigured
	}
	warmer, ok := s.planner.(AgentWarmWarmer)
	if !ok {
		return "", ErrAgentWarmUnconfigured
	}
	desc, err := warmer.DeriveWarmPrefix(spec.Tenant, spec.Agent, spec.Inputs)
	if err != nil {
		return "", err
	}
	if installer, ok := s.planner.(agentWarmInputInstaller); ok {
		installer.SetWarmPrefixInputs(spec.Inputs)
	}
	s.agentWarm.configure(desc, spec.RequireLiveClaim)
	return desc.Identity, nil
}

func (s *Server) RunAgentWarmup(ctx context.Context) (agent.WarmReceipt, error) {
	if s == nil {
		return agent.WarmReceipt{}, ErrAgentWarmUnconfigured
	}
	warmer, ok := s.planner.(AgentWarmWarmer)
	if !ok {
		s.agentWarm.observe(agent.WarmReceipt{}, true, ErrAgentWarmUnconfigured)
		return agent.WarmReceipt{}, ErrAgentWarmUnconfigured
	}
	spec, configured := s.agentWarm.configuration()
	if !configured {
		return agent.WarmReceipt{}, ErrAgentWarmUnconfigured
	}
	ctx = agent.WithPrefixCacheIdentity(ctx, spec.Scope.Tenant, spec.Scope.Agent)
	receipt, err := warmer.WarmPrefix(ctx, spec)
	unsupported := errors.Is(err, agent.ErrWarmPrefixUnsupported)
	s.agentWarm.observe(receipt, unsupported, err)
	return receipt, err
}

func (g *agentWarmGate) configuration() (agent.WarmPrefixSpec, bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.spec, g.configured
}

var ErrAgentWarmUnconfigured = errors.New("gateway: agent warm profile is not configured")
