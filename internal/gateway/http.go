package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/cacheobs"
	"github.com/anthony-chaudhary/fak/pkg/deploykit/probe"
	"github.com/anthony-chaudhary/fak/pkg/gatewayauth"
)

const maxBody = 4 << 20

const maxTokenizeBody = 1 << 20

const (
	healthAuthChallengeHeader = "X-Fak-Auth-Challenge"
	healthAuthProofHeader     = "X-Fak-Auth-Proof"
	healthAuthProofDomain     = "fak-health-v1\x00"
	healthAuthNonceBytes      = 32
)

type nativePromptEncoder interface {
	EncodePrompt(context.Context, []agent.Message, []agent.ToolDef, ...agent.SampleOpt) (agent.PromptEncoding, error)
}

const (
	// HeaderNativeCohortID names the coordinator cohort that served the turn.
	HeaderNativeCohortID = "x-fak-native-cohort-id"
	// HeaderNativeCohortSize names the coordinator membership of that cohort.
	HeaderNativeCohortSize = "x-fak-native-cohort-size"
	// HeaderNativeSharedPanels names how many panels the cohort shared.
	HeaderNativeSharedPanels = "x-fak-native-shared-panels"
)

const maxTranscriptBody = 32 << 20

type gatewayRoute struct {
	pattern string
	handler http.HandlerFunc
}

func (s *Server) routeTable() []gatewayRoute {
	return []gatewayRoute{
		{"/v1/fak/features", s.handleFeatures},
		{"/v1/fak/features/proof", s.handleFeatureProof},
		{"/v1/fak/tokenize", s.handleFakTokenize},
		{"/", s.handleHome},
		// A2A Agent-to-Agent protocol surface (#1019).
		{"/a2a/v1/messages", s.handleA2ASendMessage},
		{"/a2a/v1/tasks", s.handleA2AListTasks},
		{"/a2a/v1/agent-card", s.handleA2AGetExtendedAgentCard},
		// /a2a/v1/tasks/{id} subtree: GET reads one task, POST /cancel cancels it.
		{"/a2a/v1/tasks/", s.handleA2ATask},
		// OpenAI-compatible surface.
		{"/v1/chat/completions", s.handleChatCompletions},
		{"/v1/completions", s.handleCompletions},
		{"/v1/responses", s.handleResponses},
		{"/v1/responses/", s.handleResponsesRetrieve},
		{"/v1/embeddings", s.handleEmbeddings},
		{"/v1/moderations", s.handleModerations},
		{"/v1/decisions", s.handleDecisions},
		// Anthropic Messages surface.
		{"/v1/messages", s.handleAnthropicMessages},
		{"/v1/messages/count_tokens", s.handleAnthropicCountTokens},
		// Native Gemini generateContent surface (/v1beta/models/{model}:{method}).
		{"/v1beta/", s.handleGeminiGenerateContent},
		// fak-native surface â€” one POST, one verdict.
		{"/v1/fak/syscall", s.handleFakSyscall},
		{"/v1/fak/adjudicate", s.handleFakAdjudicate},
		{"/v1/fak/admit", s.handleFakAdmit},
		{"/v1/fak/changes", s.handleFakChanges},
		{"/v1/fak/events", s.handleFakEvents},
		{"/v1/fak/mcp", s.handleFakControlMCP},
		{"/v1/fak/vcache/score", s.handleFakVCacheScore},
		{"/v1/fak/vcache/actions", s.handleFakVCacheActions},
		{"/v1/fak/usage/cache-alignment", s.handleFakUsageCacheAlignment},
		{"/v1/fak/usage/ledger", s.handleFakUsageLedger},
		{"/v1/fak/session-audit/actions", s.handleFakSessionAuditActions},
		{"/v1/fak/ctxvalue", s.handleFakCtxValue},
		{"/v1/fak/revoke", s.handleFakRevoke},
		{"/v1/fak/context/change", s.handleFakContextChange},
		// Tier 0 hot-swap control plane: dynamic scalar configuration table (#10867).
		{"/v1/control/config", s.handleControlConfig},
		{"/v1/fak/control/config", s.handleControlConfig},
		// Shift-left dry-run validation, relational invariants, and canary auto-rollback (#10869).
		{"/v1/control/apply", s.handleControlApply},
		{"/v1/fak/control/apply", s.handleControlApply},
		{"/v1/control/events", s.handleControlEvents},
		{"/v1/fak/control/events", s.handleControlEvents},
		{"/v1/control/telemetry", s.handleControlTelemetry},
		{"/v1/fak/control/telemetry", s.handleControlTelemetry},
		{"/v1/fak/control/directives", s.handleControlDirectives},
		{"/v1/fak/control/directives/", s.handleControlDirectives},
		{"/v1/fak/policy", s.handleFakPolicyObserve},
		{"/v1/fak/policy/reload", s.handleFakPolicyReload},
		{"/v1/fak/policy/rollback", s.handleFakPolicyRollback},
		{"/v1/fak/cache/posture", s.handleFakCachePosture},
		{"/v1/fak/route/reload", s.handleFakRouteReload},
		{"/v1/fak/kv/reload", s.handleFakKVReload},
		{"/v1/fak/components", s.handleFakComponents},
		{"/v1/fak/components/reload", s.handleFakComponentsReload},
		{"/v1/fak/components/rollback", s.handleFakComponentsRollback},
		{"/v1/fak/trace/reset", s.handleFakTraceReset},
		{"/v1/fak/trace/", s.handleFakTraceObserve},
		{"/v1/fak/discovery/", s.handleFakSessionDiscovery},
		{"/v1/fak/session/changes", s.handleFakSessionChanges},
		{"/v1/fak/session/", s.handleFakSession},
		{"/v1/fak/sessions", s.handleFakSessions},
		{"/v1/fak/observation", s.handleFakObservation},
		{"/v1/fak/observation/requests", s.handleFakObservationRequests},
		{"/v1/fak/observation/engine", s.handleFakObservationEngine},
		{"/v1/fak/perf/recent", s.handleFakPerfRecent},
		{"/v1/fak/perf/phases", s.handleFakPerfPhases},
		{"/v1/fak/fleet", s.handleFakFleet},
		{"/v1/fak/capacity/tiers", s.handleFakCapacityTiers},
		{"/v1/fak/tasks", s.handleFakTasks},
		{"/v1/fak/sharedtask/", s.handleFakSharedTask},
		{"/v1/fak/agent/sessions", s.handleFakAgentSessions},
		{"/v1/fak/loops", s.handleFakLoops},
		{"/v1/fak/account/rehome", s.handleFakAccountRehome},
		{"/v1/router/status", s.handleRouterStatus},
		{"/v1/models", s.handleModels},
		{"/v1/leases", s.handleLeases},
		{"/v1/leases/", s.handleLeaseWrite},
		{"/v1/sessions", s.handleLeaseSessions},
		// MCP-over-HTTP, operational endpoints.
		{"/mcp", s.handleAuthenticatedMCPHTTP},
		{gatewayauth.KeyProofPath, s.handleKeyProof},
		{"/healthz", s.handleHealthWithAuthProof},
		{"/metrics", s.handleMetrics},
		{"/props", s.handleProps},
		{"/slots", s.handleSlots},
		{"/v1/serve/status", s.handleServeStatus},
		{"/debug/vars", s.handleDebugVars},
		{"/debug/guard-audit", handleGuardAuditDebug},
	}
}

func isControlDirectivePath(path string) bool {
	return path == durableControlDirectivePath || strings.HasPrefix(path, durableControlDirectivePath+"/")
}

func (s *Server) handleControlDirectives(w http.ResponseWriter, r *http.Request) {
	if s.controlIngress == nil || (s.requireKey == "" && s.keyset == nil) {
		writeControlReceipt(w, http.StatusServiceUnavailable,
			rejectedControlReceipt(ControlDirective{}, "unavailable", "journal_unavailable"))
		return
	}
	s.controlIngress.ServeHTTP(w, r)
}

func (s *Server) handleKeyProof(w http.ResponseWriter, r *http.Request) {
	gatewayauth.ServeKeyProof(w, r, s.requireKey)
}

func (s *Server) handleHealthWithAuthProof(w http.ResponseWriter, r *http.Request) {
	gatewayauth.WriteHealthProof(w, r, s.requireKey)
	s.handleHealth(w, r)
}

func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	for _, rt := range s.routeTable() {
		mux.HandleFunc(rt.pattern, rt.handler)
	}
	if err := probe.Mount(mux, probe.Hooks{Ready: s.handleReady, Version: probe.SelfVersion}); err != nil {
		panic("gateway: mount probe routes: " + err.Error())
	}
	mux.HandleFunc("/v1/fak/arms", s.handleFakArms)
	mux.HandleFunc("/v1/fak/arms/traffic", s.handleFakArmsTraffic)
	mux.HandleFunc("/v1/fak/arms/lease", s.handleFakArmsLease)
	mux.HandleFunc("/v1/fak/arms/limits", s.handleFakArmsLimits)
	mux.HandleFunc("/a2a/v1/director/digest", s.handleA2AGetDirectorDigest)
	if s.richDashboards != nil && s.richDashboards.proxyGrafana && s.richDashboards.proxy != nil {
		prefix := s.richDashboards.proxyPrefix
		if prefix == "" {
			prefix = "/grafana"
		}
		prefix = "/" + strings.Trim(prefix, "/")
		mux.Handle(prefix+"/", s.richDashboards.proxy)
	}
	return s.withFeatureActivations(s.withMetrics(s.withAuth(s.withNativeFeatureProof(mux))))
}

func (s *Server) ListenAndServe(ctx context.Context, addr string) error {
	if s.requireKey == "" && !loopbackOnly(addr) {
		s.logf("WARNING: binding %s with NO --require-key set â€” the kernel gateway is exposed without authentication", addr)
	}
	tBind := time.Now()
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		return err
	}
	s.startup.phase("listener-bind", time.Since(tBind))
	return s.Serve(ctx, ln)
}

func (s *Server) Serve(ctx context.Context, ln net.Listener) error {
	return s.ServeWrapped(ctx, ln, nil)
}

// ServeWrapped is Serve with an optional handler decorator. The decorated
// handler still runs through the gateway's own lifecycle (MarkReady, background
// loops, drain on shutdown), so /readyz reflects real startup state. wrap may
// be nil to serve the gateway handler unchanged.
func (s *Server) ServeWrapped(ctx context.Context, ln net.Listener, wrap func(http.Handler) http.Handler) error {
	handler := s.Handler()
	if wrap != nil {
		handler = wrap(handler)
	}
	writeTimeout := durEnv("FAK_HTTP_WRITE_TIMEOUT_S", serveWriteTimeoutDefault(plannerKind(s.planner)))
	drainTimeout := s.httpDrainTimeout
	if drainTimeout <= 0 {
		drainTimeout = defaultHTTPDrainTimeout(writeTimeout)
	}
	if a := ln.Addr(); a != nil {
		addr := a.String()
		s.boundAddr.Store(&addr)
	}
	hs := &http.Server{
		Handler:           handler,
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       durEnv("FAK_HTTP_READ_TIMEOUT_S", 30*time.Second),
		WriteTimeout:      writeTimeout,
		IdleTimeout:       durEnv("FAK_HTTP_IDLE_TIMEOUT_S", 120*time.Second),
		ErrorLog:          log.New(logfWriter{logf: s.logf}, "", 0),
	}
	if s.richDashboards != nil {
		defer s.richDashboards.close()
	}
	s.metrics.setHTTPWriteTimeout(hs.WriteTimeout)
	errc := make(chan error, 1)
	go func() { errc <- hs.Serve(nodelayListener(ln)) }()
	s.MarkReady()
	s.startLoops(ctx)
	if s.logf != nil {
		s.logf("fak gateway listening on http://%s (planner=%s engine=%s model=%s vdso=%v auth=%v)",
			ln.Addr(), plannerKind(s.planner), s.engineID, s.model, s.k.VDSOEnabled(), s.requireKey != "")
		if !s.warmup.pending() {
			s.logf("[READY] fak gateway is ready to accept requests on http://%s", ln.Addr())
		}
		s.logf("fak cache: %s", cacheBootSummary(cacheobs.Default.Snapshot()))
	}
	select {
	case <-ctx.Done():
		s.stopping.Store(true)
		if s.logf != nil {
			var inflight int64
			if s.metrics != nil {
				inflight = atomic.LoadInt64(&s.metrics.inflight)
			}
			s.logf("fak gateway shutdown: drain_timeout=%s inflight_requests=%d", drainTimeout, inflight)
		}
		s.stopLoops()
		shctx, cancel := context.WithTimeout(context.Background(), drainTimeout)
		defer cancel()
		return hs.Shutdown(shctx)
	case err := <-errc:
		return err
	}
}

func defaultHTTPDrainTimeout(writeTimeout time.Duration) time.Duration {
	if writeTimeout <= 0 {
		return 120 * time.Second
	}
	return writeTimeout + 10*time.Second
}

func parseHTTPDrainTimeout(raw string, def time.Duration) time.Duration {
	n, err := strconv.ParseInt(strings.TrimSpace(raw), 10, 64)
	if err != nil || n <= 0 || n > int64((1<<63-1)/time.Second) {
		return def
	}
	return time.Duration(n) * time.Second
}

type logfWriter struct {
	logf func(format string, args ...any)
}

func (w logfWriter) Write(p []byte) (int, error) {
	if w.logf != nil {
		w.logf("%s", strings.TrimRight(string(p), "\n"))
	}
	return len(p), nil
}

func cacheBootSummary(s cacheobs.Stats) string {
	if s.Turns == 0 {
		return "idle â€” realized KV-prefix reuse appears here per in-kernel turn (scrape /metrics fak_gateway_kv_prefix_* for the full family)"
	}
	return fmt.Sprintf("reuse %.0f%% (saved=%d tok) over %d turns (frozen=%d partial=%d cold=%d) â€” WITNESSED, by=vdso",
		s.ReuseRatio*100, s.ReusedTokens, s.Turns, s.FrozenTurns, s.PartialTurns, s.ColdTurns)
}

func nodelayListener(ln net.Listener) net.Listener {
	return &noDelayTCPListener{Listener: ln}
}

type noDelayTCPListener struct {
	net.Listener
}

// Accept returns the next connection from the wrapped listener with Nagle disabled (TCP_NODELAY) on any *net.TCPConn, best-effort.
func (l *noDelayTCPListener) Accept() (net.Conn, error) {
	c, err := l.Listener.Accept()
	if err != nil {
		return c, err
	}
	if tc, ok := c.(*net.TCPConn); ok {
		_ = tc.SetNoDelay(true)
	}
	return c, nil
}

func (s *Server) decodeSyscall(w http.ResponseWriter, r *http.Request) (SyscallRequest, bool) {
	if r.Method != http.MethodPost {
		writeErr(w, http.StatusMethodNotAllowed, "use POST")
		return SyscallRequest{}, false
	}
	var req SyscallRequest
	if !decodeRequestBody(w, r, &req) {
		return SyscallRequest{}, false
	}
	req.TraceID = s.useHTTPTrace(w, r, req.TraceID)
	return req, true
}

func (s *Server) handleFakTokenize(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	encoder, ok := s.planner.(nativePromptEncoder)
	if !ok {
		writeErr(w, http.StatusNotImplemented, "native prompt encoding unavailable")
		return
	}

	r.Body = http.MaxBytesReader(w, r.Body, maxTokenizeBody)
	decoder := json.NewDecoder(r.Body)
	var req ChatRequest
	if err := decoder.Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, "malformed request body: "+err.Error())
		return
	}
	normalizeChatMaxTokens(&req)
	var trailing any
	if err := decoder.Decode(&trailing); !errors.Is(err, io.EOF) {
		if err == nil {
			err = errors.New("multiple JSON values")
		}
		writeErr(w, http.StatusBadRequest, "malformed request body: "+err.Error())
		return
	}

	servedModel := strings.TrimSpace(s.model)
	if requested := strings.TrimSpace(req.Model); requested != "" && !sameServedModel(requested, servedModel) {
		writeErrCode(w, http.StatusBadRequest, "model_mismatch", "requested model does not match the loaded native model")
		return
	}
	encoding, err := encoder.EncodePrompt(r.Context(), req.Messages, req.Tools, nativeTokenizeSampleOpts(req)...)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, "native prompt encoding failed")
		return
	}
	if strings.TrimSpace(encoding.ModelID) != servedModel {
		writeErr(w, http.StatusInternalServerError, "native prompt encoding model identity mismatch")
		return
	}
	writeJSON(w, http.StatusOK, encoding)
}

func nativeTokenizeSampleOpts(req ChatRequest) []agent.SampleOpt {
	return []agent.SampleOpt{
		agent.WithModel(req.Model),
		agent.WithMaxTokens(req.MaxTokens),
		agent.WithTemperature(req.Temperature),
		agent.WithTopP(req.TopP),
		agent.WithStop(normalizeStop(req.Stop)),
		agent.WithResponseFormat(req.ResponseFormat),
		agent.WithToolChoice(req.ToolChoice),
		agent.WithLogitBias(req.LogitBias),
		agent.WithGuidedDecode(req.GuidedDecodeFields()),
		agent.WithFrequencyPenalty(req.FrequencyPenalty),
		agent.WithPresencePenalty(req.PresencePenalty),
		agent.WithReasoningEffort(req.ReasoningEffort),
		agent.WithMultimodalMode(req.DeclaredMultimodalMode()),
	}
}
