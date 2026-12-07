package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net"
	"net/http"
	"os"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/compute"
	computestrix "github.com/anthony-chaudhary/fak/internal/compute/strix"
	"github.com/anthony-chaudhary/fak/internal/gateway"
	"github.com/anthony-chaudhary/fak/internal/gpulease"
	"github.com/anthony-chaudhary/fak/internal/hfhub"
	"github.com/anthony-chaudhary/fak/internal/macfit"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/modelreg"
	"github.com/anthony-chaudhary/fak/internal/pathutil"
	"github.com/anthony-chaudhary/fak/internal/tokenizer"
)

const (
	defaultTurnkeyReadHeaderTimeout = 10 * time.Second
	defaultTurnkeyShutdownTimeout   = 5 * time.Second
)

var upTurnkeyListen = net.Listen

type turnkeyServer struct {
	plan                 macfit.TurnkeyProfile
	topo                 upGPUTopology
	accelReport          upAccelerationReport
	mock                 bool
	engineID             string
	planner              agent.Planner
	native               *turnkeyNativeResources
	metalDecision        serveMetalDecision
	listener             net.Listener
	boundAddr            string
	httpServer           *http.Server
	residencyRelease     func()
	requestCount         int64
	totalTokens          int64
	mu                   sync.Mutex
	stopping             bool
	releaseRequested     bool
	activeRequests       int
	admittedTotal        int64
	shedTotal            int64
	residencyOnce        sync.Once
	ready                *readinessGate
	agentWarm            *turnkeyAgentWarmGate
	agentWarmReleaseOnce sync.Once
	adjudicator          *gateway.Server
	idleExit             *gpuIdleExitGovernor
	memGuard             *memGuardGovernor
	stop                 func()
	stopOnce             sync.Once
	done                 chan struct{}
}

type readinessGate struct {
	mu       sync.Mutex
	armed    bool
	complete bool
}

func (g *readinessGate) armWarming() {
	if g == nil {
		return
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	g.armed = true
	g.complete = false
}

func (g *readinessGate) markReady() {
	if g == nil {
		return
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	g.armed = true
	g.complete = true
}

func (g *readinessGate) pending() bool {
	if g == nil {
		return false
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.armed && !g.complete
}

func (g *readinessGate) readyState() (state string, isReady bool) {
	if g == nil {
		return "ok", true
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.armed && !g.complete {
		return "warming_up", false
	}
	return "ok", true
}

func (s *turnkeyServer) Addr() string {
	return s.boundAddr
}

func (s *turnkeyServer) armGPUIdleExit(idle time.Duration) {
	if s == nil || s.stop == nil || idle <= 0 {
		return
	}
	s.mu.Lock()
	s.idleExit = newGPUIdleExitGovernor(idle, s.stop, func(format string, args ...any) {
		fmt.Fprintf(os.Stderr, format+"\n", args...)
	})
	s.mu.Unlock()
}

func (s *turnkeyServer) armMemGuard(limit uint64, sustain time.Duration) {
	if s == nil || s.stop == nil || limit == 0 {
		return
	}
	logf := func(format string, args ...any) {
		fmt.Fprintf(os.Stderr, format+"\n", args...)
	}
	s.mu.Lock()
	s.memGuard = newMemGuardGovernor(limit, defaultMemGuardInterval, sustain, processRSSBytes, s.stop, logf)
	if s.memGuard != nil {
		s.memGuard.onStop = func(ev memGuardStopEvent) { recordMemGuardStop(ev, logf) }
	}
	s.mu.Unlock()
}

func (s *turnkeyServer) Plan() macfit.TurnkeyProfile {
	return s.plan
}

func (s *turnkeyServer) Planner() agent.Planner {
	return s.planner
}

func (s *turnkeyServer) Shutdown(ctx context.Context) error {
	s.mu.Lock()
	s.stopping = true
	idleExit := s.idleExit
	memGuard := s.memGuard
	s.mu.Unlock()
	idleExit.close()
	memGuard.close()
	var err error
	if s.httpServer != nil {
		err = s.httpServer.Shutdown(ctx)
	}
	s.requestResidencyRelease()
	s.releaseTurnkeyAgentWarm()
	return err
}

func (s *turnkeyServer) Close() error {
	s.mu.Lock()
	s.stopping = true
	idleExit := s.idleExit
	memGuard := s.memGuard
	s.mu.Unlock()
	idleExit.close()
	memGuard.close()
	var err error
	if s.httpServer != nil {
		err = s.httpServer.Close()
	}
	s.requestResidencyRelease()
	s.releaseTurnkeyAgentWarm()
	return err
}

func (s *turnkeyServer) releaseResidency() {
	s.residencyOnce.Do(func() {
		if s.residencyRelease != nil {
			s.residencyRelease()
		}
		_ = s.native.Close()
		if s.adjudicator != nil {
			s.adjudicator.Close()
		}
	})
}

func (s *turnkeyServer) requestResidencyRelease() {
	s.mu.Lock()
	s.releaseRequested = true
	idle := s.activeRequests == 0
	s.mu.Unlock()
	if idle {
		s.releaseResidency()
	}
}

func (s *turnkeyServer) beginChatRequest() bool {
	return s.admitChatRequest() == admissionGranted
}

func (s *turnkeyServer) endChatRequest() {
	s.mu.Lock()
	s.activeRequests--
	release := s.releaseRequested && s.activeRequests == 0
	idleExit := s.idleExit
	s.mu.Unlock()
	if idleExit != nil {
		idleExit.requestEnded()
	}
	if release {
		s.releaseResidency()
	}
}

func (s *turnkeyServer) readiness() (ready bool, state string, reason string) {
	if readyState, isReady := s.ready.readyState(); !isReady {
		return false, readyState, "boot warmup in flight"
	}
	if blocked, status, why := s.agentWarm.admit(); blocked {
		if why == "" {
			why = "agent cache is warming up"
		}
		return false, status, why
	}
	s.mu.Lock()
	stopping := s.stopping
	s.mu.Unlock()
	if stopping {
		return false, "stopping", "server is stopping"
	}
	if s.admissionStarved() {
		return false, readinessAdmissionStarved, readinessAdmissionStarved
	}
	return true, "ok", ""
}

func newInKernelChatPlanner(model *fakmodel.Model, tok *tokenizer.Tokenizer, modelID string, q4k bool, backend compute.Backend, metal bool) *agent.InKernelPlanner {
	return newTurnkeyInKernelPlanner(model, tok, modelID, q4k, backend, metal, 0)
}

func newTurnkeyInKernelPlanner(model *fakmodel.Model, tok *tokenizer.Tokenizer, modelID string, q4k bool, backend compute.Backend, metal bool, contextTokens int) *agent.InKernelPlanner {
	kvPrec, err := resolveUpKVPrecision("")
	if err != nil {
		panic(err)
	}
	halo, _, err := computestrix.DetectPhysicalGFX1151("", "")
	if err != nil {
		panic(&haloHardwareDetectionError{Cause: err})
	}
	return agent.NewInKernelPlannerWithConfig(model, tok, modelID, q4k, backend, metal, agent.InKernelPlannerConfig{
		ContextTokens:          contextTokens,
		CompactHistoryBudget:   agent.DeriveCompactHistoryBudget(contextTokens, 0),
		KVPrecision:            kvPrec,
		BatchDecode:            true,
		RequireDeviceExecution: halo,
		IncrementalContext:     true,
	})
}

func startTurnkeyServer(ctx context.Context, plan macfit.TurnkeyProfile, addr string, mock bool, custom ...*agent.InKernelPlanner) (*turnkeyServer, error) {
	return startTurnkeyServerWithTopology(ctx, plan, resolveTurnkeyTopologyAndMemory(0), addr, mock, custom...)
}

func startTurnkeyServerWithTopology(ctx context.Context, plan macfit.TurnkeyProfile, topo upGPUTopology, addr string, mock bool, custom ...*agent.InKernelPlanner) (*turnkeyServer, error) {
	contextTokens, err := turnkeyContextTokens(plan.ContextBudgetTokens)
	if err != nil {
		return nil, err
	}
	planner, native, nativeModelPath, capturedMetalDecision, inkling2Release, err := resolveTurnkeyPlanner(ctx, plan, topo, contextTokens, mock, custom)
	if err != nil {
		return nil, err
	}
	ready := &readinessGate{}
	ready.armWarming()
	if contextWindow := turnkeyPlannerContextWindow(planner); contextWindow > 0 {
		plan.ContextBudgetTokens = uint64(contextWindow)
	}

	if addr == "" {
		addr = "127.0.0.1:8080"
	}
	agentWarm := &turnkeyAgentWarmGate{}
	agentWarmWorkspace := resolveUpAgentWarmWorkspace("")
	agentWarmArmed := installTurnkeyAgentWarmForPlanner(planner, agentWarm, agentWarmWorkspace, os.Stderr)
	if agentWarmArmed && native != nil {
		installServeAuxWarm(planner, serveAuxWarmFactsFor(native.Model, nativeModelPath, agentWarmWorkspace), os.Getenv, os.Stderr, "up")
	}
	engineID := "inkernel"
	if mock {
		engineID = "mock"
	}
	adjudicator, err := newTurnkeyToolAdjudicator(engineID)
	if err != nil {
		_ = native.Close()
		if inkling2Release != nil {
			inkling2Release()
		}
		return nil, fmt.Errorf("tool-call adjudicator: %w", err)
	}
	ready.markReady()
	ln, err := upTurnkeyListen("tcp", addr)
	if err != nil {
		adjudicator.Close()
		_ = native.Close()
		if inkling2Release != nil {
			inkling2Release()
		}
		return nil, fmt.Errorf("listen on %s: %w", addr, err)
	}

	accelReport := buildTurnkeyAccelerationReport(topo, plan, plan.KVPrecision, mock, native)
	ts := &turnkeyServer{
		plan:          plan,
		topo:          topo,
		accelReport:   accelReport,
		mock:          mock,
		engineID:      engineID,
		planner:       planner,
		adjudicator:   adjudicator,
		metalDecision: capturedMetalDecision,
		native:        native,
		listener:      ln,
		boundAddr:     ln.Addr().String(),
		ready:         ready,
		done:          make(chan struct{}),
		agentWarm:     agentWarm,
	}
	if agentWarmArmed {
		go func() { ts.runTurnkeyAgentWarmup(ctx) }()
	}
	ts.stop = func() {
		ts.stopOnce.Do(func() {
			shutdownCtx, cancel := context.WithTimeout(context.Background(), defaultTurnkeyShutdownTimeout)
			defer cancel()
			if err := ts.Shutdown(shutdownCtx); err != nil {
				_ = ts.Close()
			}
			close(ts.done)
		})
	}
	if native != nil {
		ts.residencyRelease = func() { native.ReleaseAdmission() }
	} else if inkling2Release != nil {
		ts.residencyRelease = inkling2Release
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", ts.handleHealthz)
	mux.HandleFunc("/readyz", ts.handleReadyz)
	mux.HandleFunc("/v1/models", ts.handleModels)
	mux.HandleFunc("/v1/chat/completions", ts.handleChatCompletions)
	mux.HandleFunc("/v1/completions", ts.handleCompletions)
	mux.HandleFunc("/v1/fak/tokenize", ts.handleTokenize)

	ts.httpServer = &http.Server{
		Handler:           mux,
		ReadHeaderTimeout: defaultTurnkeyReadHeaderTimeout,
	}

	go func() {
		if err := ts.httpServer.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			fmt.Fprintf(os.Stderr, "turnkey server serve error: %v\n", err)
			ts.stop()
		}
	}()

	return ts, nil
}

func resolveTurnkeyPlanner(ctx context.Context, plan macfit.TurnkeyProfile, topo upGPUTopology, contextTokens int, mock bool, custom []*agent.InKernelPlanner) (agent.Planner, *turnkeyNativeResources, string, serveMetalDecision, func(), error) {
	if mock {
		return nil, nil, "", serveMetalDecision{}, nil, nil
	}
	if len(custom) > 0 && custom[0] != nil {
		return custom[0], nil, "", serveMetalDecision{}, nil, nil
	}
	modelRef := plan.Tier.ModelID
	if modelRef == "" {
		modelRef = modelreg.DefaultAlias
	}
	ref := resolveTurnkeyModelRef(modelRef)
	explicit := turnkeyRefIsExplicit(modelRef) || turnkeyPlanIsNonTierOverride(plan)
	ref, _ = modelreg.Resolve(ref)
	if err := validateTurnkeyArtifact(plan.Tier, describeTurnkeyArtifact(ref, explicit)); err != nil {
		return nil, nil, "", serveMetalDecision{}, nil, err
	}
	ref = pathutil.ExpandTilde(ref)
	if hfhub.IsURI(ref) {
		resolved, err := fetchModelArtifact(ctx, ref, os.Stderr)
		if err != nil {
			return nil, nil, "", serveMetalDecision{}, nil, fmt.Errorf("fetch %s: %w", ref, err)
		}
		ref = resolved
	}
	if _, err := os.Stat(ref); err != nil {
		return nil, nil, "", serveMetalDecision{}, nil, fmt.Errorf("model %q (%s) is not a known alias, an hf:// URI, or an existing .gguf path", plan.Tier.ModelID, ref)
	}
	if err := validateTurnkeyArtifact(plan.Tier, describeTurnkeyArtifact(ref, explicit)); err != nil {
		return nil, nil, "", serveMetalDecision{}, nil, err
	}
	if serveIsInkling2GGUF(ref) {
		planner, release, err := openTurnkeyInkling2(ref, plan.Tier.ModelID)
		if err != nil {
			return nil, nil, "", serveMetalDecision{}, nil, err
		}
		return planner, nil, "", serveMetalDecision{}, release, nil
	}
	deps := defaultTurnkeyNativeLoadDeps()
	deps.fitOverride = turnkeyTopologyFitBudget(topo, plan.MemoryBytes)
	deps.fitFloor = deps.fitOverride
	resolveBackend := deps.resolveBackend
	admitMetal := deps.admitAndLoad
	var selectedBackend compute.Backend
	deps.resolveBackend = func() (compute.Backend, error) {
		backend, err := resolveBackend()
		selectedBackend = backend
		return backend, err
	}
	deps.admitAndLoad = func(metal bool, path string, load func(), fitFloor *serveFitBudget) (func(), error) {
		if selectedBackend != nil && selectedBackend.Name() == "vulkan" {
			return loadLocalLauncherModelWithVulkanLease(true, path, gpulease.Options{}, load)
		}
		return admitMetal(metal, path, load, fitFloor)
	}
	native, err := loadTurnkeyNativeResourcesWith(ctx, ref, plan.Tier.ModelID, contextTokens, deps)
	if err != nil {
		return nil, nil, "", serveMetalDecision{}, nil, err
	}
	if env, envErr := solveTurnkeyServeEnvelope(plan, plan.KVPrecision, topo, native.Backend, native.Model, native.Startup.MTPActive); envErr == nil {
		native.Startup.Envelope = env
	}
	metalDecision := native.Startup.MetalDecision
	if metalDecision == (serveMetalDecision{}) && runtime.GOOS == "darwin" &&
		(native.Startup.BackendName == "" || native.Startup.BackendName == "cpu") {
		metalDecision = serveMetalDecision{live: native.Startup.MetalLive}
		if !metalDecision.live && native.Startup.MetalCompiled {
			metalDecision.skippedBecause = skipReasonNoDevice
		} else if !metalDecision.live {
			metalDecision.skippedBecause = skipReasonNotCompiled
		}
	}
	return native.Planner, native, ref, metalDecision, nil, nil
}

func (s *turnkeyServer) accelerationReport() upAccelerationReport {
	if s == nil {
		return upAccelerationReport{}
	}
	if len(s.accelReport.Features) > 0 {
		return s.accelReport
	}
	return buildTurnkeyAccelerationReport(s.topo, s.plan, s.plan.KVPrecision, s.mock, s.native)
}

func turnkeyPlannerContextWindow(planner agent.Planner) int {
	if contextual, ok := planner.(interface{ ContextWindow() int }); ok {
		return contextual.ContextWindow()
	}
	return 0
}

func turnkeyMaxOutputTokens(contextTokens uint64) int {
	const defaultMax = 1024
	if contextTokens > 0 && contextTokens < defaultMax {
		return int(contextTokens)
	}
	return defaultMax
}

type chatCompletionResponse = gateway.ChatResponse
type chatCompletionRequest = gateway.ChatRequest
type chatCompletionMessage = agent.Message

func (s *turnkeyServer) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	switch s.admitChatRequest() {
	case admissionGranted:
	case admissionAtCapacity:
		writeTurnkeyBackpressure(w, "server_at_capacity", s.capacity().MaxSessions)
		return
	default:
		http.Error(w, "server stopping", http.StatusServiceUnavailable)
		return
	}
	defer s.endChatRequest()

	decoded, herr := decodeTurnkeyChatRequest(r.Body, s.plan.Tier.ModelID)
	if herr != nil {
		herr.write(w)
		return
	}
	req, modelID := decoded.Req, decoded.ModelID
	if req.Stream && !s.mock {
		if sp, ok := s.planner.(agent.StreamingPlanner); ok && sp.StreamingSupported() {
			s.handleChatCompletionsStream(w, r, req, modelID, sp)
			return
		}
	}

	promptTokens := 0
	compTokens := 0
	totalTokens := 0
	finishReason := "stop"
	answer := agent.Message{Role: agent.RoleAssistant}
	var usage agent.Usage
	var nativeReceipt *fakmodel.NativeInferenceReceipt
	var adjudications []gateway.ToolAdjudication

	if !s.mock && s.planner != nil {
		sampleOpts := turnkeyChatSampleOpts(req, s.plan.ContextBudgetTokens)
		if req.Fak != nil {
			sampleOpts = append(sampleOpts, agent.WithNativeInferenceReceipt(req.Fak.NativeInferenceReceipt))
		}
		comp, err := s.planner.Complete(turnkeyRequestContext(r.Context()), req.Messages, req.Tools, sampleOpts...)
		if err != nil {
			s.writeInferenceError(w, err)
			return
		}
		if comp.ToolCallsDropped && len(comp.Message.ToolCalls) == 0 {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadGateway)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"error": map[string]any{
					"message": "upstream tool-call format not recognized; refusing to skip adjudication",
					"type":    "server_error",
					"code":    "tool_call_conformance",
				},
			})
			return
		}
		answer = comp.Message
		if answer.Role == "" {
			answer.Role = agent.RoleAssistant
		}
		promptTokens = comp.Usage.PromptTokens
		compTokens = comp.Usage.CompletionTokens
		totalTokens = comp.Usage.TotalTokens
		usage = comp.Usage
		nativeReceipt = comp.NativeInference
		if comp.FinishReason != "" {
			finishReason = comp.FinishReason
		}
		if len(answer.ToolCalls) > 0 {
			adjudicator, err := s.toolAdjudicator()
			if err != nil {
				writeTurnkeyAdjudicationUnavailable(w)
				return
			}
			finishReason, adjudications = adjudicator.AdjudicateAssistantTurn(r.Context(), &answer, req.Tools, finishReason, turnkeyRequestTrace(r))
		}
		if len(answer.ToolCalls) > 0 {
			finishReason = "tool_calls"
		} else if compTokens == 0 && answer.Content != "" {
			compTokens = len(strings.Fields(answer.Content))
			if compTokens == 0 {
				compTokens = 1
			}
			totalTokens = promptTokens + compTokens
		}
	} else {
		lastUserContent := ""
		for _, m := range req.Messages {
			words := len(strings.Fields(m.Content))
			promptTokens += words + 4
			if m.Role == "user" {
				lastUserContent = m.Content
			}
		}
		if promptTokens == 0 {
			promptTokens = 8
		}

		chatWord := metalStampChatWord(s.metalDecision.live)
		if lastUserContent != "" {
			answer.Content = fmt.Sprintf("Turnkey %s completion locally (%s). Probed system RAM with %.1f%% headroom. Processed: %s",
				s.plan.Tier.Name, chatWord, s.plan.HeadroomRatio*100, lastUserContent)
		} else {
			answer.Content = fmt.Sprintf("Turnkey %s completion locally via %s. Ready to assist.", s.plan.Tier.Name, chatWord)
		}

		compTokens = len(strings.Fields(answer.Content))
		if compTokens == 0 {
			compTokens = 12
		}
		totalTokens = promptTokens + compTokens
	}
	usage.PromptTokens = promptTokens
	usage.CompletionTokens = compTokens
	usage.TotalTokens = totalTokens

	atomic.AddInt64(&s.requestCount, 1)
	atomic.AddInt64(&s.totalTokens, int64(compTokens))

	created := time.Now().Unix()
	cmplID := fmt.Sprintf("chatcmpl-%d", time.Now().UnixNano())

	if req.Stream {
		writeTurnkeyBufferedChatSSE(w, cmplID, created, modelID, answer, finishReason, usage, adjudications)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	resp := gateway.ChatResponse{
		ID:      cmplID,
		Object:  "chat.completion",
		Created: created,
		Model:   modelID,
		Choices: []gateway.ChatChoice{
			{
				Index:        0,
				Message:      answer,
				FinishReason: finishReason,
			},
		},
		Usage: usage,
	}
	if len(adjudications) > 0 {
		resp.Fak = &gateway.FakExt{Adjudications: adjudications}
	}
	if req.Fak != nil && req.Fak.NativeInferenceReceipt {
		if resp.Fak == nil {
			resp.Fak = &gateway.FakExt{}
		}
		resp.Fak.NativeInferenceReceipt = nativeReceipt
	}
	_ = json.NewEncoder(w).Encode(resp)
}

func writeTurnkeyBufferedChatSSE(w http.ResponseWriter, cmplID string, created int64, modelID string, answer agent.Message, finishReason string, usage agent.Usage, adjudications []gateway.ToolAdjudication) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)
	flusher, _ := w.(http.Flusher)

	sendChunk := func(delta map[string]any, finishReason *string) {
		chunk := map[string]any{
			"id":      cmplID,
			"object":  "chat.completion.chunk",
			"created": created,
			"model":   modelID,
			"choices": []map[string]any{
				{
					"index":         0,
					"delta":         delta,
					"finish_reason": finishReason,
				},
			},
		}
		if finishReason != nil {
			chunk["usage"] = usage
			if len(adjudications) > 0 {
				chunk["fak"] = gateway.FakExt{Adjudications: adjudications}
			}
		}
		raw, _ := json.Marshal(chunk)
		_, _ = fmt.Fprintf(w, "data: %s\n\n", raw)
		if flusher != nil {
			flusher.Flush()
		}
	}

	sendChunk(map[string]any{"role": "assistant"}, nil)
	if answer.ReasoningContent != "" {
		sendChunk(map[string]any{"reasoning_content": answer.ReasoningContent}, nil)
	}
	if answer.Content != "" {
		sendChunk(map[string]any{"content": answer.Content}, nil)
	}
	if len(answer.ToolCalls) > 0 {
		calls := make([]gateway.ChatDeltaToolCall, 0, len(answer.ToolCalls))
		for i, call := range answer.ToolCalls {
			calls = append(calls, gateway.ChatDeltaToolCall{Index: i, ID: call.ID, Type: call.Type, Function: call.Function})
		}
		sendChunk(map[string]any{"tool_calls": calls}, nil)
	}
	stop := finishReason
	sendChunk(map[string]any{}, &stop)
	_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	if flusher != nil {
		flusher.Flush()
	}
}

func (s *turnkeyServer) armHostMemoryBudget(limit uint64) {
	if s == nil || limit == 0 {
		return
	}
	armer, ok := s.planner.(interface {
		SetHostMemoryBudget(ceiling int64, used func() (int64, bool))
	})
	if !ok {
		return
	}
	ceiling := int64(math.MaxInt64)
	if limit < uint64(math.MaxInt64) {
		ceiling = int64(limit)
	}
	armer.SetHostMemoryBudget(ceiling, func() (int64, bool) {
		rss := platformCurrentRSS()
		if rss == 0 || rss > uint64(math.MaxInt64) {
			return 0, false
		}
		return int64(rss), true
	})
}
