package gateway

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/adjudicator"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/codetools"
	"github.com/anthony-chaudhary/fak/internal/grammar"
	"github.com/anthony-chaudhary/fak/internal/perfledger"
	"github.com/anthony-chaudhary/fak/internal/promptaudit"
	"github.com/anthony-chaudhary/fak/internal/sessionledger"
	"github.com/anthony-chaudhary/fak/internal/vdso"
)

var openNativeModelRequestLedger = sessionledger.OpenDefault

type nativeStreamWriter struct {
	http.ResponseWriter
	err error
}

func (w *nativeStreamWriter) Write(p []byte) (int, error) {
	if w.err != nil {
		return 0, w.err
	}
	n, err := w.ResponseWriter.Write(p)
	if err == nil && n != len(p) {
		err = io.ErrShortWrite
	}
	w.err = err
	return n, err
}

func nativeMaxTurnsOr(n int) int {
	if n <= 0 {
		return DefaultNativeMaxTurns
	}
	return n
}

func (s *Server) serveNativeMessages(w http.ResponseWriter, r *http.Request, req *agent.AnthropicMessagesRequest, reqTrace string) {
	began := time.Now()
	seed, wireErr := newNativeWireSeed(req)
	if wireErr != nil {
		s.logf("gateway: native serve refused request (trace %s): %v", reqTrace, wireErr)
		writeNativeWireErr(w, wireErr)
		return
	}
	m, err := s.runNativeArmSeed(r.Context(), seed, reqTrace)
	if err != nil {
		s.logf("gateway: native serve loop error (trace %s): %v", reqTrace, err)
		s.writeUpstreamErr(w, err)
		return
	}

	asst := agent.Message{Role: agent.RoleAssistant, Content: m.FinalAnswer}
	blocks := agent.AnthropicResponseBlocks(asst)
	stop := agent.AnthropicStopReason(nativeFinishReason(m), false)
	usage := anthropicUsage{InputTokens: m.PromptTokens, OutputTokens: m.CompletionTokens}

	s.observeNativeChatRoute(r.Context(), reqTrace, false, agent.Usage{
		PromptTokens:         m.UncachedPromptTokens,
		CompletionTokens:     m.CompletionTokens,
		CacheReadInputTokens: m.CachedTokens,
	}, m.NativeTimings, stop, time.Since(began), 0)

	arm := m // copy so the response holds a stable address, not a loop-local
	writeJSON(w, http.StatusOK, anthropicMessageResponse{
		ID:           "msg_fak_" + itoa(uint64(began.UnixNano())),
		Type:         "message",
		Role:         "assistant",
		Model:        s.modelOr(req.Model),
		Content:      blocks,
		StopReason:   stop,
		StopSequence: nil,
		Usage:        usage,
		Fak:          &FakExt{NativeArm: &arm},
	})
}

func (s *Server) serveNativeMessagesStream(w http.ResponseWriter, r *http.Request, req *agent.AnthropicMessagesRequest, reqTrace string) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		s.serveNativeMessages(w, r, req, reqTrace)
		return
	}
	cursorRaw := r.Header.Get("Last-Event-ID")
	if cursorRaw == "" {
		cursorRaw = r.URL.Query().Get("since")
	}
	var replay []agent.ProgressEvent
	if cursorRaw != "" {
		cursor, err := nativeProgressCursor(cursorRaw)
		if err != nil {
			writeErrCode(w, http.StatusBadRequest, "PROGRESS_CURSOR_INVALID", "progress cursor must be an unsigned integer")
			return
		}
		replay, err = s.nativeProgress.after(reqTrace, cursor)
		if err != nil {
			writeErrCode(w, http.StatusConflict, "PROGRESS_CURSOR_TOO_OLD", err.Error())
			return
		}
	}
	sp, ok := s.chatPlanner(r.Context()).(agent.StreamingPlanner)
	if cursorRaw == "" && (!ok || !sp.StreamingSupported()) {
		s.serveNativeMessages(w, r, req, reqTrace)
		return
	}

	seed, wireErr := newNativeWireSeed(req)
	if wireErr != nil {
		s.logf("gateway: native stream refused request (trace %s): %v", reqTrace, wireErr)
		writeNativeWireErr(w, wireErr)
		return
	}

	liveCtx, cancelLive := context.WithCancel(r.Context())
	defer cancelLive()
	streamWriter := &liveChatResponseWriter{syncResponseWriter: newSyncResponseWriter(w), cancel: cancelLive}
	streamWriter.control = newLiveChatWriteControl(liveCtx, w)
	// Join the cancellation watcher before net/http can reuse this response.
	defer streamWriter.control.close()
	w, flusher = streamWriter, streamWriter

	began := time.Now()
	id := "msg_fak_" + itoa(uint64(began.UnixNano()))
	h := w.Header()
	h.Set("Content-Type", "text/event-stream")
	h.Set("Cache-Control", "no-cache")
	h.Set("Connection", "keep-alive")
	h.Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)
	send := anthropicSSESender(streamWriter, flusher)
	progressFrame := func(ev agent.ProgressEvent) string {
		payload := map[string]any{"type": string(ev.Kind), "session": reqTrace, "turn": ev.Turn, "seq": ev.Seq}
		for k, v := range map[string]string{"call_id": ev.CallID, "tool": ev.Tool, "verdict": ev.Verdict, "reason": ev.Reason, "taint": ev.Taint, "summary": ev.Summary} {
			if v != "" {
				payload[k] = v
			}
		}
		b, _ := json.Marshal(payload)
		return fmt.Sprintf("id: %d\nevent: %s\ndata: %s\n\n", ev.Seq, ev.Kind, b)
	}
	sendFrame := func(frame string) error {
		_, _ = io.WriteString(streamWriter, frame)
		flusher.Flush()
		return streamWriter.err()
	}
	sendProgress := func(ev agent.ProgressEvent) { _ = sendFrame(progressFrame(ev)) }
	if cursorRaw != "" {
		for _, ev := range replay {
			sendProgress(ev)
		}
		return
	}
	send("message_start", map[string]any{
		"type": "message_start",
		"message": map[string]any{
			"id": id, "type": "message", "role": "assistant", "model": s.modelOr(req.Model),
			"content": []any{}, "stop_reason": nil, "stop_sequence": nil,
			"usage": map[string]int{"input_tokens": agent.EstimateAnthropicTokens(req), "output_tokens": 0},
		},
	})

	if streamWriter.err() != nil {
		s.metrics.recordPerfFailure(perfSourceFrom(r.Context()), s.chatServingLocality(r.Context(), req.Model), perfledger.ErrorClientWrite, http.StatusOK, time.Since(began), 0)
		return
	}

	outIdx := 0
	stopBuf := NewStopHoldbackBuffer(req.StopSequences)
	textOpen := false
	textIdx := -1
	var ttft time.Duration
	emitSafeText := func(text string) {
		if text == "" {
			return
		}
		if !textOpen {
			textIdx = outIdx
			outIdx++
			textOpen = true
			send("content_block_start", map[string]any{
				"type": "content_block_start", "index": textIdx,
				"content_block": map[string]any{"type": "text", "text": ""},
			})
		}
		send("content_block_delta", map[string]any{
			"type": "content_block_delta", "index": textIdx,
			"delta": map[string]any{"type": "text_delta", "text": text},
		})
		if ttft == 0 && streamWriter.err() == nil {
			ttft = time.Since(began)
		}
	}
	closeText := func() {
		emitSafeText(stopBuf.Flush())
		if !textOpen {
			return
		}
		send("content_block_stop", map[string]any{"type": "content_block_stop", "index": textIdx})
		textOpen = false
		textIdx = -1
	}
	emitText := func(text string) error {
		emitSafeText(stopBuf.Append(text))
		return streamWriter.err()
	}

	var m agent.ArmMetrics
	err, deliveryErr := runNativeStreamDelivery(liveCtx, streamWriter.control != nil, cancelLive,
		func(text, progress func(string) error) error {
			onProgress := func(ev agent.ProgressEvent) {
				s.nativeProgress.append(reqTrace, ev)
				_ = progress(progressFrame(ev))
			}
			var generationErr error
			m, generationErr = s.runNativeArmStreamSeed(liveCtx, seed, reqTrace, text, onProgress)
			return generationErr
		}, emitText, sendFrame)
	if deliveryErr != nil {
		s.metrics.recordPerfFailure(perfSourceFrom(r.Context()), s.chatServingLocality(r.Context(), req.Model), perfledger.ErrorClientWrite, http.StatusOK, time.Since(began), ttft)
		return
	}
	if streamWriter.err() != nil {
		s.metrics.recordPerfFailure(perfSourceFrom(r.Context()), s.chatServingLocality(r.Context(), req.Model), perfledger.ErrorClientWrite, http.StatusOK, time.Since(began), ttft)
		return
	}
	if err != nil {
		s.logf("gateway: native stream loop error (trace %s): %v", reqTrace, err)
		closeText()
		send("error", nativeTerminationError(err))
		return
	}
	closeText()
	if streamWriter.err() != nil {
		s.metrics.recordPerfFailure(perfSourceFrom(r.Context()), s.chatServingLocality(r.Context(), req.Model), perfledger.ErrorClientWrite, http.StatusOK, time.Since(began), ttft)
		return
	}

	stop := agent.AnthropicStopReason(nativeFinishReason(m), false)
	usage := anthropicUsage{InputTokens: m.PromptTokens, OutputTokens: m.CompletionTokens}
	arm := m
	sendAnthropicTerminalWithNativeArm(send, stop, usage, &arm)
	if streamWriter.err() != nil {
		s.metrics.recordPerfFailure(perfSourceFrom(r.Context()), s.chatServingLocality(r.Context(), req.Model), perfledger.ErrorClientWrite, http.StatusOK, time.Since(began), ttft)
		return
	}
	s.observeNativeChatRoute(r.Context(), reqTrace, true, agent.Usage{
		PromptTokens:         m.UncachedPromptTokens,
		CompletionTokens:     m.CompletionTokens,
		CacheReadInputTokens: m.CachedTokens,
	}, m.NativeTimings, stop, time.Since(began), ttft)
}

func (s *Server) runNativeArm(ctx context.Context, req *agent.AnthropicMessagesRequest, reqTrace string) (agent.ArmMetrics, error) {
	return withNativeWireSeed(req, func(seed nativeWireSeed) (agent.ArmMetrics, error) {
		return s.runNativeArmSeed(ctx, seed, reqTrace)
	})
}

func (s *Server) runNativeArmSeed(ctx context.Context, seed nativeWireSeed, reqTrace string) (agent.ArmMetrics, error) {
	ensureGovernedRungs()
	opts, release := s.nativeRunOptions(ctx, reqTrace)
	defer release()
	opts = s.nativeChildTaskOptions(ctx, reqTrace, opts)
	opts = append(opts, s.nativeSeedOptions(seed)...)
	return agent.RunArm(ctx, s.chatPlanner(ctx), seed.Task, true, s.nativeMaxTurns, nil, opts...)
}

func (s *Server) runNativeArmStream(ctx context.Context, req *agent.AnthropicMessagesRequest, reqTrace string, sink agent.StreamSink, onProgress agent.ProgressObserver) (agent.ArmMetrics, error) {
	return withNativeWireSeed(req, func(seed nativeWireSeed) (agent.ArmMetrics, error) {
		return s.runNativeArmStreamSeed(ctx, seed, reqTrace, sink, onProgress)
	})
}

func withNativeWireSeed(req *agent.AnthropicMessagesRequest, run func(nativeWireSeed) (agent.ArmMetrics, error)) (agent.ArmMetrics, error) {
	seed, wireErr := newNativeWireSeed(req)
	if wireErr != nil {
		return agent.ArmMetrics{}, wireErr
	}
	return run(seed)
}

func nativeTerminationError(err error) map[string]any {
	termination := agent.ClassifyTermination(err)
	return map[string]any{
		"type":  "error",
		"error": map[string]any{"type": "terminated_run", "message": "run terminated", "cause": termination.Cause, "evidence": termination.Evidence},
	}
}

func (s *Server) runNativeArmStreamSeed(ctx context.Context, seed nativeWireSeed, reqTrace string, sink agent.StreamSink, onProgress agent.ProgressObserver) (agent.ArmMetrics, error) {
	ensureGovernedRungs()
	opts, release := s.nativeRunOptions(ctx, reqTrace)
	defer release()
	opts = s.nativeChildTaskOptions(ctx, reqTrace, opts)
	opts = append(opts, s.nativeSeedOptions(seed)...)
	if onProgress != nil {
		opts = append(opts, agent.WithProgressObserver(onProgress))
	}
	if s.stopGate != nil {
		m, err := agent.RunArm(ctx, s.chatPlanner(ctx), seed.Task, true, s.nativeMaxTurns, nil, opts...)
		if err == nil && m.FinalAnswer != "" && sink != nil {
			err = sink(m.FinalAnswer)
		}
		return m, err
	}
	return agent.RunArmStream(ctx, s.chatPlanner(ctx), seed.Task, true, s.nativeMaxTurns, sink, nil, opts...)
}

func (s *Server) nativeChildTaskOptions(ctx context.Context, reqTrace string, opts []agent.RunOption) []agent.RunOption {
	if s == nil || !s.native || len(s.nativeCodeCatalog) == 0 {
		return opts
	}
	planner := s.chatPlanner(ctx)
	if planner == nil {
		return opts
	}
	policy := adjudicator.Default.PolicySnapshot()
	principal := principalFromContext(ctx)
	var routeOpts []agent.RunOption
	if s.route != nil {
		if mfst := s.route.Manifest(); mfst != nil {
			routeOpts = append(routeOpts, agent.WithRouteManifest(mfst))
		}
	}
	routeOpts = append(routeOpts,
		agent.WithRouteAccounts(s.roster),
		agent.WithRoutePrincipal(principal),
	)
	if hp, ok := planner.(*agent.HTTPPlanner); ok {
		routeOpts = append(routeOpts,
			agent.WithProvider(string(hp.Provider)),
			agent.WithBaseURL(hp.BaseURL),
		)
	}
	scope := randomHex(16)
	runner := func(childCtx context.Context, req agent.ChildTaskRunRequest) (any, error) {
		baseOpts := append([]agent.RunOption(nil), routeOpts...)
		baseOpts = append(baseOpts, agent.WithSessionGate(agent.SessionGate{}, nativeChildTrace(reqTrace, scope, req.TaskID)))
		childRunner := agent.NewNativeChildTaskRunner(
			planner,
			s.nativeMaxTurns,
			baseOpts,
			s.nativeCodeCatalog,
			policy,
		)
		return childRunner(childCtx, req)
	}
	return append(opts, agent.WithChildTaskRunner(
		agent.DefaultMaxActiveTasks,
		agent.DefaultMaxBacklogTasks,
		runner,
	))
}

func nativeChildTrace(parentTrace, scope, taskID string) string {
	sum := sha256.Sum256([]byte(parentTrace + "\x00" + scope + "\x00" + taskID))
	return fmt.Sprintf("native-child-%x", sum[:16])
}

func (s *Server) nativeSeedOptions(seed nativeWireSeed) []agent.RunOption {
	opts := make([]agent.RunOption, 0, 3)
	if len(seed.Conversation) > 0 {
		opts = append(opts, agent.WithConversation(seed.Conversation))
	}
	catalog := append([]agent.ToolDef(nil), seed.Tools...)
	seen := map[string]bool{}
	for _, d := range catalog {
		seen[d.Function.Name] = true
	}
	for _, d := range s.nativeCodeCatalog {
		if !seen[d.Function.Name] {
			catalog = append(catalog, d)
		}
	}
	if len(catalog) > 0 {
		opts = append(opts, agent.WithToolCatalog(catalog))
	}
	if len(s.nativeCodeCatalog) == 0 || !s.nativeSpeculate {
		return opts
	}
	spec := abi.NewSpeculator(0)
	spec.Learn(abi.SpecPattern{
		Signature: codetools.ToolRead, PredictTool: codetools.ToolGlob, SuccessProb: 1,
		Meta: codetools.CallMeta(codetools.ToolGlob, ""),
		DeriveArgs: func([]*abi.Result) (abi.Ref, bool) {
			b := []byte(`{"pattern":"**/*.go"}`)
			return abi.Ref{Kind: abi.RefInline, Inline: b, Len: int64(len(b))}, true
		},
	})
	return append(opts, agent.WithSpeculator(spec))
}

func ensureAgentPolicyRung() {
	for _, a := range abi.Adjudicators() {
		if a == abi.Adjudicator(adjudicator.Default) {
			return
		}
	}
	abi.RegisterAdjudicator(100, adjudicator.Default)
}

func ensureGovernedRungs() {
	ensureAgentPolicyRung()
	ensureGrammarRung()
	vdso.EnsureRegistered()
}

func ensureGrammarRung() {
	for _, a := range abi.Adjudicators() {
		if a == abi.Adjudicator(grammar.Default) {
			return
		}
	}
	abi.RegisterAdjudicator(5, grammar.Default)
}

func (s *Server) nativeRunOptions(ctx context.Context, reqTrace string) ([]agent.RunOption, func()) {
	opts := make([]agent.RunOption, 0, 6)
	mfOpt, release := s.midflightRunOption(reqTrace)
	opts = append(opts, mfOpt)
	opts = append(opts, agent.WithInputClaimLifecycle(agent.InputClaimLifecycle{
		Claim: func(claim agent.AdmittedInputClaim) (agent.InputClaimBinding, error) {
			return appendNativeInputClaim(reqTrace, claim)
		},
		Release: func(binding agent.InputClaimBinding, reason string) error {
			return releaseNativeInputClaim(reqTrace, binding, reason)
		},
	}))
	opts = append(opts, agent.WithModelRequestObserver(func(boundary agent.ModelRequestBoundary) error {
		return appendNativeModelRequest(reqTrace, boundary)
	}))
	opts = append(opts, agent.WithInterruptedTurnObserver(func(interrupted agent.InterruptedTurn) error {
		return appendNativeInterruptedTurn(reqTrace, interrupted)
	}))
	if s.decideSession != nil {
		opts = append(opts, agent.WithSessionGate(agent.SessionGate{
			Decide: func(trace string) (int, bool, int, string) {
				v := s.decideSession(ctx, trace)
				return v.MaxTokens, v.Proceed, v.MinGapMs, v.Reason
			},
			Debit: func(trace string, out, cx int) {
				if s.debitSession == nil {
					return
				}
				s.debitSession(ctx, trace, SessionUsage{CompletionTokens: out, ContextTokens: cx})
			},
			TerminateSignal: func(trace string) <-chan struct{} {
				if s.table == nil {
					return nil
				}
				return s.table.TerminateSignal(trace)
			},
		}, reqTrace))
	}
	if s.stopGate != nil {
		opts = append(opts, agent.WithFinalGate(func() (bool, string) {
			result := s.stopGate(ctx, reqTrace)
			if !result.Satisfied {
				s.recordStopGateHold(reqTrace, result.Witness)
			}
			return result.Satisfied, result.Witness
		}))
	}
	if s.route != nil {
		if mfst := s.route.Manifest(); mfst != nil {
			opts = append(opts, agent.WithRouteManifest(mfst))
		}
	}
	opts = append(opts,
		agent.WithRouteAccounts(s.roster),
		agent.WithRoutePrincipal(principalFromContext(ctx)),
	)
	return opts, release
}

func appendNativeModelRequest(trace string, boundary agent.ModelRequestBoundary) error {
	ledger, err := openNativeModelRequestLedger()
	if err != nil {
		return fmt.Errorf("open session ledger: %w", err)
	}
	segments, err := nativeModelRequestSegments(boundary.Messages, boundary.Injected)
	if err != nil {
		return err
	}
	tools, err := json.Marshal(boundary.Tools)
	if err != nil {
		return fmt.Errorf("marshal model request tools: %w", err)
	}
	request := sessionledger.ModelRequest{
		Identity: sessionledger.ModelRequestIdentity{
			Model: boundary.Model, Turn: boundary.Turn, Stream: boundary.Stream,
			MaxTokens: boundary.MaxTokens,
		},
		Segments: segments,
		Tools:    tools,
	}
	if boundary.InputClaim != nil {
		request.InputClaim = &sessionledger.InputClaimBinding{
			ClaimID: boundary.InputClaim.ID, InputSHA256: boundary.InputClaim.SHA256,
			InputCount: boundary.InputClaim.Count,
		}
	}
	_, err = ledger.AppendModelRequest(trace, request)
	return err
}

func appendNativeInterruptedTurn(trace string, interrupted agent.InterruptedTurn) error {
	ledger, err := openNativeModelRequestLedger()
	if err != nil {
		return fmt.Errorf("open session ledger: %w", err)
	}
	_, err = ledger.AppendInterruptedTurn(trace, sessionledger.InterruptedTurn{
		Turn:   interrupted.Turn,
		Chunks: append([]string(nil), interrupted.Chunks...),
		Reason: sessionledger.TerminalReason{
			Cause: interrupted.Reason.Cause, Evidence: interrupted.Reason.Evidence,
		},
	})
	return err
}

func appendNativeInputClaim(trace string, claim agent.AdmittedInputClaim) (agent.InputClaimBinding, error) {
	ledger, err := openNativeModelRequestLedger()
	if err != nil {
		return agent.InputClaimBinding{}, fmt.Errorf("open session ledger: %w", err)
	}
	inputs := make([]json.RawMessage, 0, len(claim.Inputs))
	for i, input := range claim.Inputs {
		raw, err := json.Marshal(input)
		if err != nil {
			return agent.InputClaimBinding{}, fmt.Errorf("marshal admitted input %d: %w", i, err)
		}
		inputs = append(inputs, raw)
	}
	receipt, err := ledger.AppendInputClaim(trace, sessionledger.InputClaim{Turn: claim.Turn, Inputs: inputs})
	if err != nil {
		return agent.InputClaimBinding{}, err
	}
	return agent.InputClaimBinding{ID: receipt.ClaimID, SHA256: receipt.InputSHA256, Count: receipt.InputCount}, nil
}

func releaseNativeInputClaim(trace string, binding agent.InputClaimBinding, reason string) error {
	ledger, err := openNativeModelRequestLedger()
	if err != nil {
		return fmt.Errorf("open session ledger: %w", err)
	}
	_, current, err := ledger.ReconstructInputClaim(trace, binding.ID)
	if err != nil {
		return err
	}
	if current.InputSHA256 != binding.SHA256 || current.InputCount != binding.Count {
		return errors.New("native input claim binding changed before release")
	}
	_, err = ledger.ReleaseInputClaim(trace, binding.ID, reason)
	return err
}

func nativeModelRequestSegments(messages, injected []agent.Message) ([]sessionledger.ModelRequestSegment, error) {
	injectedJSON := make([][]byte, len(injected))
	for i, message := range injected {
		raw, err := json.Marshal(message)
		if err != nil {
			return nil, fmt.Errorf("marshal injected model request segment %d: %w", i, err)
		}
		injectedJSON[i] = raw
	}
	usedInjected := make([]bool, len(injectedJSON))
	segments := make([]sessionledger.ModelRequestSegment, 0, len(messages))
	for i, message := range messages {
		raw, err := json.Marshal(message)
		if err != nil {
			return nil, fmt.Errorf("marshal model request segment %d: %w", i, err)
		}
		kind, source := nativeModelRequestAttribution(i, message)
		for j, candidate := range injectedJSON {
			if !usedInjected[j] && bytes.Equal(raw, candidate) {
				kind = "injected_directive"
				source = promptaudit.SourceUserConfig
				usedInjected[j] = true
				break
			}
		}
		segments = append(segments, sessionledger.ModelRequestSegment{
			Kind: kind, Source: source, Content: raw,
		})
	}
	return segments, nil
}

func nativeModelRequestAttribution(index int, message agent.Message) (string, promptaudit.Source) {
	switch message.Role {
	case agent.RoleSystem:
		if index == 0 {
			return "system", promptaudit.SourceFakPolicy
		}
		return "system", promptaudit.SourceUserConfig
	case agent.RoleUser:
		return "user_input", promptaudit.SourceUserConfig
	case agent.RoleAssistant:
		return "assistant", promptaudit.SourceUnknown
	case agent.RoleTool:
		return "tool_result", promptaudit.SourceIntegration
	default:
		return "message", promptaudit.SourceUnknown
	}
}

func sendAnthropicTerminalWithNativeArm(send func(string, any), stop string, usage anthropicUsage, arm *agent.ArmMetrics) {
	finalUsage := map[string]int{
		"input_tokens":  usage.InputTokens,
		"output_tokens": usage.OutputTokens,
	}
	send("message_delta", map[string]any{
		"type":  "message_delta",
		"delta": map[string]any{"stop_reason": stop, "stop_sequence": nil},
		"usage": finalUsage,
	})
	send("message_stop", map[string]any{
		"type": "message_stop",
		"fak":  &FakExt{NativeArm: arm},
	})
}

func nativeFinishReason(m agent.ArmMetrics) string {
	if m.HitTurnCap || m.FinalAnswerTruncated {
		return "length"
	}
	return "stop"
}

func lastUserText(messages []agent.Message) string {
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == agent.RoleUser {
			return messages[i].Content
		}
	}
	return ""
}
