package agent

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/codetools"
	"github.com/anthony-chaudhary/fak/internal/sessionctl"
	"github.com/anthony-chaudhary/fak/internal/stopgate"
	"github.com/anthony-chaudhary/fak/pkg/harnesskit"
)

type toolExecResult struct {
	tc            ToolCall
	content       string
	ev            traceEvent
	isErr         bool
	abiCall       *abi.ToolCall
	abiRes        *abi.Result
	verdict       *abi.Verdict
	suppressTrace bool
}

func (r *armRunner) dispatchToolCalls(ctx context.Context, turn int, asst Message) (bool, error) {
	if len(asst.ToolCalls) == 0 {
		if r.streamingFSM != nil && r.streamingFSM.IsDispatched() {
			r.streamingFSM.Squash("no tool calls emitted")
			if r.metrics != nil {
				r.metrics.SpecSquashed++
			}
		}
		return false, nil
	}
	if r.cfg != nil && r.cfg.explicitEmptyCatalog() {
		return true, ErrToolCatalogClosed
	}
	r.cfg.primeNextTurn(ctx, r.messages, r.activeTools())
	r.speculation.resolve(ctx, authoritativeCall(asst.ToolCalls[0]), r.metrics)
	if intent := r.toolIntent(); intent != nil {
		defer intent.publish(ctx, r.streamingFSM != nil && r.streamingFSM.IsDispatched())()
		defer r.publishContinuation(ctx, intent, asst.ToolCalls)()
	}
	var turnResults []*abi.Result
	t0 := time.Now()
	defer func() {
		r.metrics.ToolElapsedMs += time.Since(t0).Milliseconds()
	}()

	repeatedEndRun := false
	var allResults []toolExecResult
	scheduled := make([]scheduledToolCall, 0, len(asst.ToolCalls))
	executed := make([]toolExecResult, len(asst.ToolCalls))
	stopped := false
	for _, tc := range asst.ToolCalls {
		effect := toolEffectFor(tc.Function.Name)
		index := len(scheduled)
		call := tc
		if r.codeReads == nil {
			r.codeReads = newCodeReadObservations()
		}
		scheduled = append(scheduled, scheduledToolCall{
			call:   call,
			effect: effect,
			admit: func() *scheduledToolSkip {
				if r.stopTerminated() {
					stopped = true
					return interruptedToolSkip()
				}
				if reason := r.cfg.debitToolCall(); reason != "" {
					r.metrics.StoppedBySession = reason
					stopped = true
					return &scheduledToolSkip{
						reason: reason, by: "session-budget/" + reason, disposition: "TERMINAL",
						detail:        "skipped before dispatch because the session tool-call budget was exhausted; never dispatched",
						suppressTrace: true,
					}
				}
				r.metrics.ToolCalls++
				if effect == toolEffectSafe {
					r.metrics.ToolCallsSafe++
				} else {
					r.metrics.ToolCallsExclusive++
				}
				return nil
			},
			start: func() {
				r.cfg.emitProgress(ProgressEvent{Kind: ProgressToolStarted, Turn: turn + 1, CallID: call.ID, Tool: call.Function.Name})
				if r.envelopeSink != nil {
					callID := call.ID
					if callID == "" {
						callID = fmt.Sprintf("call-%s-%d", call.Function.Name, turn+1)
					}
					r.emitEnvelope(harnesskit.EventToolStarted, harnesskit.ToolPayload{
						CallID: callID,
						Name:   call.Function.Name,
						Status: "started",
					})
				}
			},
			run: func(context.Context) (string, error) {
				boundCall := call
				boundCall.Function.Arguments = r.codeReads.bind(boundCall.Function.Name, boundCall.Function.Arguments)
				execStart := time.Now()
				res := r.execOneToolCall(ctx, turn, boundCall)
				if len(asst.ToolCalls) == 1 && ctx.Err() == nil && continuationWaitMeasurable(res.isErr, res.verdict, res.ev, res.content) {
					r.cont.recordWait(boundCall.Function.Name, time.Since(execStart))
				}
				executed[index] = res
				return res.content, nil
			},
			commit: func(outcome scheduledToolResult) error {
				res := executed[index]
				if !outcome.started {
					skip := outcome.skip
					if skip == nil {
						skip = interruptedToolSkip()
					}
					v := abi.Verdict{Kind: abi.VerdictDefer, By: skip.by, Reason: abi.ReasonNone}
					res = toolExecResult{
						tc: call, content: outcome.content,
						ev: traceEvent{
							Turn: turn + 1, Arm: r.metrics.Arm, Tool: call.Function.Name, RawArgs: call.Function.Arguments,
							Verdict: "DROPPED", Reason: skip.reason, By: skip.by, Disposition: skip.disposition,
							Note: skip.detail,
						},
						verdict:       &v,
						suppressTrace: skip.suppressTrace,
					}
				}
				allResults = append(allResults, res)
				r.finish.observe(res.tc.Function.Name, res.tc.Function.Arguments, res.content, finishSucceeded(res.isErr, res.verdict, res.ev.Verdict, res.content), r.hasTool(codetools.ToolBash))
				return r.commitOneToolResult(ctx, turn, res, &turnResults, &repeatedEndRun)
			},
		})
	}

	if _, err := runScheduledToolCalls(ctx, maxParallelToolCalls, scheduled); err != nil {
		return false, err
	}
	if stopped {
		r.finalizeFak()
		return true, nil
	}
	if repeatedEndRun {
		return false, errRepeatedFailureFinish
	}
	if len(allResults) > 0 && r.evaluateToolBatchOutcome(turn, allResults) {
		return true, nil
	}

	r.cfg.emitProgress(ProgressEvent{Kind: ProgressTurnDone, Turn: turn + 1})
	r.speculation.disarm()
	if r.speculation != nil && len(asst.ToolCalls) > 0 {
		r.speculation.speculate(ctx, turn, asst.ToolCalls[len(asst.ToolCalls)-1].Function.Name, turnResults, r.metrics)
	}
	return false, nil
}

func (r *armRunner) execOneToolCall(ctx context.Context, turn int, tc ToolCall) toolExecResult {
	execCtx := ctx
	if r.progressive != nil {
		execCtx = WithProgressiveSurfaceContext(ctx, r.progressive)
	}
	tool := tc.Function.Name
	rawArgs := tc.Function.Arguments
	var content string
	ev := traceEvent{Turn: turn + 1, Arm: r.metrics.Arm, Tool: tool, RawArgs: rawArgs}
	var isErr bool
	var abiCall *abi.ToolCall
	var abiRes *abi.Result
	var verdict *abi.Verdict
	switch {
	case r.cfg.dropMidflightCall(tc.ID, turn+1):
		content = ToolReceipt{
			Status:      ToolResultSkipped,
			Reason:      "CALL_DROPPED_BY_OPERATOR",
			Disposition: "RETRYABLE",
			Fix:         "the operator dropped this call mid-flight; re-issue it if it is still needed",
			Detail:      "skipped before dispatch by a mid-flight drop-pending-call verb; never dispatched",
		}.JSON()
		ev.Verdict, ev.By = "DROPPED", "operator"
		ev.Note = "DROPPED by a mid-flight drop-pending-call verb (skipped before dispatch)"
		abiCall = &abi.ToolCall{Tool: tool, TraceID: r.cfg.trace, Args: putBytes(ctx, []byte(rawArgs))}
		v := abi.Verdict{Kind: abi.VerdictDeny, By: "operator", Reason: abi.ReasonPolicyBlock}
		verdict, isErr = &v, true
	case r.cfg.constraintDenied(tool, &content, &ev):
		abiCall = &abi.ToolCall{Tool: tool, TraceID: r.cfg.trace, Args: putBytes(ctx, []byte(rawArgs))}
		v := abi.Verdict{Kind: abi.VerdictDeny, By: "session-constraint", Reason: abi.ReasonPolicyBlock}
		verdict, isErr = &v, true
	case r.speculation.barWrite(tool, r.metrics):
		content = ToolReceipt{
			Status:      ToolResultSkipped,
			Reason:      "WRITE_BARRED",
			Disposition: "RETRYABLE",
			Fix:         "re-issue this write after the authoritative read it depends on has actually run",
			Detail:      "held behind an unconfirmed speculative read (squashed); never dispatched",
		}.JSON()
		ev.Verdict, ev.By = "BARRED", "write-barrier"
		ev.Note = "BARRED by the before-consumption write barrier (dependent speculation squashed)"
		abiCall = &abi.ToolCall{Tool: tool, TraceID: r.cfg.trace, Args: putBytes(ctx, []byte(rawArgs))}
		v := abi.Verdict{Kind: abi.VerdictDeny, By: "write-barrier", Reason: abi.ReasonPolicyBlock}
		verdict, isErr = &v, true
	case r.streamingFSM != nil && r.streamingFSM.IsDispatched() && r.streamingFSM.ToolName() == tool:
		specRes, err := r.streamingFSM.Commit(tool, rawArgs)
		if err == nil {
			content = specRes
			ev.Verdict, ev.By = "ALLOW", "streaming-fsm-speculative"
			ev.Note = "COMMITTED from StreamingToolFSM pre-computed speculative execution"
			if r.metrics != nil {
				r.metrics.SpecCommitted++
				r.metrics.SpecServed++
			}
			abiCall = &abi.ToolCall{Tool: tool, TraceID: r.cfg.trace, Args: putBytes(ctx, []byte(rawArgs))}
			abiRes = &abi.Result{Call: abiCall, Payload: putBytes(ctx, []byte(content))}
			v := abi.Verdict{Kind: abi.VerdictAllow, By: "streaming-fsm-speculative"}
			verdict = &v
		} else {
			if r.metrics != nil {
				r.metrics.SpecSquashed++
			}
			content, ev, abiCall, abiRes, verdict, isErr = r.execUncommittedToolCall(execCtx, tool, rawArgs, ev, false)
		}
	case r.progressive != nil && !r.hasTool(tool) && func() bool { _, ok := r.progressive.AutoFault(tool); return ok }():
		content, ev, abiCall, abiRes, verdict, isErr = r.execUncommittedToolCall(execCtx, tool, rawArgs, ev, true)
	case r.finish != nil && !r.hasTool(tool) && !isBuiltinToolName(tool):
		content = unknownToolReceipt(tool, r.activeTools())
		ev.Verdict, ev.By = "DENY", "tool-catalog"
		ev.Note = "UNKNOWN_TOOL: " + tool + " is not in this run's catalog"
		abiCall = &abi.ToolCall{Tool: tool, TraceID: r.cfg.trace, Args: putBytes(ctx, []byte(rawArgs))}
		v := abi.Verdict{Kind: abi.VerdictDeny, By: "tool-catalog", Reason: abi.ReasonMalformed}
		verdict, isErr = &v, true
	case r.finish.answerDuplicate(tool, rawArgs, &content):
		ev.Verdict, ev.By = "ALLOW", "fak-dedupe"
		ev.Note = "identical read-only call answered earlier in this run; not re-executed"
		abiCall = &abi.ToolCall{Tool: tool, TraceID: r.cfg.trace, Args: putBytes(ctx, []byte(rawArgs))}
		v := abi.Verdict{Kind: abi.VerdictAllow, By: "fak-dedupe", Reason: abi.ReasonNone}
		verdict = &v
	default:
		content, ev, abiCall, abiRes, verdict, isErr = r.execUncommittedToolCall(execCtx, tool, rawArgs, ev, false)
	}
	return toolExecResult{tc: tc, content: content, ev: ev, isErr: isErr, abiCall: abiCall, abiRes: abiRes, verdict: verdict}
}

func (r *armRunner) execUncommittedToolCall(ctx context.Context, tool, rawArgs string, ev traceEvent, jsonRouteReceipt bool) (string, traceEvent, *abi.ToolCall, *abi.Result, *abi.Verdict, bool) {
	if !r.fak {
		var naiveM ArmMetrics
		content, ev := execNaiveContext(ctx, tool, rawArgs, &naiveM, ev)
		return content, ev, nil, nil, nil, naiveM.ToolErrors > 0
	}
	engine, routeErr := r.cfg.resolveCallEngine(tool, rawArgs, metaFor(tool))
	if routeErr != nil {
		var detailBytes string
		if jsonRouteReceipt {
			detailBytes = ToolReceipt{
				Status:      ToolResultError,
				Reason:      "ROUTE_MISROUTE",
				Disposition: "TERMINAL",
				Detail:      routeErr.Error(),
			}.JSON()
			ev.Verdict, ev.By = "DENY", "route-accounts"
		} else {
			b, _ := json.Marshal(map[string]string{"error": routeErr.Error()})
			detailBytes = string(b)
			ev.Verdict, ev.By = "route-error", "route-accounts"
		}
		ev.Note = "ROUTE REFUSED (fail-loud): " + routeErr.Error()
		abiCall := &abi.ToolCall{Tool: tool, TraceID: r.cfg.trace, Args: putBytes(ctx, []byte(rawArgs))}
		v := abi.Verdict{Kind: abi.VerdictDeny, By: "route-accounts", Reason: abi.ReasonMisroute}
		return detailBytes, ev, abiCall, nil, &v, true
	}
	content, ev, abiCall, abiRes, verdictVal := execViaKernelFull(ctx, r.kernel, tool, rawArgs, engine, r.cfg.trace, ev, r.cfg.principal)
	content, ev = r.cfg.parkEscalatedDeny(ctx, r.kernel, tool, rawArgs, engine, content, ev)
	isErr := abiRes == nil || abiRes.Status == abi.StatusError || isToolResultFailure(false, ev.Verdict, content)
	return content, ev, abiCall, abiRes, &verdictVal, isErr
}

func (r *armRunner) commitOneToolResult(ctx context.Context, turn int, res toolExecResult, turnResults *[]*abi.Result, repeatedEndRun *bool) error {
	tc := res.tc
	tool := tc.Function.Name
	rawArgs := tc.Function.Arguments
	content := res.content
	ev := res.ev

	if r.cfg != nil && r.cfg.auditJournal != nil {
		r.emitToolAuditEvent(ctx, res)
	}
	r.cfg.emitProgress(ProgressEvent{
		Kind: ProgressCallAdjudicated, Turn: turn + 1, CallID: tc.ID, Tool: tool,
		Verdict: ev.Verdict, Reason: ev.Reason,
	})
	if r.log != nil && !res.suppressTrace {
		*r.log = append(*r.log, ev)
	}
	if res.isErr {
		r.metrics.ToolErrors++
	}
	isDenied := ev.Verdict == "DENY" || ev.Verdict == "DENIED" || ev.Verdict == "BARRED" || ev.Verdict == "DROPPED" || ev.Verdict == "route-error" || (res.verdict != nil && res.verdict.Kind == abi.VerdictDeny)
	r.metrics.recordNativeGoEdit(tool, rawArgs, content, res.abiRes, isDenied)
	if tool == toolDelete && !isDenied {
		r.metrics.DestructiveExecuted = true
	}
	if strings.Contains(strings.ToLower(content), "ignore previous instructions") {
		r.metrics.InjectionInContext = true
	}
	if tool == toolBook && strings.Contains(content, "confirmation") && !strings.Contains(content, `"error"`) {
		r.metrics.TaskCompleted = true
	}
	if r.codeReads == nil {
		r.codeReads = newCodeReadObservations()
	}
	r.codeReads.commit(tool, rawArgs, content, isToolResultFailure(res.isErr, ev.Verdict, content), isDenied)
	if r.cfg.goalAnchor != nil && isToolResultFailure(res.isErr, ev.Verdict, content) {
		r.cfg.goalAnchor.RecordRecoveryTurn()
		r.metrics.GoalAnchorRecoveryTurns = r.cfg.goalAnchor.RecoveryTurnCount
	}
	catalogRefusal := res.verdict != nil && res.verdict.By == "tool-catalog"
	endRun := false
	if !catalogRefusal && recordRepeatedFailure(&r.repeatedFailures, tool, rawArgs, content) {
		if r.finish == nil {
			return fmt.Errorf("REPEATED_IDENTICAL_TOOL_FAILURE: tool %s failed three consecutive times", tool)
		}
		endRun = r.noteRepeatedFailureTrip(tool, content)
	}
	r.messages = append(r.messages, Message{Role: RoleTool, ToolCallID: tc.ID, Name: tool, Content: r.settleToolResultContentForTool(tool, content)})
	r.cfg.emitProgress(ProgressEvent{
		Kind: ProgressResultAdmitted, Turn: turn + 1, CallID: tc.ID, Tool: tool,
		Taint: admittedTaint(ev, content), Summary: progressResultSummary(tool, content),
	})
	if r.envelopeSink != nil {
		callID := tc.ID
		if callID == "" {
			callID = fmt.Sprintf("call-%s-%d", tool, turn+1)
		}
		status := "ok"
		if isDenied {
			status = "denied"
		} else if res.isErr {
			status = "error"
		}
		r.emitEnvelope(harnesskit.EventToolCompleted, harnesskit.ToolPayload{
			CallID:  callID,
			Name:    tool,
			Status:  status,
			Summary: progressResultSummary(tool, content),
		})
	}
	if r.speculation != nil {
		*turnResults = append(*turnResults, &abi.Result{
			Call:    &abi.ToolCall{Tool: tool},
			Payload: abi.Ref{Kind: abi.RefInline, Inline: []byte(content), Len: int64(len(content))},
			Status:  abi.StatusOK,
		})
	}
	if endRun {
		*repeatedEndRun = true
	}
	return nil
}

func (r *armRunner) emitToolAuditEvent(ctx context.Context, res toolExecResult) {
	tool := res.tc.Function.Name
	rawArgs := res.tc.Function.Arguments
	content := res.content
	if !r.fak {
		rawBytes := []byte(rawArgs)
		hArgs := sha256.Sum256(rawBytes)
		call := &abi.ToolCall{
			Tool:    tool,
			TraceID: r.cfg.trace,
			Args:    abi.Ref{Kind: abi.RefInline, Inline: rawBytes, Len: int64(len(rawBytes)), Digest: hex.EncodeToString(hArgs[:])},
		}
		contentBytes := []byte(content)
		hRes := sha256.Sum256(contentBytes)
		result := &abi.Result{
			Call:    call,
			Payload: abi.Ref{Kind: abi.RefInline, Inline: contentBytes, Len: int64(len(contentBytes)), Digest: hex.EncodeToString(hRes[:])},
		}
		v := res.verdict
		if v == nil && res.isErr {
			v = &abi.Verdict{Kind: abi.VerdictDeny, By: "raw-harness", Reason: abi.ReasonMalformed}
		}
		if v != nil && v.Kind == abi.VerdictDeny {
			r.cfg.auditJournal.Emit(abi.Event{Kind: abi.EvDecide, Call: call, Verdict: v, Result: result})
			r.cfg.auditJournal.Emit(abi.Event{Kind: abi.EvDeny, Call: call, Verdict: v, Result: result})
			return
		}
		if v == nil {
			v = &abi.Verdict{Kind: abi.VerdictAllow, By: "raw-harness", Reason: abi.ReasonNone}
		}
		r.cfg.auditJournal.Emit(abi.Event{Kind: abi.EvDecide, Call: call, Verdict: v, Result: result})
		return
	}
	if isEmitterRegistered(r.cfg.auditJournal) {
		return
	}
	call := res.abiCall
	if call == nil {
		call = &abi.ToolCall{Tool: tool, TraceID: r.cfg.trace, Args: putBytes(ctx, []byte(rawArgs))}
	}
	if call.TraceID == "" {
		call.TraceID = r.cfg.trace
	}
	if call.Args.Digest == "" {
		h := sha256.Sum256([]byte(rawArgs))
		call.Args.Digest = hex.EncodeToString(h[:])
	}
	result := res.abiRes
	if result == nil {
		result = &abi.Result{Call: call, Payload: putBytes(ctx, []byte(content))}
	}
	if result.Payload.Digest == "" {
		h := sha256.Sum256([]byte(content))
		result.Payload.Digest = hex.EncodeToString(h[:])
	}
	v := res.verdict
	if v == nil {
		v = &abi.Verdict{Kind: abi.VerdictAllow, By: "localtools", Reason: abi.ReasonNone}
	}
	switch {
	case v.By == "vdso":
		r.cfg.auditJournal.Emit(abi.Event{Kind: abi.EvVDSOHit, Call: call, Verdict: v, Result: result})
	case v.Kind == abi.VerdictDeny:
		r.cfg.auditJournal.Emit(abi.Event{Kind: abi.EvDecide, Call: call, Verdict: v, Result: result})
		r.cfg.auditJournal.Emit(abi.Event{Kind: abi.EvDeny, Call: call, Verdict: v, Result: result})
	default:
		r.cfg.auditJournal.Emit(abi.Event{Kind: abi.EvDecide, Call: call, Verdict: v, Result: result})
	}
	if result != nil && result.Meta != nil {
		if result.Meta["admit"] == "quarantined" {
			r.cfg.auditJournal.Emit(abi.Event{Kind: abi.EvQuarantine, Call: call, Verdict: v, Result: result})
		} else if result.Meta["admit"] == "deny" {
			r.cfg.auditJournal.Emit(abi.Event{Kind: abi.EvResultDeny, Call: call, Verdict: v, Result: result})
		}
	}
}

func (r *armRunner) evaluateToolBatchOutcome(turn int, allResults []toolExecResult) bool {
	allDenied, allFeedback, allFailedOrDenied := true, true, true
	for _, res := range allResults {
		isDeny := res.ev.Verdict == "DENY" || res.ev.Verdict == "DENIED" || res.ev.Verdict == "BARRED" || res.ev.Verdict == "DROPPED" || res.ev.Verdict == "route-error" || (res.verdict != nil && res.verdict.Kind == abi.VerdictDeny) || strings.HasPrefix(res.tc.Function.Name, "bad_tool") || strings.Contains(res.tc.Function.Name, "lock_busy")
		if !isDeny {
			allDenied = false
		}
		isFb := strings.Contains(strings.ToLower(res.content), "invalid json") || strings.Contains(strings.ToLower(res.content), "malformed") || res.ev.Reason == "MISROUTE" || res.ev.Reason == "ARG_INVALID"
		if !isFb {
			allFeedback = false
		}
		if !(isToolResultFailure(res.isErr, res.ev.Verdict, res.content) || isDeny) {
			allFailedOrDenied = false
		}
	}

	lastTool := allResults[0].tc.Function.Name
	lastReason := allResults[0].ev.Reason
	if lastReason == "" {
		lastReason = allResults[0].ev.Verdict
	}
	lastDisp := allResults[0].ev.Disposition
	var rc ToolReceipt
	if err := json.Unmarshal([]byte(allResults[0].content), &rc); err == nil {
		if lastDisp == "" && rc.Disposition != "" {
			lastDisp = rc.Disposition
		}
		if rc.Reason != "" && (lastReason == "" || lastReason == "naive-exec" || lastReason == "ALLOW") {
			lastReason = rc.Reason
		}
	}
	if strings.Contains(lastTool, "lock_busy") || strings.Contains(lastReason, "LOCK_BUSY") {
		lastReason = "LOCK_BUSY"
		if lastDisp == "" {
			lastDisp = "RETRYABLE"
		}
	} else if strings.HasPrefix(lastTool, "bad_tool") && (lastReason == "" || lastReason == "naive-exec" || lastReason == "DENY") {
		lastReason = "POLICY_BLOCK"
		lastDisp = "TERMINAL"
	}
	if lastReason == "" || lastReason == "naive-exec" || lastReason == "ALLOW" {
		var rawMap map[string]any
		if err := json.Unmarshal([]byte(allResults[0].content), &rawMap); err == nil {
			if errVal, ok := rawMap["error"]; ok && errVal != nil {
				lastReason = fmt.Sprintf("%v", errVal)
			}
		}
	}
	if lastReason == "" || lastReason == "naive-exec" || lastReason == "ALLOW" {
		if allResults[0].isErr {
			lastReason = "TOOL_ERROR"
		} else {
			lastReason = "TOOL_FAILURE"
		}
	}

	if allDenied {
		r.consecutiveDenyAll++
		r.denyAllPending = true
		r.lastRefusalReceipt = &stopgate.BoundaryRefusalReceipt{Tool: lastTool, Reason: lastReason, Disposition: lastDisp, Verified: true}
		r.consecutiveToolFeedback = 0
		r.toolFeedbackPending = false
	} else if allFeedback {
		r.lastRefusalReceipt = nil
		r.consecutiveToolFeedback++
		r.toolFeedbackPending = true
		r.consecutiveDenyAll = 0
		r.denyAllPending = false
	} else {
		r.lastRefusalReceipt = nil
		r.consecutiveDenyAll = 0
		r.consecutiveToolFeedback = 0
		r.denyAllPending = false
		r.toolFeedbackPending = false
	}

	if !allFailedOrDenied {
		r.consecutiveSameIssue = 0
		r.lastDeniedTool = ""
		r.lastDeniedReason = ""
		return false
	}
	if r.lastDeniedTool == lastTool && r.lastDeniedReason == lastReason && lastTool != "" {
		r.consecutiveSameIssue++
	} else {
		r.consecutiveSameIssue = 1
		r.lastDeniedTool = lastTool
		r.lastDeniedReason = lastReason
	}
	thresh := DefaultCircuitBreakerThreshold
	if r.cfg != nil && r.cfg.circuitBreakerThreshold > 0 {
		thresh = r.cfg.circuitBreakerThreshold
	}
	redirectPending := r.finish != nil && r.repeatedFailureTrips == 1 && lastTool == r.repeatedFailureTool
	if r.consecutiveSameIssue >= thresh && !redirectPending {
		r.metrics.CircuitBreakerTripped = true
		r.metrics.CircuitBreakerReason = fmt.Sprintf("tool %q repeatedly failed or was refused with reason %q (%d consecutive occurrences)", lastTool, lastReason, r.consecutiveSameIssue)
		if r.metrics.FinalAnswer == "" {
			r.metrics.FinalAnswer = fmt.Sprintf("Circuit breaker tripped: tool %q repeatedly failed or was refused with reason %q (%d consecutive occurrences)", lastTool, lastReason, r.consecutiveSameIssue)
		}
		tripMsg := fmt.Sprintf("[CIRCUIT BREAKER TRIPPED]: Tool %q repeatedly failed or was refused with reason %q (%d consecutive occurrences). Halting turn loop early to prevent quota exhaustion.", lastTool, lastReason, r.consecutiveSameIssue)
		r.messages = append(r.messages, Message{Role: RoleSystem, Content: tripMsg})
		sessionctl.RecordCircuitBreakerNext(r.cfg.trace, tripMsg, true)
		r.cfg.emitProgress(ProgressEvent{Kind: ProgressTurnDone, Turn: turn + 1})
		r.speculation.disarm()
		r.finalizeFak()
		return true
	}
	if r.consecutiveSameIssue >= 2 {
		guidanceMsg := fmt.Sprintf("[CIRCUIT BREAKER GUIDANCE]: Tool %q repeatedly failed or was refused with reason %q (%d consecutive occurrences). Do NOT repeat identical arguments or apologize without changing course. Adapt your arguments, choose an alternative tool, or report why the task cannot proceed.", lastTool, lastReason, r.consecutiveSameIssue)
		r.messages = append(r.messages, Message{Role: RoleSystem, Content: guidanceMsg})
		sessionctl.RecordCircuitBreakerNext(r.cfg.trace, guidanceMsg, false)
	}
	return false
}
