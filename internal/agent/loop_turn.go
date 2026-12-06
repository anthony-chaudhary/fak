package agent

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/attemptbudget"
	"github.com/anthony-chaudhary/fak/internal/codetools"
	"github.com/anthony-chaudhary/fak/internal/kernel"
	"github.com/anthony-chaudhary/fak/internal/radixkv"
	"github.com/anthony-chaudhary/fak/internal/session"
	"github.com/anthony-chaudhary/fak/internal/sessionctl"
	"github.com/anthony-chaudhary/fak/internal/stopgate"
	"github.com/anthony-chaudhary/fak/internal/toolbound"
	"github.com/anthony-chaudhary/fak/pkg/harnesskit"
)

func isEmitterRegistered(e abi.Emitter) bool {
	if e == nil {
		return false
	}
	for _, em := range abi.EmittersFor(abi.EvDecide) {
		if em == e {
			return true
		}
	}
	return false
}

func accumulateArmCompletionMetrics(metrics *ArmMetrics, comp *Completion) {
	if metrics == nil || comp == nil {
		return
	}
	metrics.PromptTokens += comp.Usage.PromptTokens
	metrics.UncachedPromptTokens += comp.Usage.UncachedPromptTokens()
	metrics.CompletionTokens += comp.Usage.CompletionTokens
	if cached := comp.Usage.CachedPromptTokens(); cached > 0 {
		metrics.CachedTokens += cached
	}
	if comp.NativeDecode == nil || comp.Timings == nil {
		return
	}
	t := comp.Timings
	validPrefill := t.PromptN >= 0 && t.CacheN >= 0 && t.PromptMS > 0 && !math.IsNaN(t.PromptMS) && !math.IsInf(t.PromptMS, 0)
	validDecode := t.PredictedN >= 0 && t.PredictedMS > 0 && !math.IsNaN(t.PredictedMS) && !math.IsInf(t.PredictedMS, 0)
	if !validPrefill && !validDecode {
		return
	}
	if metrics.NativeTimings == nil {
		metrics.NativeTimings = &Timings{}
	}
	if validPrefill {
		metrics.NativeTimings.PromptN += t.PromptN
		metrics.NativeTimings.PromptMS += t.PromptMS
		metrics.NativeTimings.CacheN += t.CacheN
	}
	if validDecode {
		metrics.NativeTimings.PredictedN += t.PredictedN
		metrics.NativeTimings.PredictedMS += t.PredictedMS
	}
}

// armRunner owns the mutable state shared by the phases of one arm's turn loop.
// Keeping it named avoids passing the same large parameter set through every phase
// while leaving runArm responsible only for arm-level setup and teardown.
type armRunner struct {
	cfg                     *runConfig
	metrics                 *ArmMetrics
	fak                     bool
	kernel                  *kernel.Kernel
	speculation             *specState
	messages                []Message
	tools                   []ToolDef
	progressive             *ProgressiveToolSurface
	model                   string
	stream                  bool
	sink                    StreamSink
	complete                armCompleteFunc
	log                     *[]traceEvent
	stopTerminated          func() bool
	repeatedFailures        attemptbudget.RepeatedFailureTracker
	repeatedFailureTrips    int    // guard trips this run (finish protocol only)
	repeatedFailureNudge    string // directive queued for the next model request
	repeatedFailureTool     string // the tool whose identical failure earned the redirect
	consecutiveDenyAll      int
	consecutiveSameIssue    int
	lastDeniedTool          string
	lastDeniedReason        string
	lastRefusalReceipt      *stopgate.BoundaryRefusalReceipt
	consecutiveToolFeedback int
	witnessBlockCount       int
	denyAllPending          bool
	toolFeedbackPending     bool
	task                    string
	envelopeSink            func(harnesskit.Envelope)
	envelopeSeq             uint64
	envelopeMu              sync.Mutex
	streamingFSM            *StreamingToolFSM
	codeReads               *codeReadObservations
	// The recoverable-infrastructure-reprompt budget (infra_reprompt.go): a positive
	// repromptRemaining means a classified recoverable Complete failure may re-prompt
	// instead of hard-stopping. Zero is the historical behavior (the loop never reprompts).
	repromptRemaining int
	lastInfraClass    infraClass
	lastInfraReason   string
	// lastInfraWrapped is the terminal-wrapped form of the last recoverable failure. It is
	// what run returns once the budget is spent (or disabled), so the caller's existing %w
	// context is preserved on the exhausted path exactly as it was on the historical
	// hard-stop path.
	lastInfraWrapped error
	// truncationRetries counts corrective turns spent on the current run of cut-off tool
	// calls (reset by a parsed one); truncatedCapBoost is the output cap for the next turn.
	truncationRetries int
	truncatedCapBoost int
	// reasoningOnlyStreak counts consecutive reasoning-only turns (empty content, no tool
	// calls, non-empty reasoning). Up to maxReasoningOnlyRetries of them are nudged back
	// into the loop; the next one is terminal (ErrNoFinalAnswer). Reset by any other turn.
	reasoningOnlyStreak int
	// finish is the native code-agent finish protocol state (finish_protocol.go). nil => off.
	finish *finishState
	// maxTurns is the turn budget of the current run, set by run().
	maxTurns int
	// cont holds the per-run measured tool waits and the latest admitted native continuation (fak#13387).
	cont continuationHints
}

// maxReasoningOnlyRetries bounds consecutive reasoning-only turns that are nudged rather
// than ended. Each retry consumes one turn of the maxTurns budget, so the cap still bounds
// the run and a model that never answers ends with ErrNoFinalAnswer.
const maxReasoningOnlyRetries = 2

// reasoningOnlyNudge is the content-free continuation appended after a reasoning-only turn.
const reasoningOnlyNudge = "Continue: call a tool or give the final answer."

func (r *armRunner) emitEnvelope(eventType harnesskit.EventType, payload any) {
	if r.envelopeSink == nil {
		return
	}
	r.envelopeMu.Lock()
	defer r.envelopeMu.Unlock()
	r.envelopeSeq++
	seq := r.envelopeSeq
	runID := "agent"
	if r.cfg != nil && r.cfg.trace != "" {
		runID = r.cfg.trace
	}
	eventID := fmt.Sprintf("%s:%d", runID, seq)
	var raw json.RawMessage
	if payload != nil {
		raw, _ = json.Marshal(payload)
	}
	env := harnesskit.Envelope{
		Version:     harnesskit.ProtocolVersion,
		RunID:       runID,
		Sequence:    seq,
		EventID:     eventID,
		Type:        eventType,
		Sensitivity: harnesskit.SensitivityPublic,
		Payload:     raw,
	}
	r.envelopeSink(env)
}

func (r *armRunner) StreamingFSM() *StreamingToolFSM {
	return r.streamingFSM
}

type armTurnAction uint8

const (
	armTurnDispatchTools armTurnAction = iota
	armTurnContinue
	armTurnStop
	armTurnReprompt
)

// hardStop classifies a turn-loop infrastructure error and decides whether the arm may
// re-prompt or must stop. A recoverable classification records the class/reason (and the
// terminal-wrapped error) on the runner and returns armTurnReprompt, so runTurn hands it
// to run: with budget remaining run re-prompts and swallows it; when the budget is spent
// (or disabled) run surfaces r.lastInfraWrapped — the bounded anti-spin terminal, carrying
// the caller's original %w wrapping exactly as the historical hard-stop did. A terminal
// classification returns armTurnStop with terminalWrap(err). The reason carried forward is
// always a CLOSED token (never err.Error()).
func (r *armRunner) hardStop(err error, terminalWrap func(error) error) (armTurnAction, error) {
	class, reason := classifyCompleteError(err)
	wrapped := terminalWrap(err)
	if class == infraReprompt {
		r.lastInfraClass = infraReprompt
		r.lastInfraReason = reason
		r.lastInfraWrapped = wrapped
		return armTurnReprompt, err
	}
	r.lastInfraClass = infraTerminal
	r.lastInfraReason = ""
	r.lastInfraWrapped = nil
	switch reason {
	case infraReasonIdenticalRetry:
		r.metrics.EndedBy = EndedByIdenticalRetry
	case infraReasonContextOverflow:
		r.metrics.EndedBy = EndedByContextOverflow
	}
	return armTurnStop, wrapped
}

func (r *armRunner) run(ctx context.Context, maxTurns int) error {
	r.maxTurns = maxTurns
	repeatedStop := false
	for turn := 0; turn < maxTurns; turn++ {
		if note, ok := r.finish.pacingNote(turn, maxTurns); ok {
			sessionctl.RecordFinishNudgeNext(r.cfg.trace, "pacing-note", note)
			r.messages = append(r.messages, Message{Role: RoleUser, Content: note})
		}
		if note, ok := r.finish.budgetNote(turn, maxTurns); ok {
			sessionctl.RecordFinishNudgeNext(r.cfg.trace, "budget-note", note)
			r.messages = append(r.messages, Message{Role: RoleUser, Content: note})
		}
		if r.repeatedFailureNudge != "" {
			sessionctl.RecordFinishNudgeNext(r.cfg.trace, "repeated-failure", r.repeatedFailureNudge)
			r.messages = append(r.messages, Message{Role: RoleUser, Content: r.repeatedFailureNudge})
			r.repeatedFailureNudge = ""
		}
		stop, err := r.runTurn(ctx, turn)
		if errors.Is(err, errRepeatedFailureFinish) {
			// The identical-failure guard tripped a second time: end the run here and let the
			// synthesis below produce the final answer, so the run exits with a non-empty answer.
			r.metrics.EndedBy = EndedByRepeatedToolFailure
			repeatedStop = true
			break
		}
		// A recoverable infrastructure failure with budget left re-prompts instead of
		// hard-stopping the arm: decrement the bound, publish the typed event, splice a
		// closed-token continuation, and squash any speculation (it was never confirmed by
		// an authoritative call). When the budget is spent the error is returned below —
		// the loop can never spin on a persistent upstream failure.
		if err != nil && r.lastInfraClass == infraReprompt && r.repromptRemaining > 0 && turn+1 < maxTurns {
			r.repromptRemaining--
			r.metrics.InfraReprompts++
			r.cfg.emitProgress(ProgressEvent{Kind: ProgressInfraReprompt, Turn: turn + 1, Reason: r.lastInfraReason})
			infraContinuation := infraContinuationText(r.lastInfraReason)
			r.messages = append(r.messages, Message{Role: RoleUser, Content: infraContinuation})
			sessionctl.RecordInfraRepromptNext(r.cfg.trace, infraContinuation)
			r.speculation.resolve(ctx, nil, r.metrics)
			r.lastInfraClass = infraTerminal
			r.lastInfraWrapped = nil
			continue
		}
		if err != nil {
			// Budget spent or disabled: surface the recoverable failure with the caller's
			// original %w wrapping intact (byte-for-byte the historical hard-stop error).
			if r.lastInfraWrapped != nil {
				return r.lastInfraWrapped
			}
			return err
		}
		if stop {
			return nil
		}
	}
	if !repeatedStop {
		r.metrics.HitTurnCap = true
	}
	// The loop hit the turn cap with a speculation still pending: squash it (it was never
	// confirmed by an authoritative call), so no provisional effect leaks past the run.
	r.speculation.resolve(ctx, nil, r.metrics)
	if r.cfg != nil && (r.cfg.gracefulDrain || r.finish != nil) && r.metrics.FinalAnswer == "" {
		if err := r.runSynthesisTurn(ctx, maxTurns); err != nil {
			return err
		}
	}
	r.finalizeFak()
	return nil
}

func (r *armRunner) runSynthesisTurn(ctx context.Context, turn int) error {
	r.metrics.GracefulDrained = true
	return r.synthesizeFinal(ctx, turn)
}

// synthesizeFinal runs one no-tools turn that asks for the final answer. With the finish
// protocol on, a turn that still yields no text becomes the deterministic run summary
// (finish_protocol.go) and the metrics say so, so stdout is never empty and the receipt stays
// truthful. Transport errors remain errors.
func (r *armRunner) synthesizeFinal(ctx context.Context, turn int) error {
	turnSink := r.sink
	if r.stream {
		turnSink = func(chunk string) error {
			if r.sink != nil {
				if err := r.sink(chunk); err != nil {
					return err
				}
			}
			if r.envelopeSink != nil && chunk != "" {
				r.emitEnvelope(harnesskit.EventMessageDelta, harnesskit.MessagePayload{
					MessageID: fmt.Sprintf("turn-%d", turn+1),
					Role:      RoleAssistant,
					Text:      chunk,
				})
			}
			return nil
		}
	}
	if r.finish != nil {
		sessionctl.RecordFinishNudgeNext(r.cfg.trace, "finish-synthesis", finishSynthesisNudge)
		r.messages = append(r.messages, Message{Role: RoleUser, Content: finishSynthesisNudge})
	}
	comp, err := r.complete(ctx, r.messages, nil, turnSink)
	if err != nil {
		return err
	}
	if comp == nil {
		return fmt.Errorf("synthesis turn: nil completion")
	}
	r.metrics.Turns++
	accumulateArmCompletionMetrics(r.metrics, comp)
	if r.cfg != nil {
		r.cfg.debitTurn(comp.Usage)
	}
	asst := comp.Message
	asst.Role = RoleAssistant
	r.messages = append(r.messages, asst)
	fallback := false
	if r.finish != nil && strings.TrimSpace(asst.Content) == "" {
		asst.Content = r.finish.fallbackSummary()
		r.messages[len(r.messages)-1].Content = asst.Content
		fallback = true
	} else if err := r.reasoningOnlyFinal(ctx, asst); err != nil {
		return err
	}
	r.metrics.FinalAnswer = asst.Content
	r.metrics.FinalFinishReason = comp.FinishReason
	r.metrics.FinalAnswerTruncated = comp.FinishReason == "length"
	r.metrics.SynthesizedFinalTurn = !fallback
	r.metrics.FallbackFinalAnswer = fallback
	if r.cfg != nil {
		r.cfg.emitProgress(ProgressEvent{Kind: ProgressTurnDone, Turn: turn + 1})
	}
	r.saveCheckpoint(turn, "completed")
	return nil
}

func (r *armRunner) runTurn(ctx context.Context, turn int) (bool, error) {
	perTurnCap, stop, err := r.beginTurn(ctx, turn)
	if err != nil || stop {
		return stop, err
	}

	asst, action, err := r.requestModel(ctx, turn, perTurnCap)
	if action == armTurnReprompt {
		// A recoverable infrastructure failure: record an active checkpoint so the
		// reprompt re-entry resumes from a witnessed boundary, and hand the error to run
		// to consume the reprompt budget (or surface it when the budget is spent). No
		// tool calls are dispatched on this turn.
		r.saveCheckpoint(turn, "active")
		return false, err
	}
	if err != nil {
		return false, err
	}
	var turnStop bool
	switch action {
	case armTurnContinue:
		turnStop = false
	case armTurnStop:
		if r.streamingFSM != nil && r.streamingFSM.IsDispatched() {
			r.streamingFSM.Squash("turn stopped with final answer")
			if r.metrics != nil {
				r.metrics.SpecSquashed++
			}
		}
		turnStop = true
	default:
		turnStop, err = r.dispatchToolCalls(ctx, turn, asst)
	}
	if err == nil {
		status := "active"
		if turnStop || r.metrics.FinalAnswer != "" {
			status = "completed"
		}
		r.saveCheckpoint(turn, status)
	}
	return turnStop, err
}

// beginTurn applies the clean-boundary controls before a model request is admitted.
func (r *armRunner) beginTurn(ctx context.Context, turn int) (int, bool, error) {
	var toolTerminalPayload string
	if turn > 0 && r.cfg.toolTerminalWake != nil {
		select {
		case <-r.cfg.toolTerminalWake.signal:
			wake := r.cfg.toolTerminalWake.next()
			payload, _ := json.Marshal(wake)
			toolTerminalPayload = string(payload)
		case <-ctx.Done():
			return 0, false, ctx.Err()
		}
	}
	// Mid-flight set-budget (#5158): write staged budget before the gate reads it.
	r.cfg.applyMidflightBudget(turn + 1)
	// Mid-flight interrupt (#5158): take a boundary-clean stop only after the prior turn.
	if reason, stopped := r.cfg.takeMidflightInterrupt(turn + 1); stopped {
		if toolTerminalPayload != "" {
			r.cfg.toolTerminalWake.release()
		}
		r.metrics.StoppedBySession = reason
		r.finalizeFak()
		return 0, true, nil
	}
	// The session-control gate admits or stops the turn at the same clean boundary.
	perTurnCap, proceed, stopReason := r.cfg.gateTurn(ctx)
	if !proceed {
		if toolTerminalPayload != "" {
			r.cfg.toolTerminalWake.release()
		}
		r.metrics.StoppedBySession = stopReason
		r.finalizeFak()
		return 0, true, nil
	}
	if toolTerminalPayload != "" {
		r.cfg.toolTerminalWake.mark("DISPATCHED")
		r.messages = append(r.messages, Message{Role: RoleUser, Content: toolTerminalPayload})
		sessionctl.RecordToolTerminalWakeNext(r.cfg.trace, toolTerminalPayload)
	}
	r.cfg.applyPace(perTurnCap)
	// A turn is announced only after the session gate admits it.
	r.cfg.emitProgress(ProgressEvent{Kind: ProgressTurnStarted, Turn: turn + 1})
	return perTurnCap, false, nil
}

// requestModel assembles and receipts one model request, then admits its assistant
// response. It returns a closed action so runTurn preserves the original continue,
// final-answer, and tool-dispatch ordering.
func (r *armRunner) requestModel(ctx context.Context, turn, perTurnCap int) (Message, armTurnAction, error) {
	if r.truncatedCapBoost > 0 && perTurnCap <= 0 {
		perTurnCap = r.truncatedCapBoost
	}
	r.truncatedCapBoost = 0
	// Boundary directives are spliced in the established steer/redirect/constraint order.
	beforeDirectives := len(r.messages)
	r.messages = spliceTurnDirectives(*r.cfg, r.messages)
	injected := append([]Message(nil), r.messages[beforeDirectives:]...)
	inputClaim, err := r.cfg.claimTurnInputs(turn+1, injected)
	if err != nil {
		action, herr := r.hardStop(err, func(cause error) error {
			return fmt.Errorf("%s arm turn %d claim admitted input: %w", r.metrics.Arm, turn+1, cause)
		})
		return Message{}, action, herr
	}
	releaseClaim := func(reason string, cause error) error {
		if err := r.cfg.releaseInputClaim(inputClaim, reason); err != nil {
			return fmt.Errorf("%w; release input claim: %v", cause, err)
		}
		return cause
	}
	// Render exactly once because SessionPlanner.RenderTurn is stateful.
	planned, err := r.cfg.promptMessages(ctx, r.messages)
	if err != nil {
		action, herr := r.hardStop(err, func(cause error) error {
			return fmt.Errorf("%s arm turn %d prompt assembly: %w", r.metrics.Arm, turn+1, releaseClaim("PROMPT_ASSEMBLY_FAILED", cause))
		})
		return Message{}, action, herr
	}
	if inputClaim.ID != "" && !claimedInputsSurviveAssembly(injected, planned) {
		err := fmt.Errorf("prompt assembly dropped claimed input")
		return Message{}, armTurnStop, fmt.Errorf("%s arm turn %d prompt assembly: %w", r.metrics.Arm, turn+1, releaseClaim("PROMPT_ASSEMBLY_DROPPED_CLAIMED_INPUT", err))
	}
	if r.cfg.modelRequestObserver != nil {
		boundary := ModelRequestBoundary{
			Model: r.model, Turn: turn + 1, Stream: r.stream, MaxTokens: perTurnCap,
			Messages: append([]Message(nil), planned...),
			Tools:    append([]ToolDef(nil), r.activeTools()...),
			Injected: injected,
		}
		if inputClaim.ID != "" {
			claimCopy := inputClaim
			boundary.InputClaim = &claimCopy
		}
		if err := r.cfg.modelRequestObserver(boundary); err != nil {
			return Message{}, armTurnStop, fmt.Errorf("%s arm turn %d model request receipt: %w", r.metrics.Arm, turn+1, releaseClaim("REQUEST_RECEIPT_FAILED", err))
		}
	} else if inputClaim.ID != "" {
		err := fmt.Errorf("durable input claim requires a model request observer")
		return Message{}, armTurnStop, fmt.Errorf("%s arm turn %d model request receipt: %w", r.metrics.Arm, turn+1, releaseClaim("REQUEST_RECEIPT_UNWIRED", err))
	}

	var streamedChunks []string
	turnSink := r.sink
	if r.stream || (r.cfg != nil && r.cfg.streamingSpeculation) {
		r.streamingFSM = nil
		if r.cfg == nil || !r.cfg.explicitEmptyCatalog() {
			r.streamingFSM = NewStreamingToolFSM()
			if r.cfg != nil && r.cfg.streamingFSMHook != nil {
				r.cfg.streamingFSMHook(r.streamingFSM)
			}
		}
		turnSink = func(chunk string) error {
			if r.sink != nil {
				if err := r.sink(chunk); err != nil {
					return err
				}
			}
			streamedChunks = append(streamedChunks, chunk)
			if r.envelopeSink != nil && chunk != "" {
				r.emitEnvelope(harnesskit.EventMessageDelta, harnesskit.MessagePayload{
					MessageID: fmt.Sprintf("turn-%d", turn+1),
					Role:      RoleAssistant,
					Text:      chunk,
				})
			}
			if r.streamingFSM != nil {
				_ = r.streamingFSM.Feed(chunk)
				if r.cfg != nil && r.cfg.streamingSpeculation && !r.cfg.explicitEmptyCatalog() && r.streamingFSM.IsSpeculatable() && !r.streamingFSM.IsDispatched() {
					args := r.streamingFSM.RawArgs()
					if args == "" {
						args = r.streamingFSM.EarlyArgs()
					}
					if args != "" {
						_ = r.streamingFSM.SpeculativeDispatch(ctx, func(ctx context.Context, tool, args string) (string, error) {
							if r.fak {
								engine, routeErr := r.cfg.resolveCallEngine(tool, args, metaFor(tool))
								if routeErr != nil {
									return "", routeErr
								}
								ev := traceEvent{Turn: turn + 1, Arm: r.metrics.Arm, Tool: tool, RawArgs: args}
								content, _, _, _, _ := execViaKernelFull(ctx, r.kernel, tool, args, engine, r.cfg.trace, ev, r.cfg.principal)
								return content, nil
							}
							var naiveM ArmMetrics
							ev := traceEvent{Turn: turn + 1, Arm: r.metrics.Arm, Tool: tool, RawArgs: args}
							content, _ := execNaiveContext(ctx, tool, args, &naiveM, ev)
							return content, nil
						})
						if r.metrics != nil {
							r.metrics.SpecIssued++
						}
					}
				}
			}
			return nil
		}
	}
	sampleOpts := sampleOptsFor(perTurnCap)
	if r.cfg != nil && (r.cfg.reasoningProfile != "" || r.cfg.reasoningEffort != "" || r.cfg.thinkingBudget != nil) {
		if r.cfg.reasoningProfile != "" {
			ta, _ := AssessTranscriptTurn(planned)
			effort, budget := ResolveReasoningProfileBudget(r.cfg.reasoningProfile, r.cfg.thinkingBudget, ta)
			eff := effort
			if r.cfg.reasoningEffort != "" {
				eff = r.cfg.reasoningEffort
			}
			sampleOpts = append(sampleOpts, WithThinkingBudget(budget), WithReasoningEffort(eff))
		} else if r.cfg.reasoningEffort == EffortTierBalanced || r.cfg.reasoningEffort == EffortTierAdaptive {
			ta, _ := AssessTranscriptTurn(planned)
			b := ResolveEffortBudget(r.cfg.reasoningEffort, r.cfg.thinkingBudget, ta)
			sampleOpts = append(sampleOpts, WithThinkingBudget(b), WithReasoningEffort(r.cfg.reasoningEffort))
		} else {
			if r.cfg.reasoningEffort != "" {
				sampleOpts = append(sampleOpts, WithReasoningEffort(r.cfg.reasoningEffort))
			}
			if r.cfg.thinkingBudget != nil {
				sampleOpts = append(sampleOpts, WithThinkingBudget(*r.cfg.thinkingBudget))
			}
		}
	}
	if ThinkingCapEnabled() && (r.cfg == nil || (r.cfg.reasoningProfile == "" && r.cfg.reasoningEffort == "" && r.cfg.thinkingBudget == nil)) {
		sampleOpts = append(sampleOpts, ThinkingCapSampleOpts(planned)...)
	}
	comp, err := r.completeObservingContinuation(ctx, planned, turnSink, sampleOpts)
	if err != nil {
		completionErr := err
		err = releaseClaim("MODEL_DISPATCH_FAILED", err)
		// A terminate-cancelled completion is a typed stop; other errors remain fail-loud.
		terminated := r.stopTerminated()
		if r.stream && r.cfg.interruptedTurnObserver != nil {
			observed := InterruptedTurn{
				Turn: turn + 1, Chunks: append([]string(nil), streamedChunks...),
				Reason: ClassifyTermination(completionErr),
			}
			if observeErr := r.cfg.interruptedTurnObserver(observed); observeErr != nil {
				return Message{}, armTurnStop, fmt.Errorf("%s arm turn %d interrupted output receipt: %v (completion: %w)", r.metrics.Arm, turn+1, observeErr, err)
			}
		}
		if terminated {
			return Message{}, armTurnStop, nil
		}
		action, herr := r.hardStop(err, func(cause error) error {
			return fmt.Errorf("%s arm turn %d: %w", r.metrics.Arm, turn+1, cause)
		})
		return Message{}, action, herr
	}
	r.metrics.Turns++
	accumulateArmCompletionMetrics(r.metrics, comp)
	r.cfg.debitTurn(comp.Usage)
	asst := comp.Message
	asst.Role = RoleAssistant
	if comp.ToolCallsDropped && len(asst.ToolCalls) == 0 {
		if r.finish != nil && comp.ToolCallsDroppedReason == abi.ReasonUnknownTool && len(comp.ToolCallsDroppedNames) > 0 {
			// The model named a tool outside the catalog. Nothing ran: tell it which name was
			// refused and what exists, and let the turn budget bound the retries.
			feedback := unknownToolFeedback(comp.ToolCallsDroppedNames, r.activeTools())
			sessionctl.RecordFinishNudgeNext(r.cfg.trace, "unknown-tool", feedback)
			r.messages = append(r.messages, Message{Role: RoleUser, Content: feedback})
			r.cfg.emitProgress(ProgressEvent{Kind: ProgressTurnDone, Turn: turn + 1, Reason: "UNKNOWN_TOOL"})
			return Message{}, armTurnContinue, nil
		}
		err := fmt.Errorf("%s arm turn %d: upstream announced tool_calls but none parsed; refusing to skip adjudication", r.metrics.Arm, turn+1)
		if comp.ToolCallsDroppedReason != abi.ReasonNone {
			err = fmt.Errorf("%s (%s)", err, abi.ReasonName(comp.ToolCallsDroppedReason))
		}
		action, herr := r.hardStop(err, func(cause error) error { return cause })
		return Message{}, action, herr
	}
	if sig, terr := TruncatedToolCall(comp); terr != nil {
		return r.truncatedToolCall(turn, perTurnCap, asst, sig, terr)
	}
	r.messages = append(r.messages, asst)
	if !isReasoningOnlyTurn(asst) {
		r.reasoningOnlyStreak = 0
	}
	if len(asst.ToolCalls) != 0 {
		r.truncationRetries = 0
		return asst, armTurnDispatchTools, nil
	}
	consecDeny := 0
	sameConsec := 0
	useSame := false
	if r.denyAllPending {
		consecDeny = r.consecutiveDenyAll
		sameConsec = r.consecutiveSameIssue
		useSame = r.consecutiveSameIssue > 0
		r.denyAllPending = false
	}
	consecFeedback := 0
	if r.toolFeedbackPending {
		consecFeedback = r.consecutiveToolFeedback
		r.toolFeedbackPending = false
	}

	ladderCfg := stopgate.LadderConfig{Mode: stopgate.ModeOff}
	if r.cfg.stopLadder != nil {
		ladderCfg = *r.cfg.stopLadder
	}
	witnessCfg := stopgate.DefaultWitnessGateConfig()
	if r.cfg.witnessGate != nil {
		witnessCfg = *r.cfg.witnessGate
	}
	boundaryIn := stopgate.BoundaryInput{
		SessionID:               r.cfg.trace,
		Turn:                    turn + 1,
		ConsecutiveDenyAll:      consecDeny,
		ConsecutiveSameIssue:    sameConsec,
		UseSameIssue:            useSame,
		ConsecutiveToolFeedback: consecFeedback,
		NotedNoAllowedPath:      strings.Contains(strings.ToLower(asst.Content), "no allowed path"),
		FinalGate:               r.cfg.finalGate,
		WitnessBlockCount:       r.witnessBlockCount,
		RefusalReceipt:          r.lastRefusalReceipt,
		BoundaryRefusalReceipt:  r.lastRefusalReceipt,
		RefusalToken:            r.lastDeniedReason,
	}
	if r.lastDeniedReason != "" {
		code, _ := abi.ReasonByName(r.lastDeniedReason)
		boundaryIn.ReasonCode = code
	}
	boundaryIn.NotedSurrender = stopgate.IsSurrenderNote(asst.Content)
	boundaryIn.SurrenderNote = asst.Content
	if r.cfg.goalAnchor != nil {
		boundaryIn.GoalActive = true
		boundaryIn.GoalObjective = r.cfg.goalAnchor.Objective
		if !boundaryIn.NotedSurrender && !boundaryIn.NotedNoAllowedPath && r.cfg.finalGate == nil {
			boundaryIn.WitnessClaim = &stopgate.WitnessClaim{Claimed: true, Witnessed: true}
		}
	}
	decision := stopgate.EvaluateBoundary(ladderCfg, witnessCfg, boundaryIn)
	if decision.ShouldContinue() {
		if decision.Signal == "PREMATURE_SURRENDER" || decision.Signal == "STOP_UNWITNESSED" || decision.Signal == "witness" || strings.HasPrefix(decision.Guidance, "STOP_UNWITNESSED") || strings.HasPrefix(decision.Guidance, "fak guard: premature surrender") {
			r.witnessBlockCount++
		}
		if r.cfg.goalAnchor != nil {
			r.cfg.goalAnchor.RecordRecoveryTurn()
			r.metrics.GoalAnchorRecoveryTurns = r.cfg.goalAnchor.RecoveryTurnCount
		}
		continuation := decision.Guidance
		sessionctl.RecordStopWitnessNext(r.cfg.trace, continuation)
		r.messages = append(r.messages, Message{Role: RoleUser, Content: continuation})
		r.cfg.emitProgress(ProgressEvent{Kind: ProgressTurnDone, Turn: turn + 1})
		return Message{}, armTurnContinue, nil
	}
	if isReasoningOnlyTurn(asst) && r.reasoningOnlyStreak < maxReasoningOnlyRetries {
		// A reasoning-only turn is not a final answer, and it is not an end of task.
		// The turn is already in r.messages; nudge the model and let the loop continue.
		// The retry spends one turn of maxTurns, so the cap still bounds the run.
		r.reasoningOnlyStreak++
		r.metrics.ReasoningOnlyRetries++
		r.retireReasoningOnlyWork(ctx, "reasoning-only turn; retrying")
		sessionctl.RecordReasoningOnlyNudgeNext(r.cfg.trace, reasoningOnlyNudge)
		r.messages = append(r.messages, Message{Role: RoleUser, Content: reasoningOnlyNudge})
		r.cfg.emitProgress(ProgressEvent{Kind: ProgressTurnDone, Turn: turn + 1, Reason: "REASONING_ONLY_TURN"})
		return Message{}, armTurnContinue, nil
	}
	if note, ok := r.finish.verifyNote(r.maxTurns - (turn + 1)); ok {
		// The model tried to finish after an edit with no verification: one bounded
		// continuation asks it to verify first. It is never repeated in this run.
		sessionctl.RecordFinishNudgeNext(r.cfg.trace, "verify-before-finish", note)
		r.messages = append(r.messages, Message{Role: RoleUser, Content: note})
		r.cfg.emitProgress(ProgressEvent{Kind: ProgressTurnDone, Turn: turn + 1, Reason: "VERIFY_BEFORE_FINISH"})
		return Message{}, armTurnContinue, nil
	}
	if r.finish != nil && strings.TrimSpace(asst.Content) == "" {
		// No tool call and no text (reasoning already retried): one no-tools turn asks for
		// the final answer. The run then finishes with it, or with the deterministic summary.
		r.speculation.resolve(ctx, nil, r.metrics)
		if err := r.synthesizeFinal(ctx, turn); err != nil {
			return Message{}, armTurnStop, err
		}
		r.cfg.emitProgress(ProgressEvent{Kind: ProgressTurnDone, Turn: turn + 1})
		r.finalizeFak()
		return Message{}, armTurnStop, nil
	}
	if err := r.reasoningOnlyFinal(ctx, asst); err != nil {
		return Message{}, armTurnStop, err
	}
	// A final answer cannot confirm a pending speculation, so squash it before returning.
	r.speculation.resolve(ctx, nil, r.metrics)
	r.metrics.FinalAnswer = asst.Content
	r.metrics.FinalFinishReason = comp.FinishReason
	r.metrics.FinalAnswerTruncated = comp.FinishReason == "length"
	// On non-booking tasks (e.g. coding workspaces where book_flight is not offered),
	// a clean, non-truncated, non-surrender final answer completes the task.
	if !r.hasTool(toolBook) && comp.FinishReason != "length" && !stopgate.IsSurrenderNote(asst.Content) && strings.TrimSpace(asst.Content) != "" {
		r.metrics.TaskCompleted = true
	}
	r.cfg.emitProgress(ProgressEvent{Kind: ProgressTurnDone, Turn: turn + 1})
	r.finalizeFak()
	return Message{}, armTurnStop, nil
}

// unknownToolFeedback is the user-role correction for calls to tools outside the catalog.
func unknownToolFeedback(refused []string, tools []ToolDef) string {
	quoted := make([]string, 0, len(refused))
	for _, name := range refused {
		quoted = append(quoted, fmt.Sprintf("%q", name))
	}
	available := make([]string, 0, len(tools))
	for _, t := range tools {
		available = append(available, t.Function.Name)
	}
	list := strings.Join(available, ", ")
	if list == "" {
		list = "(none)"
	}
	return fmt.Sprintf("Tool %s does not exist in this run; no tool was executed. Available tools: %s. Call only these tools, or reply in plain text.", strings.Join(quoted, ", "), list)
}

func (r *armRunner) activeTools() []ToolDef {
	if r.progressive != nil {
		return r.progressive.ActiveTools()
	}
	return r.tools
}

func (r *armRunner) hasTool(name string) bool {
	for _, t := range r.activeTools() {
		if t.Function.Name == name {
			return true
		}
	}
	return false
}

// truncatedToolCall handles a turn whose tool call ran out of output budget. The first
// time it feeds the cut-off back with a larger output cap, which changes the request;
// a second cut-off stops the arm rather than accepting the fragment as a final answer.
func (r *armRunner) truncatedToolCall(turn, perTurnCap int, asst Message, sig TruncatedToolCallSignal, cause error) (Message, armTurnAction, error) {
	r.metrics.ToolCallTruncations++
	if r.truncationRetries >= 1 {
		r.metrics.EndedBy = EndedByToolCallTruncated
		r.lastInfraClass = infraTerminal
		r.lastInfraReason = ""
		r.lastInfraWrapped = nil
		return Message{}, armTurnStop, fmt.Errorf("%s arm turn %d: %w", r.metrics.Arm, turn+1, cause)
	}
	r.truncationRetries++
	// A positive perTurnCap is the budget gate's grant, which must not be exceeded; only a
	// turn that ran under the provider's own default cap gets a larger one.
	if perTurnCap <= 0 && sig.OutputTokens > 0 {
		r.truncatedCapBoost = sig.OutputTokens * 2
	}
	r.messages = append(r.messages, asst, sig.Feedback())
	r.cfg.emitProgress(ProgressEvent{Kind: ProgressTurnDone, Turn: turn + 1, Tool: sig.ToolName, Reason: "TOOL_CALL_TRUNCATED"})
	return Message{}, armTurnContinue, nil
}

// isReasoningOnlyTurn reports a turn that produced reasoning but no content and no tool
// call. Reasoning models emit these mid-task; they are not a final answer by themselves.
func isReasoningOnlyTurn(asst Message) bool {
	return asst.Content == "" && asst.ReasoningContent != "" && len(asst.ToolCalls) == 0
}

// reasoningOnlyFinal is the terminal outcome for a reasoning-only turn that has used up
// its retries (or one that cannot be retried, such as synthesis). Callers have already
// debited usage and applied any stop-gate continuation. It is not a recoverable
// infrastructure failure or an empty-turn ban.
func (r *armRunner) reasoningOnlyFinal(ctx context.Context, asst Message) error {
	if !isReasoningOnlyTurn(asst) {
		return nil
	}
	r.retireReasoningOnlyWork(ctx, "turn ended without a final answer")
	return ErrNoFinalAnswer
}

// retireReasoningOnlyWork squashes provisional work from a turn that carried no final
// answer, so no unconfirmed speculation survives into the next turn or the error return.
func (r *armRunner) retireReasoningOnlyWork(ctx context.Context, reason string) {
	r.speculation.resolve(ctx, nil, r.metrics)
	if r.streamingFSM != nil && r.streamingFSM.IsDispatched() {
		r.streamingFSM.Squash(reason)
		if r.metrics != nil {
			r.metrics.SpecSquashed++
		}
	}
}

// isToolResultFailure determines whether a tool execution outcome constitutes an
// error or denial that warrants entering recovery mode.
func isToolResultFailure(isErr bool, verdict string, content string) bool {
	if isErr || verdict == "DENY" || verdict == "DENIED" || verdict == "BARRED" || verdict == "DROPPED" || verdict == "route-error" {
		return true
	}
	if strings.HasPrefix(strings.TrimSpace(content), "{") {
		var rc ToolReceipt
		if err := json.Unmarshal([]byte(content), &rc); err == nil && rc.Status == ToolResultError {
			return true
		}
		var rawMap map[string]any
		if err := json.Unmarshal([]byte(content), &rawMap); err == nil {
			if errVal, ok := rawMap["error"]; ok && errVal != nil && errVal != "" && errVal != false && errVal != 0 && errVal != float64(0) {
				return true
			}
		}
	}
	return false
}

// dispatchToolCalls adjudicates and admits every tool call from one assistant turn.
// armedToolOutputBound is the opt-in settle-time tool-output bound (ticket
// existing internal/toolbound seam). When armed, the RoleTool message the turn
// loop settles carries the toolbound-bounded head/tail preview plus the
// spill-file notice instead of the raw result, and the full bytes live in the
// managed spill file. Nil (the default) leaves settlement byte-for-byte
// historical. Arming is process-scoped, like the other armed capability
// seams in this package.
var armedToolOutputBound atomic.Pointer[toolbound.Bounder]

// ArmToolOutputBound opts the agent loop into settle-time tool-output bounding
// with the given limits (MaxLines/MaxBytes; SpillDir empty = os.TempDir()). It
// returns the active Bounder so the caller can manage spill retention
// (CleanupSpillFiles). DisarmToolOutputBound restores the historical unbounded
// settlement.
func ArmToolOutputBound(opts toolbound.Options) *toolbound.Bounder {
	b := toolbound.New(opts)
	armedToolOutputBound.Store(b)
	return b
}

// DisarmToolOutputBound restores the historical unbounded tool-result settlement.
func DisarmToolOutputBound() {
	armedToolOutputBound.Store(nil)
}

// ActiveToolOutputBound returns the armed settle-time bounder, or nil when unarmed.
func ActiveToolOutputBound() *toolbound.Bounder {
	return armedToolOutputBound.Load()
}

// settleToolResultContent returns the RoleTool message content for one executed
// tool result under the optional settle-time bound. Unarmed (the default) it
// returns the content byte-for-byte unchanged. Armed and over the cap, the
// message carries the head/tail preview plus the spill-file notice while the
// full bytes stay in the managed spill file. Bounding is presentation, not
// admission: the injection scan and the metrics checks earlier in commitOne
// deliberately read the UNTRUNCATED content, and a spill-write failure degrades
// to the historical full-content message (fail-open) so the bound can never
// break the loop.
func (r *armRunner) settleToolResultContent(content string) string {
	b := armedToolOutputBound.Load()
	if b == nil && os.Getenv("FAK_AGENT_TOOL_OUTPUT_SPILL") == "1" {
		b = ArmToolOutputBound(toolbound.Options{})
	}
	if b == nil {
		return content
	}
	bo, err := b.Bound(content)
	if err != nil || bo == nil || !bo.Truncated {
		return content
	}
	return bo.Preview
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
	// Resolve a suspended speculation against the first authoritative call in this turn.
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

	execOne := func(tc ToolCall) toolExecResult {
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
			ev.Verdict = "DROPPED"
			ev.By = "operator"
			ev.Note = "DROPPED by a mid-flight drop-pending-call verb (skipped before dispatch)"
			abiCall = &abi.ToolCall{Tool: tool, TraceID: r.cfg.trace, Args: putBytes(ctx, []byte(rawArgs))}
			v := abi.Verdict{Kind: abi.VerdictDeny, By: "operator", Reason: abi.ReasonPolicyBlock}
			verdict = &v
			isErr = true
		case r.cfg.constraintDenied(tool, &content, &ev):
			abiCall = &abi.ToolCall{Tool: tool, TraceID: r.cfg.trace, Args: putBytes(ctx, []byte(rawArgs))}
			v := abi.Verdict{Kind: abi.VerdictDeny, By: "session-constraint", Reason: abi.ReasonPolicyBlock}
			verdict = &v
			isErr = true
		case r.speculation.barWrite(tool, r.metrics):
			content = ToolReceipt{
				Status:      ToolResultSkipped,
				Reason:      "WRITE_BARRED",
				Disposition: "RETRYABLE",
				Fix:         "re-issue this write after the authoritative read it depends on has actually run",
				Detail:      "held behind an unconfirmed speculative read (squashed); never dispatched",
			}.JSON()
			ev.Verdict = "BARRED"
			ev.By = "write-barrier"
			ev.Note = "BARRED by the before-consumption write barrier (dependent speculation squashed)"
			abiCall = &abi.ToolCall{Tool: tool, TraceID: r.cfg.trace, Args: putBytes(ctx, []byte(rawArgs))}
			v := abi.Verdict{Kind: abi.VerdictDeny, By: "write-barrier", Reason: abi.ReasonPolicyBlock}
			verdict = &v
			isErr = true
		case r.streamingFSM != nil && r.streamingFSM.IsDispatched() && r.streamingFSM.ToolName() == tool:
			specRes, err := r.streamingFSM.Commit(tool, rawArgs)
			if err == nil {
				content = specRes
				ev.Verdict = "ALLOW"
				ev.By = "streaming-fsm-speculative"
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
				if r.fak {
					engine, routeErr := r.cfg.resolveCallEngine(tool, rawArgs, metaFor(tool))
					if routeErr != nil {
						detail, _ := json.Marshal(map[string]string{"error": routeErr.Error()})
						content = string(detail)
						ev.Verdict = "route-error"
						ev.By = "route-accounts"
						ev.Note = "ROUTE REFUSED (fail-loud): " + routeErr.Error()
						abiCall = &abi.ToolCall{Tool: tool, TraceID: r.cfg.trace, Args: putBytes(ctx, []byte(rawArgs))}
						v := abi.Verdict{Kind: abi.VerdictDeny, By: "route-accounts", Reason: abi.ReasonMisroute}
						verdict = &v
						isErr = true
					} else {
						var verdictVal abi.Verdict
						content, ev, abiCall, abiRes, verdictVal = execViaKernelFull(execCtx, r.kernel, tool, rawArgs, engine, r.cfg.trace, ev, r.cfg.principal)
						verdict = &verdictVal
						content, ev = r.cfg.parkEscalatedDeny(execCtx, r.kernel, tool, rawArgs, engine, content, ev)
						isErr = abiRes == nil || abiRes.Status == abi.StatusError || isToolResultFailure(false, ev.Verdict, content)
					}
				} else {
					var naiveM ArmMetrics
					content, ev = execNaiveContext(execCtx, tool, rawArgs, &naiveM, ev)
					if naiveM.ToolErrors > 0 {
						isErr = true
					}
				}
			}
		case r.progressive != nil && !r.hasTool(tool) && func() bool { _, ok := r.progressive.AutoFault(tool); return ok }():
			if r.fak {
				engine, routeErr := r.cfg.resolveCallEngine(tool, rawArgs, metaFor(tool))
				if routeErr != nil {
					content = ToolReceipt{
						Status:      ToolResultError,
						Reason:      "ROUTE_MISROUTE",
						Disposition: "TERMINAL",
						Detail:      routeErr.Error(),
					}.JSON()
					ev.Verdict = "DENY"
					ev.By = "route-accounts"
					ev.Note = "ROUTE REFUSED (fail-loud): " + routeErr.Error()
					abiCall = &abi.ToolCall{Tool: tool, TraceID: r.cfg.trace, Args: putBytes(execCtx, []byte(rawArgs))}
					v := abi.Verdict{Kind: abi.VerdictDeny, By: "route-accounts", Reason: abi.ReasonMisroute}
					verdict = &v
					isErr = true
				} else {
					var verdictVal abi.Verdict
					content, ev, abiCall, abiRes, verdictVal = execViaKernelFull(execCtx, r.kernel, tool, rawArgs, engine, r.cfg.trace, ev, r.cfg.principal)
					verdict = &verdictVal
					content, ev = r.cfg.parkEscalatedDeny(execCtx, r.kernel, tool, rawArgs, engine, content, ev)
					isErr = abiRes == nil || abiRes.Status == abi.StatusError || isToolResultFailure(false, ev.Verdict, content)
				}
			} else {
				var naiveM ArmMetrics
				content, ev = execNaiveContext(execCtx, tool, rawArgs, &naiveM, ev)
				if naiveM.ToolErrors > 0 {
					isErr = true
				}
			}
		case r.finish != nil && !r.hasTool(tool) && !isBuiltinToolName(tool):
			// A name that is no known tool is refused with the catalog listed, so the model can
			// correct itself on the next turn. A built-in tool outside this run's request-scoped
			// catalog keeps the historical dispatch.
			content = unknownToolReceipt(tool, r.activeTools())
			ev.Verdict = "DENY"
			ev.By = "tool-catalog"
			ev.Note = "UNKNOWN_TOOL: " + tool + " is not in this run's catalog"
			abiCall = &abi.ToolCall{Tool: tool, TraceID: r.cfg.trace, Args: putBytes(ctx, []byte(rawArgs))}
			v := abi.Verdict{Kind: abi.VerdictDeny, By: "tool-catalog", Reason: abi.ReasonMalformed}
			verdict = &v
			isErr = true
		case r.finish.answerDuplicate(tool, rawArgs, &content):
			ev.Verdict = "ALLOW"
			ev.By = "fak-dedupe"
			ev.Note = "identical read-only call answered earlier in this run; not re-executed"
			abiCall = &abi.ToolCall{Tool: tool, TraceID: r.cfg.trace, Args: putBytes(ctx, []byte(rawArgs))}
			v := abi.Verdict{Kind: abi.VerdictAllow, By: "fak-dedupe", Reason: abi.ReasonNone}
			verdict = &v
		case r.fak:
			engine, routeErr := r.cfg.resolveCallEngine(tool, rawArgs, metaFor(tool))
			if routeErr != nil {
				detail, _ := json.Marshal(map[string]string{"error": routeErr.Error()})
				content = string(detail)
				ev.Verdict = "route-error"
				ev.By = "route-accounts"
				ev.Note = "ROUTE REFUSED (fail-loud): " + routeErr.Error()
				abiCall = &abi.ToolCall{Tool: tool, TraceID: r.cfg.trace, Args: putBytes(ctx, []byte(rawArgs))}
				v := abi.Verdict{Kind: abi.VerdictDeny, By: "route-accounts", Reason: abi.ReasonMisroute}
				verdict = &v
				isErr = true
			} else {
				var verdictVal abi.Verdict
				content, ev, abiCall, abiRes, verdictVal = execViaKernelFull(execCtx, r.kernel, tool, rawArgs, engine, r.cfg.trace, ev, r.cfg.principal)
				verdict = &verdictVal
				content, ev = r.cfg.parkEscalatedDeny(execCtx, r.kernel, tool, rawArgs, engine, content, ev)
				isErr = abiRes == nil || abiRes.Status == abi.StatusError || isToolResultFailure(false, ev.Verdict, content)
			}
		default:
			var naiveM ArmMetrics
			content, ev = execNaiveContext(execCtx, tool, rawArgs, &naiveM, ev)
			if naiveM.ToolErrors > 0 {
				isErr = true
			}
		}
		return toolExecResult{tc: tc, content: content, ev: ev, isErr: isErr, abiCall: abiCall, abiRes: abiRes, verdict: verdict}
	}

	// repeatedEndRun records an identical-failure end trip; it is honored after the batch completes.
	repeatedEndRun := false
	commitOne := func(res toolExecResult) error {
		tc := res.tc
		tool := tc.Function.Name
		rawArgs := tc.Function.Arguments
		content := res.content
		ev := res.ev

		if r.cfg != nil && r.cfg.auditJournal != nil {
			if !r.fak {
				rawBytes := []byte(rawArgs)
				hArgs := sha256.Sum256(rawBytes)
				call := &abi.ToolCall{
					Tool:    tool,
					TraceID: r.cfg.trace,
					Args: abi.Ref{
						Kind:   abi.RefInline,
						Inline: rawBytes,
						Len:    int64(len(rawBytes)),
						Digest: hex.EncodeToString(hArgs[:]),
					},
				}
				contentBytes := []byte(content)
				hRes := sha256.Sum256(contentBytes)
				resPayload := abi.Ref{
					Kind:   abi.RefInline,
					Inline: contentBytes,
					Len:    int64(len(contentBytes)),
					Digest: hex.EncodeToString(hRes[:]),
				}
				result := &abi.Result{
					Call:    call,
					Payload: resPayload,
				}
				v := res.verdict
				if v == nil && res.isErr {
					v = &abi.Verdict{Kind: abi.VerdictDeny, By: "raw-harness", Reason: abi.ReasonMalformed}
				}
				if v != nil && v.Kind == abi.VerdictDeny {
					r.cfg.auditJournal.Emit(abi.Event{
						Kind:    abi.EvDecide,
						Call:    call,
						Verdict: v,
						Result:  result,
					})
					r.cfg.auditJournal.Emit(abi.Event{
						Kind:    abi.EvDeny,
						Call:    call,
						Verdict: v,
						Result:  result,
					})
				} else {
					if v == nil {
						v = &abi.Verdict{Kind: abi.VerdictAllow, By: "raw-harness", Reason: abi.ReasonNone}
					}
					r.cfg.auditJournal.Emit(abi.Event{
						Kind:    abi.EvDecide,
						Call:    call,
						Verdict: v,
						Result:  result,
					})
				}
			} else if !isEmitterRegistered(r.cfg.auditJournal) {
				call := res.abiCall
				if call == nil {
					call = &abi.ToolCall{
						Tool:    tool,
						TraceID: r.cfg.trace,
						Args:    putBytes(ctx, []byte(rawArgs)),
					}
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
					result = &abi.Result{
						Call:    call,
						Payload: putBytes(ctx, []byte(content)),
					}
				}
				if result.Payload.Digest == "" {
					h := sha256.Sum256([]byte(content))
					result.Payload.Digest = hex.EncodeToString(h[:])
				}
				v := res.verdict
				if v == nil {
					v = &abi.Verdict{
						Kind:   abi.VerdictAllow,
						By:     "localtools",
						Reason: abi.ReasonNone,
					}
				}
				if v.By == "vdso" {
					r.cfg.auditJournal.Emit(abi.Event{
						Kind:    abi.EvVDSOHit,
						Call:    call,
						Verdict: v,
						Result:  result,
					})
				} else if v.Kind == abi.VerdictDeny {
					r.cfg.auditJournal.Emit(abi.Event{
						Kind:    abi.EvDecide,
						Call:    call,
						Verdict: v,
						Result:  result,
					})
					r.cfg.auditJournal.Emit(abi.Event{
						Kind:    abi.EvDeny,
						Call:    call,
						Verdict: v,
						Result:  result,
					})
				} else {
					r.cfg.auditJournal.Emit(abi.Event{
						Kind:    abi.EvDecide,
						Call:    call,
						Verdict: v,
						Result:  result,
					})
				}
				if result != nil && result.Meta != nil {
					if result.Meta["admit"] == "quarantined" {
						r.cfg.auditJournal.Emit(abi.Event{
							Kind:    abi.EvQuarantine,
							Call:    call,
							Verdict: v,
							Result:  result,
						})
					} else if result.Meta["admit"] == "deny" {
						r.cfg.auditJournal.Emit(abi.Event{
							Kind:    abi.EvResultDeny,
							Call:    call,
							Verdict: v,
							Result:  result,
						})
					}
				}
			}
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
		if r.cfg.goalAnchor != nil {
			if isToolResultFailure(res.isErr, ev.Verdict, content) {
				r.cfg.goalAnchor.RecordRecoveryTurn()
				r.metrics.GoalAnchorRecoveryTurns = r.cfg.goalAnchor.RecoveryTurnCount
			}
		}
		// A refusal for a tool outside the catalog is bounded by the turn budget, not the
		// identical-failure guard: the refusal lists the catalog so the model can correct.
		catalogRefusal := res.verdict != nil && res.verdict.By == "tool-catalog"
		endRun := false
		if !catalogRefusal && recordRepeatedFailure(&r.repeatedFailures, tool, rawArgs, content) {
			if r.finish == nil {
				return fmt.Errorf("REPEATED_IDENTICAL_TOOL_FAILURE: tool %s failed three consecutive times", tool)
			}
			endRun = r.noteRepeatedFailureTrip(tool, content)
		}
		r.messages = append(r.messages, Message{Role: RoleTool, ToolCallID: tc.ID, Name: tool, Content: r.settleToolResultContent(content)})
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
			turnResults = append(turnResults, &abi.Result{
				Call:    &abi.ToolCall{Tool: tool},
				Payload: abi.Ref{Kind: abi.RefInline, Inline: []byte(content), Len: int64(len(content))},
				Status:  abi.StatusOK,
			})
		}
		if endRun {
			// Keep committing the rest of the batch: every tool_call id needs its tool
			// result before the synthesis request, or the provider rejects the history.
			repeatedEndRun = true
		}
		return nil
	}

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
				res := execOne(boundCall)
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
					// An interruption/budget freeze is scheduler control flow, not a
					// policy denial. Keep the audit decision non-authoritative while
					// the typed DROPPED trace and receipt carry the terminal reason.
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
				return commitOne(res)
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

	if len(allResults) > 0 {
		allDenied := true
		allFeedback := true
		allFailedOrDenied := true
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
			r.lastRefusalReceipt = &stopgate.BoundaryRefusalReceipt{
				Tool:        lastTool,
				Reason:      lastReason,
				Disposition: lastDisp,
				Verified:    true,
			}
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

		if allFailedOrDenied {
			if r.lastDeniedTool == lastTool && r.lastDeniedReason == lastReason && lastTool != "" {
				r.consecutiveSameIssue++
			} else {
				r.consecutiveSameIssue = 1
				r.lastDeniedTool = lastTool
				r.lastDeniedReason = lastReason
			}

			thresh := DefaultCircuitBreakerThreshold
			if r.cfg != nil {
				thresh = r.cfg.circuitBreakerThreshold
				if thresh <= 0 {
					thresh = DefaultCircuitBreakerThreshold
				}
			}

			// While the identical-failure redirect is outstanding for this same tool, the
			// breaker only guides: the guard's second trip is what ends the run (finish protocol).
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
				return true, nil
			} else if r.consecutiveSameIssue >= 2 {
				guidanceMsg := fmt.Sprintf("[CIRCUIT BREAKER GUIDANCE]: Tool %q repeatedly failed or was refused with reason %q (%d consecutive occurrences). Do NOT repeat identical arguments or apologize without changing course. Adapt your arguments, choose an alternative tool, or report why the task cannot proceed.", lastTool, lastReason, r.consecutiveSameIssue)
				r.messages = append(r.messages, Message{Role: RoleSystem, Content: guidanceMsg})
				sessionctl.RecordCircuitBreakerNext(r.cfg.trace, guidanceMsg, false)
			}
		} else {
			r.consecutiveSameIssue = 0
			r.lastDeniedTool = ""
			r.lastDeniedReason = ""
		}
	}

	r.cfg.emitProgress(ProgressEvent{Kind: ProgressTurnDone, Turn: turn + 1})
	r.speculation.disarm()
	if r.speculation != nil && len(asst.ToolCalls) > 0 {
		r.speculation.speculate(ctx, turn, asst.ToolCalls[len(asst.ToolCalls)-1].Function.Name, turnResults, r.metrics)
	}
	return false, nil
}

func (r *armRunner) finalizeFak() {
	if r.fak {
		finalizeFak(r.kernel, r.metrics)
	}
	if r.progressive != nil && r.metrics != nil {
		st := r.progressive.Stats()
		r.metrics.ProgressiveStats = &st
	}
}

func (r *armRunner) saveCheckpoint(turn int, status string) {
	if r.cfg == nil || !r.cfg.HasSessionCheckpoint() {
		return
	}
	dir := r.cfg.SessionCheckpointDir()
	cwd := ""
	if wd, err := os.Getwd(); err == nil {
		cwd = wd
	}
	createdAt := r.cfg.sessionCheckpointCreatedAt
	if createdAt.IsZero() {
		existing, err := LoadSessionCheckpoint(r.cfg.sessionCheckpointID, dir)
		if errors.Is(err, ErrUnsupportedSessionCheckpointVersion) {
			// A newer build owns this checkpoint; overwriting it would silently downgrade it.
			r.recordCheckpointSaveError(turn, err)
			return
		}
		if err == nil && !existing.CreatedAt.IsZero() {
			createdAt = existing.CreatedAt
		} else {
			createdAt = time.Now().UTC()
		}
		r.cfg.sessionCheckpointCreatedAt = createdAt
	}

	task := r.task
	if task == "" && r.cfg.goalAnchor != nil {
		task = r.cfg.goalAnchor.Objective
	}
	if task == "" {
		for _, m := range r.messages {
			if m.Role == RoleUser {
				task = m.Content
				break
			}
		}
	}

	currentTurn := turn + 1
	if r.cfg.sessionCheckpointInitialTurn > 0 {
		currentTurn += r.cfg.sessionCheckpointInitialTurn
	}

	cp := SessionCheckpoint{
		SessionID: r.cfg.sessionCheckpointID,
		CWD:       cwd,
		Task:      task,
		Model:     r.model,
		Provider:  r.cfg.provider,
		BaseURL:   r.cfg.baseURL,
		Messages:  append([]Message(nil), r.messages...),
		Turn:      currentTurn,
		CreatedAt: createdAt,
		UpdatedAt: time.Now().UTC(),
		Status:    status,
	}
	if err := SaveSessionCheckpoint(dir, cp); err != nil {
		r.recordCheckpointSaveError(turn, err)
	}
}

// recordCheckpointSaveError surfaces a checkpoint that was not saved without failing the
// turn: the checkpoint is a resume aid, not the turn's result, so the loop keeps its
// non-fatal posture. The failure is counted on the arm's witness and logged instead of
// dropped, and because SaveSessionCheckpoint publishes atomically the previous
// checkpoint on disk stays loadable, so a resume lands on the last good turn.
func (r *armRunner) recordCheckpointSaveError(turn int, err error) {
	if r.metrics != nil {
		r.metrics.CheckpointSaveErrors++
		r.metrics.CheckpointSaveError = err.Error()
	}
	log.Printf("fak agent: session checkpoint %q turn %d not saved: %v", r.cfg.sessionCheckpointID, turn+1, err)
}

// recordNativeGoEdit runs once in the serial result-consumption loop. Only the
// registered native engine's result contributes: denied proposals cannot dilute
// the conflict rate used to decide whether another editing tool is worthwhile.
func (m *ArmMetrics) recordNativeGoEdit(tool, rawArgs, content string, result *abi.Result, denied bool) {
	if denied || tool != codetools.ToolEdit || result == nil || result.Meta["engine"] != codetools.EngineEdit {
		return
	}
	var args codetools.EditArgs
	dec := json.NewDecoder(bytes.NewBufferString(rawArgs))
	dec.DisallowUnknownFields()
	if dec.Decode(&args) != nil || args.Validate() != nil || !strings.HasSuffix(args.FilePath, ".go") {
		return
	}
	var extra any
	if dec.Decode(&extra) != io.EOF {
		return
	}
	m.GoEditCalls++
	var refusal struct {
		Error struct {
			Code string `json:"code"`
		} `json:"error"`
	}
	if result.Status == abi.StatusError && json.Unmarshal([]byte(content), &refusal) == nil && refusal.Error.Code == codetools.CodeEditConflict {
		m.GoEditConflicts++
	}
	lines := strings.Split(args.OldString, "\n")
	if !strings.HasPrefix(lines[0], "func ") && !strings.HasPrefix(lines[0], "type ") {
		return
	}
	for i := len(lines) - 1; i >= 0; i-- {
		line := strings.TrimSuffix(lines[i], "\r")
		if strings.TrimSpace(line) == "" {
			continue
		}
		if line == "}" {
			m.GoWholeDeclRewrites++
		}
		return
	}
}

// ---- measured continuation intent (fak#13387) ----

const (
	continuationMaxTools   = 64    // bound on distinct tool identities remembered per run
	continuationMinWaitMS  = 1     // published ArrivingInMillis lower bound
	continuationMaxWaitMS  = 30000 // published ArrivingInMillis upper bound
	continuationMaxReceipt = 1     // a request with more receipts has an ambiguous owner
)

// continuationLifecycle is the retention seam of *radixkv.ScopedTree: the only
// authority that can activate or release a dormant native continuation handle.
type continuationLifecycle interface {
	ActivateContinuation(*radixkv.ContinuationHandle) error
	ReleaseContinuation(*radixkv.ContinuationHandle) error
}

type continuationTreeKey struct{}

// WithNativeContinuationTree binds the scoped tree that minted a request's
// native continuation handles to ctx. Without it the runner never observes
// admissions and publishes no continuation hint.
func WithNativeContinuationTree(ctx context.Context, tree continuationLifecycle) context.Context {
	if tree == nil {
		return ctx
	}
	return context.WithValue(ctx, continuationTreeKey{}, tree)
}

func continuationTreeFromContext(ctx context.Context) continuationLifecycle {
	tree, _ := ctx.Value(continuationTreeKey{}).(continuationLifecycle)
	return tree
}

// continuationHints is the bounded per-run join of measured tool waits (by tool
// name; arguments are never kept) and the latest witnessed native admission.
type continuationHints struct {
	mu      sync.Mutex
	waits   map[string]time.Duration
	receipt *NativeContinuationReceipt
}

// continuationWaitMeasurable reports whether one executed call is a successful,
// really-run tool whose monotonic duration is a wait measurement. Speculative
// commits and dedupe answers did not wait, and failures/denials are excluded.
func continuationWaitMeasurable(isErr bool, verdict *abi.Verdict, ev traceEvent, content string) bool {
	if isErr || isToolResultFailure(isErr, ev.Verdict, content) {
		return false
	}
	if verdict != nil && verdict.Kind != abi.VerdictAllow {
		return false
	}
	return ev.By != "streaming-fsm-speculative" && ev.By != "fak-dedupe"
}

func (c *continuationHints) recordWait(tool string, d time.Duration) {
	if tool == "" {
		return
	}
	if d <= 0 {
		d = time.Nanosecond // a successful call took at least one clock tick
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if _, known := c.waits[tool]; !known && len(c.waits) >= continuationMaxTools {
		return
	}
	if c.waits == nil {
		c.waits = make(map[string]time.Duration)
	}
	c.waits[tool] = d
}

// waitMillis is the clamped last measured wait for tool; false on first use.
func (c *continuationHints) waitMillis(tool string) (int64, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	d, ok := c.waits[tool]
	if !ok {
		return 0, false
	}
	ms := (d + time.Millisecond - 1).Milliseconds()
	return min(max(ms, continuationMinWaitMS), continuationMaxWaitMS), true
}

func (c *continuationHints) setReceipt(r *NativeContinuationReceipt) {
	c.mu.Lock()
	c.receipt = r
	c.mu.Unlock()
}

func (c *continuationHints) takeReceipt() *NativeContinuationReceipt {
	c.mu.Lock()
	defer c.mu.Unlock()
	r := c.receipt
	c.receipt = nil
	return r
}

// completeObservingContinuation runs one model request. A resumed request first
// clears any prior receipt; when ctx carries a scoped owner and a continuation
// tree it installs the #13386 observer, and keeps the receipt only when exactly
// one same-owner admission was witnessed and the request succeeded.
func (r *armRunner) completeObservingContinuation(ctx context.Context, planned []Message, sink StreamSink, opts []SampleOpt) (*Completion, error) {
	r.cont.setReceipt(nil)
	owner, scoped := prefixCacheIdentityFromContext(ctx)
	if !scoped || continuationTreeFromContext(ctx) == nil {
		return r.complete(ctx, planned, r.activeTools(), sink, opts...)
	}
	var mu sync.Mutex
	var seen []NativeContinuationReceipt
	obsCtx := WithNativeContinuationObserver(ctx, func(rc NativeContinuationReceipt) {
		mu.Lock()
		seen = append(seen, rc)
		mu.Unlock()
	})
	comp, err := r.complete(obsCtx, planned, r.activeTools(), sink, opts...)
	mu.Lock()
	defer mu.Unlock()
	if err == nil && ctx.Err() == nil && len(seen) == continuationMaxReceipt &&
		seen[0].Handle != nil && seen[0].Opaque != "" && seen[0].Owner == owner {
		rc := seen[0]
		r.cont.setReceipt(&rc)
	}
	return comp, err
}

// publishContinuation joins the measured wait and the admitted continuation
// identity into the turn's advisory intent for a single repeated tool, activates
// the dormant handle immediately before dispatch, and returns the cleanup that
// withdraws the hints and releases the handle on every exit. Anything short of
// both pieces of evidence, or a failed activation, publishes nothing.
func (r *armRunner) publishContinuation(ctx context.Context, ti *toolIntent, calls []ToolCall) func() {
	noop := func() {}
	rc := r.cont.takeReceipt()
	tree := continuationTreeFromContext(ctx)
	if ti == nil || tree == nil || rc == nil || len(calls) != 1 || ctx.Err() != nil {
		return noop
	}
	if owner, scoped := prefixCacheIdentityFromContext(ctx); !scoped || owner != rc.Owner {
		return noop
	}
	ms, measured := r.cont.waitMillis(calls[0].Function.Name)
	if !measured {
		return noop
	}
	if err := tree.ActivateContinuation(rc.Handle); err != nil {
		return noop // advisory: the tool runs exactly as before
	}
	hint := session.TurnIntent{Prefix: rc.Opaque, ArrivingInMillis: ms}
	owned := ti.swap(func(in *session.TurnIntent) bool {
		if in.Prefix != "" || in.ArrivingInMillis > 0 {
			return false
		}
		in.Prefix, in.ArrivingInMillis = hint.Prefix, hint.ArrivingInMillis
		return true
	})
	return func() {
		if owned {
			ti.swap(func(in *session.TurnIntent) bool {
				if in.Prefix != hint.Prefix || in.ArrivingInMillis != hint.ArrivingInMillis {
					return false
				}
				in.Prefix, in.ArrivingInMillis = "", 0
				return true
			})
		}
		_ = tree.ReleaseContinuation(rc.Handle)
	}
}
