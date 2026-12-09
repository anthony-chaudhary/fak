package enginekit

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"sync"
	"time"
)

// TurnRequest describes one inference turn submitted to a Runner.
type TurnRequest struct {
	SessionID string            `json:"session_id"`
	TenantID  string            `json:"tenant_id"`
	Prompt    string            `json:"prompt"`
	MaxTokens int               `json:"max_tokens"`
	Metadata  map[string]string `json:"metadata,omitempty"`
}

// CyberDecision is the adjudication outcome for a turn.
type CyberDecision struct {
	Allowed     bool   `json:"allowed"`
	Reason      string `json:"reason"`
	Quarantined bool   `json:"quarantined"`
}

// ScheduleDecision is the admission and batching decision for a turn.
type ScheduleDecision struct {
	Admitted  bool   `json:"admitted"`
	BatchSize int    `json:"batch_size"`
	Reason    string `json:"reason"`
}

// DecodeResult captures the output and telemetry of a decode step.
type DecodeResult struct {
	Tokens        int     `json:"tokens"`
	PromptTokens  int     `json:"prompt_tokens,omitempty"`
	ForcedTokens  int     `json:"forced_tokens"`
	Text          string  `json:"text"`
	TauMsPerTok   float64 `json:"tau_ms_per_tok"`
	FSpecMsPerTok float64 `json:"f_spec_ms_per_tok"`
	TTFTMs        float64 `json:"ttft_ms"`
	KVPressure    float64 `json:"kv_pressure"`
	KVHitRate     float64 `json:"kv_hit_rate,omitempty"`
	VRAMBytes     int64   `json:"vram_bytes,omitempty"`
}

// StreamChunk represents one streamed decode token or delta.
type StreamChunk struct {
	Text         string  `json:"text"`
	TokenID      int     `json:"token_id,omitempty"`
	Done         bool    `json:"done,omitempty"`
	FinishReason string  `json:"finish_reason,omitempty"`
	KVHitRate    float64 `json:"kv_hit_rate,omitempty"`
}

// TurnReceipt records the complete witnessed execution of a turn.
type TurnReceipt struct {
	EngineID      string           `json:"engine_id"`
	SpecDigest    string           `json:"spec_digest"`
	Generation    int              `json:"generation,omitempty"`
	SessionID     string           `json:"session_id"`
	TenantID      string           `json:"tenant_id"`
	Cyber         CyberDecision    `json:"cyber"`
	Schedule      ScheduleDecision `json:"schedule"`
	Decode        DecodeResult     `json:"decode"`
	Control       ControlAction    `json:"control"`
	Signed        bool             `json:"signed"`
	ReceiptDigest string           `json:"receipt_digest,omitempty"`
}

// SelfcheckReport summarizes an offline Runner.Selfcheck run.
type SelfcheckReport struct {
	ContractVersion string      `json:"contract_version"`
	EngineID        string      `json:"engine_id"`
	SpecDigest      string      `json:"spec_digest"`
	EvidenceClass   string      `json:"evidence_class,omitempty"`
	Passed          bool        `json:"passed"`
	Events          int         `json:"events"`
	Receipt         TurnReceipt `json:"receipt"`
}

// SemanticEvent is one NDJSON event emitted during Runner.Selfcheck.
type SemanticEvent struct {
	Seq        int    `json:"seq"`
	Type       string `json:"type"`
	EngineID   string `json:"engine_id"`
	SpecDigest string `json:"spec_digest"`
	Timestamp  string `json:"timestamp"`
	Payload    any    `json:"payload,omitempty"`
}

// Hooks customizes the 4 runtime stages of a Runner. Nil hooks use deterministic offline defaults.
type Hooks struct {
	AdmitCyber   func(context.Context, EngineSpec, TurnRequest) (CyberDecision, error)
	Schedule     func(context.Context, EngineSpec, TurnRequest, ControlState) (ScheduleDecision, error)
	DecodeStep   func(context.Context, EngineSpec, TurnRequest, ScheduleDecision, ControlState) (DecodeResult, error)
	DecodeStream func(context.Context, EngineSpec, TurnRequest, ScheduleDecision, ControlState, func(StreamChunk) error) (DecodeResult, error)
	ControlTick  func(context.Context, EngineSpec, SensorReading, ControlState) (ControlAction, error)
	CountTokens  func(string) int
	BillingSink  BillingSink
}

type slotRollbackEntry struct {
	generation int
	fn         func() error
}

type runnerSnapshot struct {
	generation    int
	engine        Engine
	hooks         Hooks
	components    []ComponentState
	slotRollbacks map[string]slotRollbackEntry
	loadedClose   func() error
}

// Runner executes turns and offline selfchecks against an immutable Engine.
type Runner struct {
	engine         Engine
	hooks          Hooks
	mu             sync.Mutex
	reloadMu       sync.Mutex
	state          ControlState
	step           int
	generation     int
	loaders        map[EnginePlane]ComponentLoader
	components     []ComponentState
	history        []HotReloadReceipt
	snapshots      []runnerSnapshot
	baselineCache  map[string]cachedBaselineProbe
	metrics        runnerMetrics
	metering       runnerMetering
	activePolicy   ExternalPolicy
	policyHistory  []ExternalPolicy
	stateHistory   []ControlState
	lastKVPressure float64
	sampleSeq      int
	totalTurns     int
	admittedTurns  int
	deniedTurns    int
	rejectedTurns  int
	totalTokens    int
	samples        []TurnSample
}

// NewRunner constructs a Runner for engine with optional lifecycle hooks.
func NewRunner(engine Engine, hooks Hooks) *Runner {
	spec := engine.Spec()
	initial := ControlState{
		BatchSize:      1,
		DraftDepth:     0,
		KVTier:         "fp16",
		MaxConcurrency: 1,
	}
	if spec.Cybernetics.Guardrails.Enabled {
		g := spec.Cybernetics.Guardrails
		if g.MinBatchSize > 0 {
			initial.BatchSize = g.MinBatchSize
		}
		if g.MinDraftDepth > 0 {
			initial.DraftDepth = g.MinDraftDepth
		}
		if g.MinConcurrency > 0 {
			initial.MaxConcurrency = g.MinConcurrency
		}
		if len(g.AllowedKVTIers) > 0 {
			initial.KVTier = g.AllowedKVTIers[0]
		}
	}
	now := time.Now().UTC().Format(time.RFC3339Nano)
	compStates := make([]ComponentState, len(spec.Components))
	for i, c := range spec.Components {
		compStates[i] = ComponentState{
			Component:      c,
			Generation:     1,
			ArtifactDigest: c.Provenance.Digest,
			UpdatedAt:      now,
		}
	}
	snap := runnerSnapshot{
		generation: 1,
		engine:     engine,
		hooks:      hooks,
		components: cloneComponentStates(compStates),
	}
	return &Runner{
		engine:     engine,
		hooks:      hooks,
		state:      initial,
		generation: 1,
		loaders:    make(map[EnginePlane]ComponentLoader),
		components: compStates,
		snapshots:  []runnerSnapshot{snap},
		metering:   newRunnerMetering(spec, hooks.BillingSink),
	}
}

func (r *Runner) Engine() Engine {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.engine
}

func (r *Runner) Generation() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.generation
}

func (r *Runner) State() ControlState {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.state
}

// ExecuteTurn runs one turn through cyber admission, scheduling, decoding, and cybernetics control.
func (r *Runner) ExecuteTurn(ctx context.Context, req TurnRequest) (TurnReceipt, error) {
	receipt, _, err := r.executeTurn(ctx, req, nil, nil)
	return receipt, err
}

// ExecuteStream runs one turn and streams decode chunks to onChunk before returning the TurnReceipt.
func (r *Runner) ExecuteStream(ctx context.Context, req TurnRequest, onChunk func(StreamChunk) error) (TurnReceipt, error) {
	if onChunk == nil {
		onChunk = func(StreamChunk) error { return nil }
	}
	receipt, _, err := r.executeTurn(ctx, req, nil, onChunk)
	return receipt, err
}

// Selfcheck runs a deterministic offline turn and emits NDJSON semantic events to w.
func (r *Runner) Selfcheck(ctx context.Context, w io.Writer) (SelfcheckReport, error) {
	eng := r.Engine()
	spec := eng.Spec()
	req := TurnRequest{
		SessionID: "selfcheck-session",
		TenantID:  "selfcheck-tenant",
		Prompt:    "selfcheck",
		MaxTokens: 16,
	}
	var events []SemanticEvent
	emit := func(eventType string, payload any) {
		ev := SemanticEvent{
			Seq:        len(events) + 1,
			Type:       eventType,
			EngineID:   spec.ID,
			SpecDigest: eng.SpecDigest(),
			Timestamp:  time.Now().UTC().Format(time.RFC3339Nano),
			Payload:    payload,
		}
		events = append(events, ev)
	}

	emit("engine.locked", map[string]string{
		"contract_version": spec.ContractVersion,
		"hardware":         spec.Hardware.Backend,
		"model":            spec.Model.ID,
	})

	receipt, err := func() (TurnReceipt, error) {
		rec, _, err := r.executeTurn(ctx, req, emit, nil)
		return rec, err
	}()
	if err != nil {
		return SelfcheckReport{}, err
	}

	emit("engine.receipt", receipt)

	if w != nil {
		enc := json.NewEncoder(w)
		for _, ev := range events {
			if err := enc.Encode(ev); err != nil {
				return SelfcheckReport{}, fmt.Errorf("encode semantic event %s: %w", ev.Type, err)
			}
		}
	}

	return SelfcheckReport{
		ContractVersion: ContractVersion,
		EngineID:        spec.ID,
		SpecDigest:      receipt.SpecDigest,
		EvidenceClass:   "sw_verified",
		Passed:          true,
		Events:          len(events),
		Receipt:         receipt,
	}, nil
}

func (r *Runner) executeTurn(ctx context.Context, req TurnRequest, emit func(string, any), onChunk func(StreamChunk) error) (TurnReceipt, ControlState, error) {
	if err := ctx.Err(); err != nil {
		return TurnReceipt{}, ControlState{}, err
	}

	r.metrics.begin()
	defer r.metrics.end()

	r.mu.Lock()
	eng := r.engine
	hooks := r.hooks
	gen := r.generation
	state := r.state
	step := r.step + 1
	policy := cloneExternalPolicy(r.activePolicy)
	lastKV := r.lastKVPressure
	r.mu.Unlock()

	if req.Metadata != nil || len(policy.CustomParams) > 0 {
		req.Metadata = cloneStringMap(req.Metadata)
	}
	for k, v := range policy.CustomParams {
		if req.Metadata == nil {
			req.Metadata = make(map[string]string, len(policy.CustomParams))
		}
		req.Metadata["rsi."+k] = v
	}
	if rule, matched := matchWorkloadRule(policy, req); matched {
		if rule.ShedOnKVPressure > 0 && lastKV >= rule.ShedOnKVPressure {
			r.recordTurnSample(req, DecodeResult{}, true, false, policy.PolicyDigest)
			return TurnReceipt{}, state, &Error{
				Code: CodeConflict,
				Op:   "rsi.shed",
				Err:  fmt.Errorf("workload %q shed at kv_pressure %.2f >= %.2f", classifyWorkload(req), lastKV, rule.ShedOnKVPressure),
			}
		}
		if rule.PrefixPin {
			if req.Metadata == nil {
				req.Metadata = make(map[string]string, 1)
			}
			req.Metadata["rsi.prefix_pin"] = "true"
		}
		if rule.MaxTokensCap > 0 && (req.MaxTokens <= 0 || req.MaxTokens > rule.MaxTokensCap) {
			req.MaxTokens = rule.MaxTokensCap
		}
		if rule.DraftDepth != nil {
			state.DraftDepth = *rule.DraftDepth
		}
	}

	receipt, nextState, err := runTurnWithStreaming(ctx, eng, hooks, state, step, gen, req, emit, onChunk, &r.metrics, &r.metering)
	if err != nil {
		var kerr *Error
		if errors.As(err, &kerr) {
			switch kerr.Op {
			case "cyber.admit":
				r.recordTurnSample(req, DecodeResult{}, false, false, policy.PolicyDigest)
			case "scheduler.admit":
				r.recordTurnSample(req, DecodeResult{}, true, false, policy.PolicyDigest)
			}
		}
		return TurnReceipt{}, state, err
	}

	r.recordTurnSample(req, receipt.Decode, receipt.Cyber.Allowed, receipt.Schedule.Admitted, policy.PolicyDigest)

	r.mu.Lock()
	if r.generation == gen {
		r.state = nextState
		r.step = step
	}
	r.mu.Unlock()

	return receipt, nextState, nil
}

func runTurnWithSnapshot(
	ctx context.Context,
	eng Engine,
	hooks Hooks,
	state ControlState,
	step int,
	gen int,
	req TurnRequest,
	emit func(string, any),
) (TurnReceipt, ControlState, error) {
	return runTurnWithStreaming(ctx, eng, hooks, state, step, gen, req, emit, nil, nil, nil)
}

func runTurnWithStreaming(
	ctx context.Context,
	eng Engine,
	hooks Hooks,
	state ControlState,
	step int,
	gen int,
	req TurnRequest,
	emit func(string, any),
	onChunk func(StreamChunk) error,
	metrics *runnerMetrics,
	metering *runnerMetering,
) (TurnReceipt, ControlState, error) {
	if err := ctx.Err(); err != nil {
		return TurnReceipt{}, ControlState{}, err
	}

	spec := eng.Spec()

	cyberFn := hooks.AdmitCyber
	if cyberFn == nil {
		cyberFn = defaultAdmitCyber
	}
	cyber, err := cyberFn(ctx, spec, req)
	if err != nil {
		return TurnReceipt{}, state, err
	}
	if !cyber.Allowed {
		reason := cyber.Reason
		if reason == "" {
			reason = "denied by cyber admission"
		}
		return TurnReceipt{}, state, &Error{
			Code: CodePolicyViolation,
			Op:   "cyber.admit",
			Err:  errors.New(reason),
		}
	}
	if emit != nil {
		emit("cyber.admitted", cyber)
	}

	schedFn := hooks.Schedule
	if schedFn == nil {
		schedFn = defaultSchedule
	}
	sched, err := schedFn(ctx, spec, req, state)
	if err != nil {
		return TurnReceipt{}, state, err
	}
	if !sched.Admitted {
		reason := sched.Reason
		if reason == "" {
			reason = "rejected by scheduler"
		}
		return TurnReceipt{}, state, &Error{
			Code: CodeConflict,
			Op:   "scheduler.admit",
			Err:  errors.New(reason),
		}
	}
	if emit != nil {
		emit("scheduler.admitted", sched)
	}

	decodeStart := time.Now()
	var (
		dec            DecodeResult
		lastChunkKVHit float64
	)
	if onChunk != nil {
		wrappedChunk := func(ch StreamChunk) error {
			if ch.KVHitRate > 0 {
				lastChunkKVHit = ch.KVHitRate
			}
			return onChunk(ch)
		}
		if hooks.DecodeStream != nil {
			dec, err = hooks.DecodeStream(ctx, spec, req, sched, state, wrappedChunk)
		} else {
			decodeFn := hooks.DecodeStep
			if decodeFn == nil {
				decodeFn = defaultDecodeStep
			}
			dec, err = decodeFn(ctx, spec, req, sched, state)
			if err == nil {
				if cbErr := wrappedChunk(StreamChunk{
					Text:         dec.Text,
					Done:         true,
					FinishReason: "stop",
					KVHitRate:    dec.KVHitRate,
				}); cbErr != nil {
					err = cbErr
				}
			}
		}
	} else {
		decodeFn := hooks.DecodeStep
		if decodeFn == nil {
			decodeFn = defaultDecodeStep
		}
		dec, err = decodeFn(ctx, spec, req, sched, state)
	}
	if err != nil {
		return TurnReceipt{}, state, err
	}
	decodeElapsed := time.Since(decodeStart)
	if dec.KVHitRate == 0 && lastChunkKVHit > 0 {
		dec.KVHitRate = lastChunkKVHit
	}
	if dec.PromptTokens == 0 && hooks.CountTokens != nil {
		dec.PromptTokens = hooks.CountTokens(req.Prompt)
	}
	if metrics != nil {
		metrics.record(dec, decodeElapsed)
	}
	if metering != nil {
		prefillMs, decodeMs, hostRate := metering.recordTurn(dec, decodeElapsed)
		if sink := metering.billingSink(); sink != nil {
			totalTok := dec.PromptTokens + dec.Tokens
			turnActiveHours := (prefillMs + decodeMs) / (1000.0 * 3600.0)
			turnCost := turnActiveHours * hostRate
			for _, c := range spec.Components {
				_, _, cCost := componentUnitsAndCost(c, 1, int64(totalTok), turnActiveHours, turnActiveHours)
				turnCost += cCost
			}
			_ = sink.RecordUsage(ctx, UsageEvent{
				EngineID:         spec.ID,
				SpecDigest:       eng.SpecDigest(),
				Generation:       gen,
				SessionID:        req.SessionID,
				TenantID:         req.TenantID,
				PromptTokens:     dec.PromptTokens,
				CompletionTokens: dec.Tokens,
				TotalTokens:      totalTok,
				PrefillMs:        prefillMs,
				DecodeMs:         decodeMs,
				CostUSD:          turnCost,
				Allowed:          cyber.Allowed,
				Admitted:         sched.Admitted,
				Timestamp:        time.Now().UTC(),
			})
		}
	}
	if emit != nil {
		emit("decode.step", dec)
	}

	sensor := SensorReading{
		TauMsPerTok:   dec.TauMsPerTok,
		FSpecMsPerTok: dec.FSpecMsPerTok,
		TTFTMs:        dec.TTFTMs,
		KVPressure:    dec.KVPressure,
		QueueDepth:    1,
		Step:          step,
	}

	ctrlFn := hooks.ControlTick
	if ctrlFn == nil {
		ctrlFn = defaultControlTick
	}
	action, err := ctrlFn(ctx, spec, sensor, state)
	if err != nil {
		return TurnReceipt{}, state, err
	}
	action = ClampAction(action, spec.Cybernetics.Guardrails)

	nextState := ControlState{
		BatchSize:      action.BatchSize,
		DraftDepth:     action.DraftDepth,
		KVTier:         action.KVTier,
		MaxConcurrency: action.MaxConcurrency,
	}

	if emit != nil {
		emit("cybernetics.tick", action)
	}

	receipt := TurnReceipt{
		EngineID:   spec.ID,
		SpecDigest: eng.SpecDigest(),
		Generation: gen,
		SessionID:  req.SessionID,
		TenantID:   req.TenantID,
		Cyber:      cyber,
		Schedule:   sched,
		Decode:     dec,
		Control:    action,
		Signed:     spec.Cyber.SignedReceipts,
	}
	if spec.Cyber.SignedReceipts {
		raw, err := json.Marshal(receipt)
		if err != nil {
			return TurnReceipt{}, nextState, fmt.Errorf("marshal receipt: %w", err)
		}
		sum := sha256.Sum256(raw)
		receipt.ReceiptDigest = "sha256:" + hex.EncodeToString(sum[:])
	}

	return receipt, nextState, nil
}

func defaultAdmitCyber(_ context.Context, spec EngineSpec, req TurnRequest) (CyberDecision, error) {
	if spec.Cyber.TenantIsolation && req.TenantID == "" {
		return CyberDecision{
			Allowed: false,
			Reason:  "tenant_id required when tenant_isolation is enabled",
		}, nil
	}
	return CyberDecision{
		Allowed:     true,
		Reason:      string(spec.Cyber.Posture),
		Quarantined: false,
	}, nil
}

func defaultSchedule(_ context.Context, _ EngineSpec, _ TurnRequest, state ControlState) (ScheduleDecision, error) {
	bs := state.BatchSize
	if bs <= 0 {
		bs = 1
	}
	return ScheduleDecision{
		Admitted:  true,
		BatchSize: bs,
		Reason:    "offline-default",
	}, nil
}

func defaultDecodeStep(_ context.Context, spec EngineSpec, req TurnRequest, _ ScheduleDecision, _ ControlState) (DecodeResult, error) {
	tokens := req.MaxTokens
	if tokens <= 0 {
		tokens = 1
	}
	return DecodeResult{
		Tokens:        tokens,
		ForcedTokens:  0,
		Text:          fmt.Sprintf("[offline:%s:%s]", spec.ID, spec.Model.ID),
		TauMsPerTok:   10.0,
		FSpecMsPerTok: 8.0,
		TTFTMs:        25.0,
		KVPressure:    0.15,
	}, nil
}

func defaultControlTick(_ context.Context, _ EngineSpec, _ SensorReading, state ControlState) (ControlAction, error) {
	return ControlAction{
		BatchSize:      state.BatchSize,
		DraftDepth:     state.DraftDepth,
		KVTier:         state.KVTier,
		MaxConcurrency: state.MaxConcurrency,
		Reason:         "steady",
	}, nil
}
