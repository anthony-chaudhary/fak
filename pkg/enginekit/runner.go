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
}

// Runner executes turns and offline selfchecks against an immutable Engine.
type Runner struct {
	engine  Engine
	hooks   Hooks
	mu      sync.Mutex
	state   ControlState
	step    int
	metrics runnerMetrics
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
	return &Runner{
		engine: engine,
		hooks:  hooks,
		state:  initial,
	}
}

func (r *Runner) Engine() Engine {
	return r.engine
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
	spec := r.engine.Spec()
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
			SpecDigest: r.engine.SpecDigest(),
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
		SpecDigest:      r.engine.SpecDigest(),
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

	spec := r.engine.Spec()

	r.mu.Lock()
	state := r.state
	step := r.step + 1
	r.mu.Unlock()

	cyberFn := r.hooks.AdmitCyber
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

	schedFn := r.hooks.Schedule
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
		if r.hooks.DecodeStream != nil {
			dec, err = r.hooks.DecodeStream(ctx, spec, req, sched, state, wrappedChunk)
		} else {
			decodeFn := r.hooks.DecodeStep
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
		decodeFn := r.hooks.DecodeStep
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
	if dec.PromptTokens == 0 && r.hooks.CountTokens != nil {
		dec.PromptTokens = r.hooks.CountTokens(req.Prompt)
	}
	r.metrics.record(dec, decodeElapsed)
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

	ctrlFn := r.hooks.ControlTick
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

	r.mu.Lock()
	r.state = nextState
	r.step = step
	r.mu.Unlock()

	if emit != nil {
		emit("cybernetics.tick", action)
	}

	receipt := TurnReceipt{
		EngineID:   spec.ID,
		SpecDigest: r.engine.SpecDigest(),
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
