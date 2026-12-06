package runtime

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/ggufload"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/modelengine"
	"github.com/anthony-chaudhary/fak/internal/tokenizer"
	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

// Config configures an in-process Runtime instance.
type Config struct {
	Backend       Backend
	ModelPath     string
	GGUFPath      string
	ContextWindow int
	MaxBatchSize  int
	KVBudgetMB    int
}

// Runtime binds fak's in-process model engine to enginekit.Hooks.
type Runtime struct {
	cfg            Config
	backend        Backend
	computeBackend compute.Backend
	eng            *modelengine.Engine
	mdl            *model.Model
	tok            modelengine.NLTokenizer
	dev            deviceState
	synthetic      bool
	closed         atomic.Bool
}

// Open initializes an in-process Runtime for the configured backend and model.
func Open(ctx context.Context, cfg Config) (*Runtime, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	resolved, cb, err := resolveBackend(cfg.Backend)
	if err != nil {
		return nil, err
	}
	eng := modelengine.New()
	synthetic := true
	var (
		mdl *model.Model
		tok modelengine.NLTokenizer
	)
	setTok := func(t *tokenizer.Tokenizer) {
		eng.SetTokenizer(t)
		tok = t
	}

	switch {
	case cfg.GGUFPath != "":
		m, err := ggufload.LoadModel(cfg.GGUFPath)
		if err != nil {
			return nil, fmt.Errorf("enginekit/runtime: load gguf %q: %w", cfg.GGUFPath, err)
		}
		if tok, ok := loadGGUFTokenizer(cfg.GGUFPath); ok {
			setTok(tok)
		} else if cfg.ModelPath != "" {
			if tok, ok := loadDirTokenizer(cfg.ModelPath); ok {
				setTok(tok)
			}
		}
		eng.Preload(m)
		mdl = m
		synthetic = false
	case cfg.ModelPath != "":
		if strings.HasSuffix(strings.ToLower(cfg.ModelPath), ".gguf") {
			m, err := ggufload.LoadModel(cfg.ModelPath)
			if err != nil {
				return nil, fmt.Errorf("enginekit/runtime: load gguf %q: %w", cfg.ModelPath, err)
			}
			if tok, ok := loadGGUFTokenizer(cfg.ModelPath); ok {
				setTok(tok)
			}
			eng.Preload(m)
			mdl = m
		} else {
			m, err := model.Load(cfg.ModelPath)
			if err != nil {
				return nil, fmt.Errorf("enginekit/runtime: load model %q: %w", cfg.ModelPath, err)
			}
			if tok, ok := loadDirTokenizer(cfg.ModelPath); ok {
				setTok(tok)
			}
			eng.Preload(m)
			mdl = m
		}
		synthetic = false
	}

	if cfg.MaxBatchSize > 0 {
		eng.SetMaxRunning(cfg.MaxBatchSize)
	}
	registerComputeKernelSlots()

	return &Runtime{
		cfg:            cfg,
		backend:        resolved,
		computeBackend: cb,
		eng:            eng,
		mdl:            mdl,
		tok:            tok,
		synthetic:      synthetic,
	}, nil
}

// Backend returns the resolved execution backend.
func (r *Runtime) Backend() Backend {
	if r == nil {
		return ""
	}
	return r.backend
}

// IsSynthetic reports whether the runtime is backed by the deterministic synthetic checkpoint.
func (r *Runtime) IsSynthetic() bool {
	if r == nil {
		return false
	}
	return r.synthetic
}

// Close marks the runtime closed and rejects subsequent decode calls.
func (r *Runtime) Close() error {
	if r == nil {
		return nil
	}
	r.closed.Store(true)
	return nil
}

// Hooks returns enginekit.Hooks backed by the in-process model engine.
func (r *Runtime) Hooks() enginekit.Hooks {
	return enginekit.Hooks{
		Schedule:   r.schedule,
		DecodeStep: r.decodeStep,
	}
}

func (r *Runtime) schedule(_ context.Context, _ enginekit.EngineSpec, _ enginekit.TurnRequest, state enginekit.ControlState) (enginekit.ScheduleDecision, error) {
	if r == nil || r.closed.Load() {
		return enginekit.ScheduleDecision{Admitted: false, Reason: "runtime closed"}, nil
	}
	batchSize := state.BatchSize
	if batchSize <= 0 {
		batchSize = 1
	}
	if r.cfg.MaxBatchSize > 0 && batchSize > r.cfg.MaxBatchSize {
		batchSize = r.cfg.MaxBatchSize
	}
	return enginekit.ScheduleDecision{
		Admitted:  true,
		BatchSize: batchSize,
		Reason:    fmt.Sprintf("in-process:%s", r.backend),
	}, nil
}

func (r *Runtime) decodeStep(ctx context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
	if r == nil || r.closed.Load() {
		return enginekit.DecodeResult{}, errors.New("enginekit/runtime: runtime is closed")
	}
	if err := ctx.Err(); err != nil {
		return enginekit.DecodeResult{}, err
	}
	if r.deviceDecodeEnabled() {
		return r.decodeDevice(ctx, req)
	}
	promptBytes := []byte(req.Prompt)
	call := &abi.ToolCall{
		Tool: "chat",
		Args: abi.Ref{Kind: abi.RefInline, Inline: promptBytes, Len: int64(len(promptBytes))},
	}
	start := time.Now()
	res, err := r.eng.Complete(ctx, call)
	if err != nil {
		return enginekit.DecodeResult{}, err
	}
	if res == nil {
		return enginekit.DecodeResult{}, errors.New("enginekit/runtime: nil completion result")
	}
	var payload struct {
		Tokens []int  `json:"generated_tokens"`
		Text   string `json:"generated_text"`
	}
	if len(res.Payload.Inline) > 0 {
		if err := json.Unmarshal(res.Payload.Inline, &payload); err != nil {
			return enginekit.DecodeResult{}, fmt.Errorf("enginekit/runtime: decode payload: %w", err)
		}
	}
	text := payload.Text
	if text == "" && len(payload.Tokens) > 0 {
		text = formatTokenIDs(payload.Tokens)
	}
	elapsedMs := float64(time.Since(start).Microseconds()) / 1000.0
	tokCount := len(payload.Tokens)
	tau := elapsedMs
	if tokCount > 0 {
		tau = elapsedMs / float64(tokCount)
	}
	return enginekit.DecodeResult{
		Tokens:      tokCount,
		Text:        text,
		TauMsPerTok: tau,
		TTFTMs:      elapsedMs,
	}, nil
}

func formatTokenIDs(ids []int) string {
	parts := make([]string, len(ids))
	for i, id := range ids {
		parts[i] = strconv.Itoa(id)
	}
	return "tokens:[" + strings.Join(parts, ",") + "]"
}

func loadGGUFTokenizer(path string) (*tokenizer.Tokenizer, bool) {
	f, err := ggufload.Open(path)
	if err != nil {
		return nil, false
	}
	gt, ok := f.GGMLTokenizer()
	if !ok {
		return nil, false
	}
	tok, err := tokenizer.FromGGML(gt.Tokens, gt.Merges, gt.TokenTypes, gt.Pre)
	if err != nil {
		return nil, false
	}
	return tok, true
}

func loadDirTokenizer(dir string) (*tokenizer.Tokenizer, bool) {
	p := filepath.Join(dir, "tokenizer.json")
	if _, err := os.Stat(p); err != nil {
		return nil, false
	}
	tok, err := tokenizer.LoadJSON(p)
	if err != nil {
		return nil, false
	}
	return tok, true
}
