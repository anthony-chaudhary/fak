package model

import (
	"context"
	"errors"
	"fmt"
	"io"
	"time"

	"github.com/anthony-chaudhary/fak/internal/cohortbatch"
)

// ErrCohortMemoryBudget is returned when a cohort's combined KV position
// reservation exceeds CohortEngineConfig.MaxCohortTokens before any row starts,
// allowing cohortbatch.Engine to split or halve down to scalar.
var ErrCohortMemoryBudget = errors.New("model cohort: memory budget exceeded")

// CohortMemoryError records a cohort memory-budget refusal before execution.
type CohortMemoryError struct {
	Sequences int
	Need      int64
	Budget    int64
}

func (e *CohortMemoryError) Error() string {
	return fmt.Sprintf("model cohort: %d sequences need %d tokens (budget %d): %v", e.Sequences, e.Need, e.Budget, ErrCohortMemoryBudget)
}

func (e *CohortMemoryError) Unwrap() error { return ErrCohortMemoryBudget }

// CohortEngineConfig configures a generic continuous-batching CohortEngine over
// any *Model.
type CohortEngineConfig struct {
	Admission             cohortbatch.AdmissionConfig
	ContextTokens         int
	Quant                 bool
	HoLBackfillMax        int
	HoLBackfillExplicit   bool
	InitialDecodeHeadroom int
	HeadroomDisabled      bool
	// MaxCohortTokens bounds total concurrent reserved KV positions across a
	// cohort; 0 disables the cap (derived from MemoryBudgetBytes/KVBytesPerToken
	// if both are positive).
	MaxCohortTokens   int
	MemoryBudgetBytes int64
	KVBytesPerToken   int64
	LoneCohort        bool
	Ledger            *cohortbatch.ByteLedger
	PrefixHitWatch    *cohortbatch.PrefixHitWatch
	OnPrefixAlert     func(string)
	NewSession        func(m *Model) (*Session, error)
	Trace             bool
	TraceWriter       io.Writer
}

// CohortRequest describes one generation request submitted to CohortEngine.
// When Sample is nil, greedy argmax is used; when non-nil, per-request sampling
// runs on the row's logits — both greedy and sampled requests co-batch together.
type CohortRequest struct {
	Prompt    []int
	MaxTokens int
	Stops     map[int]bool
	Sample    func(logits []float32) (int, error)
}

// CohortGeneration summarizes a completed CohortEngine request.
type CohortGeneration struct {
	Generated          int
	Stopped            bool
	CachedPromptTokens int
	PrefillSeconds     float64
	DecodeSeconds      float64
	Width              int
}

// CohortEngine runs adaptive continuous-batching cohorts across any *Model
// via BatchSession.StepBatchActive (for PreNorm dense models) with automatic
// per-lane serial fallback inside BatchSession for other architectures.
type CohortEngine struct {
	m          *Model
	cfg        CohortEngineConfig
	contextMax int
	headroom   int
	maxTokens  int
	eng        *cohortbatch.Engine[CohortRequest, CohortGeneration, int]
}

// NewCohortEngine constructs and starts a CohortEngine for m.
func NewCohortEngine(m *Model, cfg CohortEngineConfig) *CohortEngine {
	ctxMax := cfg.ContextTokens
	if ctxMax <= 0 && m != nil {
		ctxMax = m.Cfg.MaxPositionEmbeddings
	}
	if ctxMax <= 0 {
		ctxMax = 4096
	}
	headroom := cfg.InitialDecodeHeadroom
	if !cfg.HeadroomDisabled && headroom == 0 {
		headroom = cohortbatch.DefaultInitialDecodeHeadroom
	}
	if cfg.HeadroomDisabled || headroom < 0 {
		headroom = 0
	}
	maxCohortTokens := cfg.MaxCohortTokens
	if maxCohortTokens <= 0 && cfg.MemoryBudgetBytes > 0 && cfg.KVBytesPerToken > 0 {
		maxCohortTokens = int(cfg.MemoryBudgetBytes / cfg.KVBytesPerToken)
	}
	if cfg.Admission.MaxWidth <= 0 {
		cfg.Admission.MaxWidth = 16
	}
	if cfg.Admission.Gap == 0 {
		cfg.Admission.Gap = cohortbatch.DefaultGap
	}
	if cfg.Admission.MaxWait == 0 {
		cfg.Admission.MaxWait = cohortbatch.DefaultMaxWait
	}
	ce := &CohortEngine{
		m:          m,
		cfg:        cfg,
		contextMax: ctxMax,
		headroom:   headroom,
		maxTokens:  maxCohortTokens,
	}
	bcfg := cohortbatch.Config[CohortRequest, CohortGeneration, int]{
		Admission:             cfg.Admission,
		ContextTokens:         ctxMax,
		HoLBackfillMax:        cfg.HoLBackfillMax,
		HoLBackfillExplicit:   cfg.HoLBackfillExplicit,
		InitialDecodeHeadroom: headroom,
		LoneCohort:            cfg.LoneCohort,
		Trace:                 cfg.Trace,
		TracePrefix:           "model.cohort",
		TraceWriter:           cfg.TraceWriter,
		Ledger:                cfg.Ledger,
		PrefixHitWatch:        cfg.PrefixHitWatch,
		OnPrefixAlert:         cfg.OnPrefixAlert,
		Validate:              ce.validateRequest,
		Positions: func(req CohortRequest, hr int) int {
			return cohortbatch.InitialReservePositions(len(req.Prompt), req.MaxTokens, hr)
		},
		PromptTokens: func(req CohortRequest) int { return len(req.Prompt) },
		CachedTokens: func(res CohortGeneration) int { return res.CachedPromptTokens },
		StampWidth:   func(res CohortGeneration, w int) CohortGeneration { res.Width = w; return res },
		RunScalar:    ce.runScalar,
		RunBatchAdmitting: func(rows []cohortbatch.BatchRow[CohortRequest, CohortGeneration, int], admit func(int) (cohortbatch.BatchRow[CohortRequest, CohortGeneration, int], bool)) ([]cohortbatch.RowOutcome[CohortGeneration], error) {
			return ce.runBatchAdmitting(rows, admit)
		},
		IsMemoryRefusal: func(err error) bool { return errors.Is(err, ErrCohortMemoryBudget) },
	}
	if maxCohortTokens > 0 {
		bcfg.Split = func(pos []int) ([][]int, error) {
			return cohortbatch.SplitByTokenBudget(pos, maxCohortTokens), nil
		}
		bcfg.FitsMultiRow = func(pos int) bool {
			return pos*2 <= maxCohortTokens
		}
	}
	ce.eng = cohortbatch.NewEngine(bcfg)
	ce.eng.Start()
	return ce
}

func (ce *CohortEngine) validateRequest(req CohortRequest, contextTokens int) error {
	if ce.m == nil {
		return fmt.Errorf("%w: model is nil", cohortbatch.ErrInvalidRequest)
	}
	if len(req.Prompt) == 0 || req.MaxTokens <= 0 || len(req.Prompt)+req.MaxTokens-1 > contextTokens {
		return fmt.Errorf("%w: prompt=%d maxNew=%d exceeds context=%d", cohortbatch.ErrInvalidRequest, len(req.Prompt), req.MaxTokens, contextTokens)
	}
	return nil
}

func (ce *CohortEngine) openSession() (*Session, error) {
	if ce.cfg.NewSession != nil {
		return ce.cfg.NewSession(ce.m)
	}
	s := ce.m.NewSession()
	s.Quant = ce.cfg.Quant
	return s, nil
}

func pickNextToken(req CohortRequest, logits []float32) (int, error) {
	if req.Sample != nil {
		return req.Sample(logits)
	}
	if len(logits) == 0 {
		return 0, errors.New("model cohort: empty logits")
	}
	return argmaxF32(logits), nil
}

func (ce *CohortEngine) runScalar(ctx context.Context, req CohortRequest, emit func(int) bool) (CohortGeneration, error) {
	var gen CohortGeneration
	s, err := ce.openSession()
	if err != nil {
		return gen, err
	}
	defer s.Close()

	pStart := time.Now()
	logits, err := s.PrefillContext(ctx, req.Prompt)
	gen.PrefillSeconds = time.Since(pStart).Seconds()
	if err != nil {
		return gen, err
	}

	dStart := time.Now()
	var sinkTime time.Duration
	for gen.Generated < req.MaxTokens {
		if err := ctx.Err(); err != nil {
			gen.DecodeSeconds = (time.Since(dStart) - sinkTime).Seconds()
			return gen, err
		}
		tok, err := pickNextToken(req, logits)
		if err != nil {
			gen.DecodeSeconds = (time.Since(dStart) - sinkTime).Seconds()
			return gen, err
		}
		if req.Stops != nil && req.Stops[tok] {
			gen.Stopped = true
			break
		}
		gen.Generated++
		t0 := time.Now()
		more := emit(tok)
		sinkTime += time.Since(t0)
		if !more {
			gen.Stopped = true
			break
		}
		if gen.Generated >= req.MaxTokens {
			break
		}
		if err := ctx.Err(); err != nil {
			gen.DecodeSeconds = (time.Since(dStart) - sinkTime).Seconds()
			return gen, err
		}
		logits = s.Step(tok)
	}
	gen.DecodeSeconds = (time.Since(dStart) - sinkTime).Seconds()
	return gen, nil
}

type modelCohortLane struct {
	row         cohortbatch.BatchRow[CohortRequest, CohortGeneration, int]
	sess        *Session
	logits      []float32
	nextTok     int
	generated   int
	stopped     bool
	prefillS    float64
	decodeStart time.Time
	sinkTime    time.Duration
	reservePos  int
}

func (l *modelCohortLane) finish(now time.Time, err error) {
	var decodeS float64
	if !l.decodeStart.IsZero() {
		decodeS = max(0, (now.Sub(l.decodeStart) - l.sinkTime).Seconds())
	}
	if l.sess != nil {
		l.sess.Close()
		l.sess = nil
	}
	if l.row.Done != nil {
		l.row.Done(CohortGeneration{
			Generated:      l.generated,
			Stopped:        l.stopped,
			PrefillSeconds: l.prefillS,
			DecodeSeconds:  decodeS,
		}, err)
	}
}

func (ce *CohortEngine) prefillLane(row cohortbatch.BatchRow[CohortRequest, CohortGeneration, int]) (*modelCohortLane, error) {
	ctx := row.Context
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	s, err := ce.openSession()
	if err != nil {
		return nil, err
	}
	pStart := time.Now()
	logits, err := s.PrefillContext(ctx, row.Request.Prompt)
	pSec := time.Since(pStart).Seconds()
	if err != nil {
		s.Close()
		return nil, err
	}
	return &modelCohortLane{
		row:        row,
		sess:       s,
		logits:     logits,
		prefillS:   pSec,
		reservePos: cohortbatch.InitialReservePositions(len(row.Request.Prompt), row.Request.MaxTokens, ce.headroom),
	}, nil
}

func (ce *CohortEngine) runBatchAdmitting(
	rows []cohortbatch.BatchRow[CohortRequest, CohortGeneration, int],
	admit func(maxPositions int) (cohortbatch.BatchRow[CohortRequest, CohortGeneration, int], bool),
) ([]cohortbatch.RowOutcome[CohortGeneration], error) {
	width := len(rows)
	if ce.maxTokens > 0 {
		need := 0
		for _, r := range rows {
			need += cohortbatch.InitialReservePositions(len(r.Request.Prompt), r.Request.MaxTokens, ce.headroom)
		}
		if need > ce.maxTokens {
			return nil, &CohortMemoryError{Sequences: width, Need: int64(need), Budget: int64(ce.maxTokens)}
		}
	}

	active := make([]*modelCohortLane, 0, width)
	defer func() {
		for _, l := range active {
			if l.sess != nil {
				l.sess.Close()
				l.sess = nil
			}
		}
	}()

	for _, r := range rows {
		lane, err := ce.prefillLane(r)
		if err != nil {
			if r.Done != nil {
				r.Done(CohortGeneration{}, err)
			}
			continue
		}
		active = append(active, lane)
	}
	if len(active) == 0 {
		return nil, nil
	}

	bs := &BatchSession{M: ce.m, Quant: ce.cfg.Quant}
	for len(active) > 0 {
		now := time.Now()
		surviving := active[:0]
		for _, l := range active {
			ctx := l.row.Context
			if ctx == nil {
				ctx = context.Background()
			}
			if err := ctx.Err(); err != nil {
				l.finish(now, err)
				continue
			}
			if l.decodeStart.IsZero() {
				l.decodeStart = now
			}
			tok, err := pickNextToken(l.row.Request, l.logits)
			if err != nil {
				l.finish(now, err)
				continue
			}
			if l.row.Request.Stops != nil && l.row.Request.Stops[tok] {
				l.stopped = true
				l.finish(now, nil)
				continue
			}
			l.generated++
			t0 := time.Now()
			more := l.row.Emit(tok)
			l.sinkTime += time.Since(t0)
			if !more {
				l.stopped = true
				l.finish(time.Now(), ctx.Err())
				continue
			}
			if l.generated >= l.row.Request.MaxTokens {
				l.finish(time.Now(), ctx.Err())
				continue
			}
			if err := ctx.Err(); err != nil {
				l.finish(now, err)
				continue
			}
			l.nextTok = tok
			surviving = append(surviving, l)
		}
		clear(active[len(surviving):])
		active = surviving

		// Backfill freed cohort slots from the queue while respecting the token budget.
		for admit != nil && len(active) < width {
			maxPos := ce.contextMax
			if ce.maxTokens > 0 {
				used := 0
				for _, l := range active {
					used += l.reservePos
				}
				rem := ce.maxTokens - used
				if rem <= 0 {
					break
				}
				maxPos = rem
			}
			nextRow, ok := admit(maxPos)
			if !ok {
				break
			}
			lane, err := ce.prefillLane(nextRow)
			if err != nil {
				if nextRow.Done != nil {
					nextRow.Done(CohortGeneration{}, err)
				}
				continue
			}
			// New lane already holds post-prefill logits; step its first token?
			// Emit/pick happens at the top of the next loop, so wait to step it
			// until it has emitted its first token. Keep a nil-logits marker?
			// Simpler: let it enter active with needsStep=false for this round!
			// Even simpler: sample+emit its first token? No, keep loop uniform:
			// record that it must skip StepBatchActive once by holding it in pendingJoin
			// or sampling immediately on the next iteration via a flag.
			lane.nextTok = -1 // sentinel: prefill logits ready, skip this StepBatchActive
			active = append(active, lane)
		}
		if len(active) == 0 {
			break
		}

		// Compact and step all lanes that already emitted a token and need next logits.
		stepIdx := make([]int, 0, len(active))
		for i, l := range active {
			if l.nextTok >= 0 {
				stepIdx = append(stepIdx, i)
			}
		}
		if len(stepIdx) == 0 {
			continue
		}
		bs.Seqs = make([]*Session, len(stepIdx))
		ids := make([]int, len(stepIdx))
		mask := make([]bool, len(stepIdx))
		for j, i := range stepIdx {
			bs.Seqs[j] = active[i].sess
			ids[j] = active[i].nextTok
			mask[j] = true
		}
		out := bs.StepBatchActive(ids, mask)
		for j, i := range stepIdx {
			active[i].logits = out[j]
		}
	}
	return nil, nil
}

// Generate submits req to the cohort engine and streams generated tokens to emit.
func (ce *CohortEngine) Generate(ctx context.Context, req CohortRequest, emit func(int) bool) (CohortGeneration, error) {
	return ce.eng.Submit(ctx, req, emit)
}

// Stats returns a snapshot of the underlying cohort scheduler statistics.
func (ce *CohortEngine) Stats() cohortbatch.Stats {
	if ce == nil || ce.eng == nil {
		return cohortbatch.Stats{}
	}
	return ce.eng.Stats()
}

// AutotuneStats returns a snapshot of the engine's autotune counters.
func (ce *CohortEngine) AutotuneStats() cohortbatch.AutotuneStats {
	if ce == nil || ce.eng == nil {
		return cohortbatch.AutotuneStats{}
	}
	return ce.eng.AutotuneStats()
}

// Close stops the cohort engine and drains any queued requests.
func (ce *CohortEngine) Close() error {
	if ce == nil || ce.eng == nil {
		return nil
	}
	return ce.eng.Close()
}
