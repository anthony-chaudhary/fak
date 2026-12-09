package enginekit

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"maps"
	"runtime"
	"slices"
	"strings"
	"sync"
	"time"
)

const (
	HotReloadSchema         = "fak.engine.hotreload/v1alpha1"
	HotReloadBatchSchema    = "fak.engine.hotreload_batch/v1alpha1"
	maxHotReloadHistory     = 32
	maxRunnerSnapshots      = 16
	maxBaselineCacheEntries = 16
	defaultRegressionTolPct = 2.0
)

type HotReloadStatus string

const (
	HotReloadApplied    HotReloadStatus = "applied"
	HotReloadRejected   HotReloadStatus = "rejected"
	HotReloadRolledBack HotReloadStatus = "rolled_back"
)

type HotReloadVerdict string

const (
	VerdictImproved  HotReloadVerdict = "improved"
	VerdictNeutral   HotReloadVerdict = "neutral"
	VerdictRegressed HotReloadVerdict = "regressed"
)

type ParityReport struct {
	Checked          bool               `json:"checked"`
	Passed           bool               `json:"passed"`
	OracleDigest     string             `json:"oracle_digest,omitempty"`
	CandidateDigest  string             `json:"candidate_digest,omitempty"`
	MaxDiff          float64            `json:"max_diff,omitempty"`
	KLDivergenceNats *float64           `json:"kl_divergence_nats,omitempty"`
	TopKOverlap      *float64           `json:"topk_overlap,omitempty"`
	TopK             int                `json:"top_k,omitempty"`
	GreedyMatchRatio *float64           `json:"greedy_match_ratio,omitempty"`
	CosineMin        *float64           `json:"cosine_min,omitempty"`
	Assessments      []MetricAssessment `json:"assessments,omitempty"`
	Reason           string             `json:"reason,omitempty"`
	KernelProbes     int                `json:"kernel_probes,omitempty"`
	KernelMatched    int                `json:"kernel_matched,omitempty"`
}

// PopulateAssessments derives self-interpreting MetricAssessment entries from populated parity fields.
func (p *ParityReport) PopulateAssessments() {
	if p == nil {
		return
	}
	assessments := make([]MetricAssessment, 0, 5)
	if p.KLDivergenceNats != nil {
		assessments = append(assessments, AssessKLDivergence(*p.KLDivergenceNats))
	}
	if p.GreedyMatchRatio != nil {
		assessments = append(assessments, AssessGreedyParity(*p.GreedyMatchRatio))
	}
	if p.TopKOverlap != nil {
		assessments = append(assessments, AssessTopKOverlap(*p.TopKOverlap, p.TopK))
	}
	if p.CosineMin != nil {
		assessments = append(assessments, AssessCosineSimilarity(*p.CosineMin))
	}
	digestMismatch := (p.OracleDigest != "" && p.CandidateDigest != "" && p.OracleDigest != p.CandidateDigest) ||
		(!p.Passed && strings.Contains(p.Reason, "digest mismatch"))
	switch {
	case digestMismatch:
		assessments = append(assessments, MetricAssessment{
			Metric:    "output_digest_parity",
			Value:     0,
			Formatted: fmt.Sprintf("mismatch (oracle=%s candidate=%s)", shortDigest(p.OracleDigest), shortDigest(p.CandidateDigest)),
			Unit:      "digest_match",
			Band:      BandFail,
			Standard:  "candidate output digest must equal oracle output digest",
			Summary:   "Candidate output digest mismatch; max_diff=1.0 is a sentinel for digest mismatch, not a logit float delta.",
		})
	case p.KernelProbes > 0 && !p.Passed && p.MaxDiff == 1.0:
		ratio := float64(p.KernelMatched) / float64(p.KernelProbes)
		assessments = append(assessments, MetricAssessment{
			Metric:    "kernel_probe_parity",
			Value:     ratio,
			Formatted: fmt.Sprintf("%d/%d probes matched", p.KernelMatched, p.KernelProbes),
			Unit:      "ratio",
			Band:      BandFail,
			Standard:  "all staged kernel slot probes must match reference",
			Summary:   p.Reason,
		})
	case p.MaxDiff > 0:
		assessments = append(assessments, AssessMaxAbsDiff(p.MaxDiff))
	}
	if len(assessments) == 0 {
		p.Assessments = nil
		return
	}
	p.Assessments = assessments
}

type EvalMetrics struct {
	TauMsPerTok  float64 `json:"tau_ms_per_tok"`
	TTFTMs       float64 `json:"ttft_ms"`
	TokensPerSec float64 `json:"tokens_per_sec"`
	KVPressure   float64 `json:"kv_pressure"`
	LatencyMs    float64 `json:"latency_ms"`
	Samples      int     `json:"samples"`
}

type MetricDelta struct {
	SpeedupX     float64          `json:"speedup_x"`
	TauDeltaPct  float64          `json:"tau_delta_pct"`
	TTFTDeltaPct float64          `json:"ttft_delta_pct"`
	Verdict      HotReloadVerdict `json:"verdict"`
}

type HotReloadRequest struct {
	ComponentID            string            `json:"component_id"`
	Plane                  EnginePlane       `json:"plane"`
	SourcePath             string            `json:"source_path,omitempty"`
	ArtifactPath           string            `json:"artifact_path,omitempty"`
	Toolchain              string            `json:"toolchain,omitempty"`
	BuildCmd               []string          `json:"build_cmd,omitempty"`
	Config                 map[string]string `json:"config,omitempty"`
	Provenance             Provenance        `json:"provenance,omitempty"`
	Hook                   *Hooks            `json:"-"`
	ProbePrompts           []string          `json:"probe_prompts,omitempty"`
	RequireParity          bool              `json:"require_parity,omitempty"`
	RollbackOnRegression   bool              `json:"rollback_on_regression,omitempty"`
	RegressionTolerancePct float64           `json:"regression_tolerance_pct,omitempty"`
	DryRun                 bool              `json:"dry_run,omitempty"`
}

type HotReloadTiming struct {
	CompileMs       float64 `json:"compile_ms"`
	BaselineEvalMs  float64 `json:"baseline_eval_ms"`
	CandidateEvalMs float64 `json:"candidate_eval_ms"`
	TotalMs         float64 `json:"total_ms"`
	BaselineCached  bool    `json:"baseline_cached"`
}

type cachedBaselineProbe struct {
	metrics      EvalMetrics
	oracleDigest string
}

type HotReloadReceipt struct {
	Schema             string           `json:"schema"`
	Status             HotReloadStatus  `json:"status"`
	EngineID           string           `json:"engine_id"`
	ComponentID        string           `json:"component_id"`
	Plane              EnginePlane      `json:"plane"`
	PreviousGeneration int              `json:"previous_generation"`
	Generation         int              `json:"generation"`
	OldSpecDigest      string           `json:"old_spec_digest"`
	NewSpecDigest      string           `json:"new_spec_digest"`
	ArtifactDigest     string           `json:"artifact_digest,omitempty"`
	Parity             ParityReport     `json:"parity"`
	Baseline           EvalMetrics      `json:"baseline"`
	Candidate          EvalMetrics      `json:"candidate"`
	Delta              MetricDelta      `json:"delta"`
	Timing             *HotReloadTiming `json:"timing,omitempty"`
	AutoRolledBack     bool             `json:"auto_rolled_back,omitempty"`
	RollbackGeneration int              `json:"rollback_generation,omitempty"`
	Timestamp          string           `json:"timestamp"`
	Reason             string           `json:"reason,omitempty"`
}

type ComponentState struct {
	Component
	Generation     int    `json:"generation"`
	ArtifactDigest string `json:"artifact_digest,omitempty"`
	UpdatedAt      string `json:"updated_at,omitempty"`
}

type ComponentInventory struct {
	EngineID   string             `json:"engine_id"`
	Generation int                `json:"generation"`
	SpecDigest string             `json:"spec_digest"`
	Components []ComponentState   `json:"components"`
	History    []HotReloadReceipt `json:"history,omitempty"`
}

type LoadedComponent struct {
	Component      Component
	Hooks          *Hooks
	ArtifactDigest string
	Close          func() error
	Commit         func() error
	Rollback       func() error
	SlotName       string
	KernelParity   *ParityReport
}

type ComponentLoader interface {
	Load(ctx context.Context, req HotReloadRequest, current EngineSpec) (LoadedComponent, error)
}

type Precompiler interface {
	Precompile(ctx context.Context, req HotReloadRequest) (string, string, error)
}

type HotReloadBatchRequest struct {
	Candidates      []HotReloadRequest `json:"candidates"`
	MaxConcurrency  int                `json:"max_concurrency,omitempty"`
	ContinueOnError bool               `json:"continue_on_error,omitempty"`
	SelectBest      bool               `json:"select_best,omitempty"`
}

type HotReloadBatchItem struct {
	Index   int              `json:"index"`
	Receipt HotReloadReceipt `json:"receipt"`
	Error   string           `json:"error,omitempty"`
}

type HotReloadBatchReport struct {
	Schema             string               `json:"schema"`
	EngineID           string               `json:"engine_id"`
	BaselineGeneration int                  `json:"baseline_generation"`
	WinnerIndex        int                  `json:"winner_index"`
	WinnerGeneration   int                  `json:"winner_generation"`
	BaselineCached     bool                 `json:"baseline_cached"`
	TotalWallMs        float64              `json:"total_wall_ms"`
	CompileWallMs      float64              `json:"compile_wall_ms"`
	EvalWallMs         float64              `json:"eval_wall_ms"`
	CandidatesPerSec   float64              `json:"candidates_per_sec"`
	UsefulProgressRate float64              `json:"useful_progress_rate"`
	Results            []HotReloadBatchItem `json:"results"`
}

func (r *Runner) RegisterLoader(plane EnginePlane, loader ComponentLoader) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.loaders == nil {
		r.loaders = make(map[EnginePlane]ComponentLoader)
	}
	if loader == nil {
		delete(r.loaders, plane)
		return
	}
	r.loaders[plane] = loader
}

func (r *Runner) Components() ComponentInventory {
	r.mu.Lock()
	defer r.mu.Unlock()
	return ComponentInventory{
		EngineID:   r.engine.Spec().ID,
		Generation: r.generation,
		SpecDigest: r.engine.SpecDigest(),
		Components: cloneComponentStates(r.components),
		History:    slices.Clone(r.history),
	}
}

func (r *Runner) HotReload(ctx context.Context, req HotReloadRequest) (HotReloadReceipt, error) {
	if err := ctx.Err(); err != nil {
		return HotReloadReceipt{}, err
	}
	totalStart := time.Now()
	r.reloadMu.Lock()
	defer r.reloadMu.Unlock()

	now := time.Now().UTC().Format(time.RFC3339Nano)
	r.mu.Lock()
	prevEng := r.engine
	prevHooks := r.hooks
	prevGen := r.generation
	prevState := r.state
	prevStep := r.step
	prevComps := cloneComponentStates(r.components)
	var prevSlotRollbacks map[string]slotRollbackEntry
	if n := len(r.snapshots); n > 0 {
		prevSlotRollbacks = maps.Clone(r.snapshots[n-1].slotRollbacks)
	}
	loader := r.loaders[req.Plane]
	r.mu.Unlock()

	prevSpec := prevEng.Spec()
	receipt := HotReloadReceipt{
		Schema:             HotReloadSchema,
		Status:             HotReloadRejected,
		EngineID:           prevSpec.ID,
		ComponentID:        req.ComponentID,
		Plane:              req.Plane,
		PreviousGeneration: prevGen,
		Generation:         prevGen,
		OldSpecDigest:      prevEng.SpecDigest(),
		NewSpecDigest:      prevEng.SpecDigest(),
		Timestamp:          now,
	}

	if strings.TrimSpace(req.ComponentID) == "" {
		receipt.Reason = "component_id is required"
		return receipt, &Error{Code: CodeInvalid, Op: "hotreload", Err: errors.New(receipt.Reason)}
	}
	if !isSupportedPlane(req.Plane) {
		receipt.Reason = fmt.Sprintf("unsupported plane %q", req.Plane)
		return receipt, &Error{Code: CodeUnsupported, Op: "hotreload", Err: errors.New(receipt.Reason)}
	}

	candidateSpec, err := buildCandidateSpec(prevSpec, req)
	if err != nil {
		receipt.Reason = err.Error()
		return receipt, err
	}
	if err := enforceLockedCyberFloors(prevSpec.Cyber, candidateSpec.Cyber); err != nil {
		receipt.Reason = err.Error()
		return receipt, err
	}
	candidateEngine, err := (&Builder{spec: candidateSpec}).Build()
	if err != nil {
		receipt.Reason = err.Error()
		return receipt, err
	}

	candidateHooks := prevHooks
	artifactDigest := req.Provenance.Digest
	var loadedClose, loadedCommit, loadedRollback func() error
	var loadedSlotName string
	var compileMs float64

	if req.Hook != nil {
		candidateHooks = mergeHooks(prevHooks, req.Hook)
	} else {
		if loader == nil && (req.SourcePath != "" || req.ArtifactPath != "") &&
			(req.Plane == PlaneHardware || req.Plane == PlaneDecoding) {
			loader = NewSourceKernelReloader(SourceKernelOptions{})
		}
		if loader != nil {
			compileStart := time.Now()
			loaded, err := loader.Load(ctx, req, candidateSpec)
			compileMs = elapsedMs(compileStart)
			if err != nil {
				receipt.Reason = err.Error()
				receipt.Timing = &HotReloadTiming{CompileMs: compileMs, TotalMs: elapsedMs(totalStart)}
				return receipt, err
			}
			loadedClose = loaded.Close
			loadedCommit = loaded.Commit
			loadedRollback = loaded.Rollback
			loadedSlotName = loaded.SlotName
			if kp := loaded.KernelParity; kp != nil {
				receipt.Parity = *kp
				receipt.Parity.PopulateAssessments()
				if !kp.Passed {
					closeLoaded(loadedClose)
					receipt.Status = HotReloadRolledBack
					receipt.AutoRolledBack = true
					receipt.RollbackGeneration = prevGen
					receipt.Generation = prevGen
					receipt.Reason = kp.Reason
					return receipt, nil
				}
			}
			if loaded.Hooks != nil {
				candidateHooks = mergeHooks(prevHooks, loaded.Hooks)
			}
			if loaded.ArtifactDigest != "" {
				artifactDigest = loaded.ArtifactDigest
			}
			if loaded.Component.ID != "" {
				candidateSpec = upsertComponent(candidateSpec, loaded.Component)
				if err := enforceLockedCyberFloors(prevSpec.Cyber, candidateSpec.Cyber); err != nil {
					closeLoaded(loadedClose)
					receipt.Reason = err.Error()
					receipt.Timing = &HotReloadTiming{CompileMs: compileMs, TotalMs: elapsedMs(totalStart)}
					return receipt, err
				}
				candidateEngine, err = (&Builder{spec: candidateSpec}).Build()
				if err != nil {
					closeLoaded(loadedClose)
					receipt.Reason = err.Error()
					receipt.Timing = &HotReloadTiming{CompileMs: compileMs, TotalMs: elapsedMs(totalStart)}
					return receipt, err
				}
			}
		}
	}

	receipt.NewSpecDigest = candidateEngine.SpecDigest()
	receipt.ArtifactDigest = artifactDigest

	prompts := defaultProbePrompts(req.ProbePrompts)

	baseline, oracleDigest, baselineCached, baselineEvalMs, err := r.getOrRunBaselineProbe(
		ctx, prevEng, prevHooks, prevState, prevStep, prevGen, prompts,
	)
	if err != nil {
		closeLoaded(loadedClose)
		receipt.Reason = fmt.Sprintf("baseline probe failed: %v", err)
		receipt.Timing = &HotReloadTiming{
			CompileMs:      compileMs,
			BaselineEvalMs: baselineEvalMs,
			TotalMs:        elapsedMs(totalStart),
			BaselineCached: baselineCached,
		}
		return receipt, err
	}
	candStart := time.Now()
	candidateMetrics, candidateDigest, err := runProbeSuite(ctx, candidateEngine, candidateHooks, prevState, prevStep, prevGen+1, prompts)
	candidateEvalMs := elapsedMs(candStart)
	if err != nil {
		closeLoaded(loadedClose)
		receipt.Reason = fmt.Sprintf("candidate probe failed: %v", err)
		receipt.Timing = &HotReloadTiming{
			CompileMs:       compileMs,
			BaselineEvalMs:  baselineEvalMs,
			CandidateEvalMs: candidateEvalMs,
			TotalMs:         elapsedMs(totalStart),
			BaselineCached:  baselineCached,
		}
		return receipt, err
	}

	receipt.Baseline = baseline
	receipt.Candidate = candidateMetrics
	kernelParity := receipt.Parity
	receipt.Parity = ParityReport{
		Checked:         req.RequireParity || kernelParity.Checked,
		Passed:          true,
		OracleDigest:    oracleDigest,
		CandidateDigest: candidateDigest,
		KernelProbes:    kernelParity.KernelProbes,
		KernelMatched:   kernelParity.KernelMatched,
	}
	timing := &HotReloadTiming{
		CompileMs:       compileMs,
		BaselineEvalMs:  baselineEvalMs,
		CandidateEvalMs: candidateEvalMs,
		BaselineCached:  baselineCached,
	}
	receipt.Timing = timing
	if req.RequireParity && candidateDigest != oracleDigest {
		closeLoaded(loadedClose)
		receipt.Parity.Passed = false
		receipt.Parity.MaxDiff = 1.0
		receipt.Parity.Reason = "candidate output digest mismatch"
		receipt.Parity.PopulateAssessments()
		receipt.Status = HotReloadRejected
		receipt.Reason = receipt.Parity.Reason
		timing.TotalMs = elapsedMs(totalStart)
		return receipt, nil
	}
	receipt.Parity.PopulateAssessments()

	tol := req.RegressionTolerancePct
	if tol <= 0 {
		tol = defaultRegressionTolPct
	}
	receipt.Delta = computeMetricDelta(baseline, candidateMetrics, tol)

	if req.RollbackOnRegression && receipt.Delta.Verdict == VerdictRegressed {
		closeLoaded(loadedClose)
		receipt.Status = HotReloadRolledBack
		receipt.AutoRolledBack = true
		receipt.RollbackGeneration = prevGen
		receipt.Generation = prevGen
		receipt.NewSpecDigest = prevEng.SpecDigest()
		receipt.Reason = fmt.Sprintf("auto-rolled back due to regression (tau_delta_pct=%.2f%% > %.2f%%)", receipt.Delta.TauDeltaPct, tol)
		timing.TotalMs = elapsedMs(totalStart)

		if !req.DryRun {
			r.mu.Lock()
			r.history = appendHistoryRing(r.history, receipt)
			r.mu.Unlock()
		}
		return receipt, nil
	}

	if req.DryRun {
		closeLoaded(loadedClose)
		receipt.Status = HotReloadApplied
		receipt.Reason = "dry_run"
		timing.TotalMs = elapsedMs(totalStart)
		return receipt, nil
	}

	newGen := prevGen + 1
	newComps := updateComponentStates(prevComps, candidateSpec.Components, req.Plane, req.ComponentID, newGen, artifactDigest, now)
	newSlotRollbacks := maps.Clone(prevSlotRollbacks)
	if loadedSlotName != "" && loadedRollback != nil {
		if newSlotRollbacks == nil {
			newSlotRollbacks = make(map[string]slotRollbackEntry, 1)
		}
		newSlotRollbacks[loadedSlotName] = slotRollbackEntry{generation: newGen, fn: loadedRollback}
	}
	newSnap := runnerSnapshot{
		generation:    newGen,
		engine:        candidateEngine,
		hooks:         candidateHooks,
		components:    cloneComponentStates(newComps),
		slotRollbacks: newSlotRollbacks,
		loadedClose:   loadedClose,
	}

	receipt.Status = HotReloadApplied
	receipt.Generation = newGen

	if loadedCommit != nil {
		if err := loadedCommit(); err != nil {
			closeLoaded(loadedClose)
			receipt.Status = HotReloadRejected
			receipt.Generation = prevGen
			receipt.NewSpecDigest = prevEng.SpecDigest()
			receipt.Reason = fmt.Sprintf("commit loaded component: %v", err)
			return receipt, &Error{Code: CodeConflict, Op: "hotreload.commit", Err: err}
		}
	}

	timing.TotalMs = elapsedMs(totalStart)
	var evictedCloses []func() error
	r.mu.Lock()
	r.engine = candidateEngine
	r.hooks = candidateHooks
	r.generation = newGen
	r.components = newComps
	r.snapshots, evictedCloses = appendSnapshotRing(r.snapshots, newSnap)
	r.history = appendHistoryRing(r.history, receipt)
	clear(r.baselineCache)
	r.mu.Unlock()
	for _, fn := range evictedCloses {
		closeLoaded(fn)
	}

	return receipt, nil
}

func (r *Runner) Rollback(ctx context.Context, targetGeneration int) (HotReloadReceipt, error) {
	if err := ctx.Err(); err != nil {
		return HotReloadReceipt{}, err
	}
	r.reloadMu.Lock()
	defer r.reloadMu.Unlock()

	r.mu.Lock()

	prevGen := r.generation
	prevEng := r.engine
	target := targetGeneration
	if target <= 0 {
		target = prevGen - 1
	}
	if target <= 0 || target >= prevGen {
		r.mu.Unlock()
		return HotReloadReceipt{}, &Error{
			Code: CodeInvalid,
			Op:   "rollback",
			Err:  fmt.Errorf("invalid rollback target generation %d (current %d)", targetGeneration, prevGen),
		}
	}

	var found *runnerSnapshot
	for i := len(r.snapshots) - 1; i >= 0; i-- {
		if r.snapshots[i].generation == target {
			s := r.snapshots[i]
			found = &s
			break
		}
	}
	if found == nil {
		r.mu.Unlock()
		return HotReloadReceipt{}, &Error{
			Code: CodeInvalid,
			Op:   "rollback",
			Err:  fmt.Errorf("snapshot for generation %d not found", target),
		}
	}

	r.engine = found.engine
	r.hooks = found.hooks
	r.generation = found.generation
	r.components = cloneComponentStates(found.components)
	clear(r.baselineCache)

	var disarms []func() error
	if n := len(r.snapshots); n > 0 {
		for _, entry := range r.snapshots[n-1].slotRollbacks {
			if entry.fn != nil && entry.generation > found.generation {
				disarms = append(disarms, entry.fn)
			}
		}
	}

	trimIdx := len(r.snapshots)
	for i, s := range r.snapshots {
		if s.generation > target {
			trimIdx = i
			break
		}
	}
	var closers []func() error
	for _, s := range r.snapshots[trimIdx:] {
		if s.loadedClose != nil {
			closers = append(closers, s.loadedClose)
		}
	}
	r.snapshots = r.snapshots[:trimIdx]

	receipt := HotReloadReceipt{
		Schema:             HotReloadSchema,
		Status:             HotReloadRolledBack,
		EngineID:           found.engine.Spec().ID,
		PreviousGeneration: prevGen,
		Generation:         found.generation,
		OldSpecDigest:      prevEng.SpecDigest(),
		NewSpecDigest:      found.engine.SpecDigest(),
		RollbackGeneration: found.generation,
		Timestamp:          time.Now().UTC().Format(time.RFC3339Nano),
		Reason:             fmt.Sprintf("rolled back from generation %d to %d", prevGen, found.generation),
	}
	r.history = appendHistoryRing(r.history, receipt)
	r.mu.Unlock()

	for _, disarm := range disarms {
		_ = disarm()
	}
	for _, closeFn := range closers {
		closeLoaded(closeFn)
	}
	return receipt, nil
}

type batchCandidateState struct {
	engine         Engine
	hooks          Hooks
	spec           EngineSpec
	req            HotReloadRequest
	artifactDigest string
	commit         func() error
	rollback       func() error
	slotName       string
}

func (r *Runner) HotReloadBatch(ctx context.Context, req HotReloadBatchRequest) (HotReloadBatchReport, error) {
	if err := ctx.Err(); err != nil {
		return HotReloadBatchReport{}, err
	}
	if len(req.Candidates) == 0 {
		return HotReloadBatchReport{}, &Error{Code: CodeInvalid, Op: "hotreload.batch", Err: errors.New("at least one candidate is required")}
	}

	totalStart := time.Now()
	r.mu.Lock()
	initialEng := r.engine
	initialGen := r.generation
	stage1Loaders := maps.Clone(r.loaders)
	r.mu.Unlock()

	report := HotReloadBatchReport{
		Schema:             HotReloadBatchSchema,
		EngineID:           initialEng.Spec().ID,
		BaselineGeneration: initialGen,
		WinnerIndex:        -1,
		WinnerGeneration:   initialGen,
		Results:            make([]HotReloadBatchItem, len(req.Candidates)),
	}

	defaultReloader := NewSourceKernelReloader(SourceKernelOptions{})
	prepared := slices.Clone(req.Candidates)
	compileErrs := make([]error, len(req.Candidates))
	compileMs := make([]float64, len(req.Candidates))

	maxConc := req.MaxConcurrency
	if maxConc <= 0 {
		maxConc = min(runtime.GOMAXPROCS(0), len(req.Candidates))
		if maxConc < 1 {
			maxConc = 1
		}
	}

	compileStart := time.Now()
	sem := make(chan struct{}, maxConc)
	var wg sync.WaitGroup
	for i, cand := range req.Candidates {
		if cand.Hook != nil || strings.TrimSpace(cand.ArtifactPath) != "" || strings.TrimSpace(cand.SourcePath) == "" {
			continue
		}
		loader := stage1Loaders[cand.Plane]
		if loader == nil && (cand.Plane == PlaneHardware || cand.Plane == PlaneDecoding) {
			loader = defaultReloader
		}
		pc, ok := loader.(Precompiler)
		if !ok {
			continue
		}
		wg.Add(1)
		go func(idx int, c HotReloadRequest, p Precompiler) {
			defer wg.Done()
			select {
			case sem <- struct{}{}:
				defer func() { <-sem }()
			case <-ctx.Done():
				compileErrs[idx] = ctx.Err()
				return
			}
			cStart := time.Now()
			binPath, _, err := p.Precompile(ctx, c)
			compileMs[idx] = elapsedMs(cStart)
			if err != nil {
				compileErrs[idx] = err
				return
			}
			next := c
			next.ArtifactPath = binPath
			next.SourcePath = ""
			if next.Provenance.Source == "" {
				next.Provenance.Source = c.SourcePath
			}
			prepared[idx] = next
		}(i, cand, pc)
	}
	wg.Wait()
	report.CompileWallMs = elapsedMs(compileStart)

	r.reloadMu.Lock()
	defer r.reloadMu.Unlock()

	now := time.Now().UTC().Format(time.RFC3339Nano)
	r.mu.Lock()
	prevEng := r.engine
	prevHooks := r.hooks
	prevGen := r.generation
	prevState := r.state
	prevStep := r.step
	prevComps := cloneComponentStates(r.components)
	var prevSlotRollbacks map[string]slotRollbackEntry
	if n := len(r.snapshots); n > 0 {
		prevSlotRollbacks = maps.Clone(r.snapshots[n-1].slotRollbacks)
	}
	loaders := maps.Clone(r.loaders)
	r.mu.Unlock()

	prevSpec := prevEng.Spec()
	report.EngineID = prevSpec.ID
	report.BaselineGeneration = prevGen
	report.WinnerGeneration = prevGen

	evalStart := time.Now()
	loadedCloses := make([]func() error, len(req.Candidates))
	defer func() {
		for _, fn := range loadedCloses {
			closeLoaded(fn)
		}
	}()

	states := make([]*batchCandidateState, len(req.Candidates))
	winnerIdx := -1
	winnerTau := 0.0
	usefulCount := 0
	var firstErr error

	for i, cand := range prepared {
		candStart := time.Now()
		receipt := HotReloadReceipt{
			Schema:             HotReloadSchema,
			Status:             HotReloadRejected,
			EngineID:           prevSpec.ID,
			ComponentID:        cand.ComponentID,
			Plane:              cand.Plane,
			PreviousGeneration: prevGen,
			Generation:         prevGen,
			OldSpecDigest:      prevEng.SpecDigest(),
			NewSpecDigest:      prevEng.SpecDigest(),
			Timestamp:          now,
		}
		recordErr := func(err error) {
			if firstErr == nil {
				firstErr = err
			}
			receipt.Reason = err.Error()
			receipt.Timing = &HotReloadTiming{
				CompileMs: compileMs[i],
				TotalMs:   compileMs[i] + elapsedMs(candStart),
			}
			report.Results[i] = HotReloadBatchItem{
				Index:   i,
				Receipt: receipt,
				Error:   err.Error(),
			}
		}

		if compileErrs[i] != nil {
			recordErr(compileErrs[i])
			if !req.ContinueOnError {
				break
			}
			continue
		}
		if strings.TrimSpace(cand.ComponentID) == "" {
			recordErr(&Error{Code: CodeInvalid, Op: "hotreload.batch", Err: errors.New("component_id is required")})
			if !req.ContinueOnError {
				break
			}
			continue
		}
		if !isSupportedPlane(cand.Plane) {
			recordErr(&Error{Code: CodeUnsupported, Op: "hotreload.batch", Err: fmt.Errorf("unsupported plane %q", cand.Plane)})
			if !req.ContinueOnError {
				break
			}
			continue
		}

		candidateSpec, err := buildCandidateSpec(prevSpec, cand)
		if err != nil {
			recordErr(err)
			if !req.ContinueOnError {
				break
			}
			continue
		}
		if err := enforceLockedCyberFloors(prevSpec.Cyber, candidateSpec.Cyber); err != nil {
			recordErr(err)
			if !req.ContinueOnError {
				break
			}
			continue
		}
		candidateEngine, err := (&Builder{spec: candidateSpec}).Build()
		if err != nil {
			recordErr(err)
			if !req.ContinueOnError {
				break
			}
			continue
		}

		candidateHooks := prevHooks
		artifactDigest := cand.Provenance.Digest
		var loadedClose, loadedCommit, loadedRollback func() error
		var loadedSlotName string
		var kernelParity *ParityReport
		if cand.Hook != nil {
			candidateHooks = mergeHooks(prevHooks, cand.Hook)
		} else {
			loader := loaders[cand.Plane]
			if loader == nil && (cand.SourcePath != "" || cand.ArtifactPath != "") &&
				(cand.Plane == PlaneHardware || cand.Plane == PlaneDecoding) {
				loader = defaultReloader
			}
			if loader != nil {
				loadStart := time.Now()
				loaded, err := loader.Load(ctx, cand, candidateSpec)
				if compileMs[i] == 0 {
					compileMs[i] = elapsedMs(loadStart)
				}
				if err != nil {
					recordErr(err)
					if !req.ContinueOnError {
						break
					}
					continue
				}
				loadedClose = loaded.Close
				loadedCommit = loaded.Commit
				loadedRollback = loaded.Rollback
				loadedSlotName = loaded.SlotName
				if kp := loaded.KernelParity; kp != nil {
					kernelParity = kp
					receipt.Parity = *kp
					receipt.Parity.PopulateAssessments()
					if !kp.Passed {
						closeLoaded(loadedClose)
						receipt.Status = HotReloadRolledBack
						receipt.AutoRolledBack = true
						receipt.RollbackGeneration = prevGen
						receipt.Generation = prevGen
						receipt.Reason = kp.Reason
						receipt.Timing = &HotReloadTiming{
							CompileMs: compileMs[i],
							TotalMs:   compileMs[i] + elapsedMs(candStart),
						}
						report.Results[i] = HotReloadBatchItem{
							Index:   i,
							Receipt: receipt,
						}
						continue
					}
				}
				if loaded.Hooks != nil {
					candidateHooks = mergeHooks(prevHooks, loaded.Hooks)
				}
				if loaded.ArtifactDigest != "" {
					artifactDigest = loaded.ArtifactDigest
				}
				if loaded.Component.ID != "" {
					candidateSpec = upsertComponent(candidateSpec, loaded.Component)
					if err := enforceLockedCyberFloors(prevSpec.Cyber, candidateSpec.Cyber); err != nil {
						closeLoaded(loadedClose)
						recordErr(err)
						if !req.ContinueOnError {
							break
						}
						continue
					}
					candidateEngine, err = (&Builder{spec: candidateSpec}).Build()
					if err != nil {
						closeLoaded(loadedClose)
						recordErr(err)
						if !req.ContinueOnError {
							break
						}
						continue
					}
				}
			}
		}
		loadedCloses[i] = loadedClose
		receipt.NewSpecDigest = candidateEngine.SpecDigest()
		receipt.ArtifactDigest = artifactDigest

		prompts := defaultProbePrompts(cand.ProbePrompts)
		baseline, oracleDigest, baselineCached, baselineEvalMs, err := r.getOrRunBaselineProbe(
			ctx, prevEng, prevHooks, prevState, prevStep, prevGen, prompts,
		)
		if err != nil {
			closeLoaded(loadedClose)
			loadedCloses[i] = nil
			recordErr(err)
			if !req.ContinueOnError {
				break
			}
			continue
		}
		if baselineCached {
			report.BaselineCached = true
		}

		probeStart := time.Now()
		candidateMetrics, candidateDigest, err := runProbeSuite(ctx, candidateEngine, candidateHooks, prevState, prevStep, prevGen+1, prompts)
		candidateEvalMs := elapsedMs(probeStart)
		if err != nil {
			closeLoaded(loadedClose)
			loadedCloses[i] = nil
			recordErr(err)
			if !req.ContinueOnError {
				break
			}
			continue
		}

		receipt.Baseline = baseline
		receipt.Candidate = candidateMetrics
		receipt.Parity = ParityReport{
			Checked:         cand.RequireParity || (kernelParity != nil && kernelParity.Checked),
			Passed:          true,
			OracleDigest:    oracleDigest,
			CandidateDigest: candidateDigest,
		}
		if kernelParity != nil {
			receipt.Parity.KernelProbes = kernelParity.KernelProbes
			receipt.Parity.KernelMatched = kernelParity.KernelMatched
		}
		if cand.RequireParity && candidateDigest != oracleDigest {
			receipt.Parity.Passed = false
			receipt.Parity.MaxDiff = 1.0
			receipt.Parity.Reason = "candidate output digest mismatch"
			receipt.Status = HotReloadRejected
			receipt.Reason = receipt.Parity.Reason
		}
		receipt.Parity.PopulateAssessments()

		tol := cand.RegressionTolerancePct
		if tol <= 0 {
			tol = defaultRegressionTolPct
		}
		receipt.Delta = computeMetricDelta(baseline, candidateMetrics, tol)
		parityOK := !cand.RequireParity || receipt.Parity.Passed
		if cand.RollbackOnRegression && receipt.Delta.Verdict == VerdictRegressed && parityOK {
			receipt.Status = HotReloadRolledBack
			receipt.AutoRolledBack = true
			receipt.RollbackGeneration = prevGen
			receipt.Reason = fmt.Sprintf("auto-rolled back due to regression (tau_delta_pct=%.2f%% > %.2f%%)", receipt.Delta.TauDeltaPct, tol)
		}
		receipt.Timing = &HotReloadTiming{
			CompileMs:       compileMs[i],
			BaselineEvalMs:  baselineEvalMs,
			CandidateEvalMs: candidateEvalMs,
			TotalMs:         compileMs[i] + elapsedMs(candStart),
			BaselineCached:  baselineCached,
		}

		if parityOK && receipt.Delta.Verdict == VerdictImproved {
			usefulCount++
		}

		eligible := parityOK && receipt.Delta.Verdict != VerdictRegressed && !cand.DryRun
		betterCandidate := winnerIdx == -1 ||
			(req.SelectBest && candidateMetrics.TauMsPerTok > 0 && (winnerTau <= 0 || candidateMetrics.TauMsPerTok < winnerTau))
		if eligible && betterCandidate {
			winnerIdx = i
			winnerTau = candidateMetrics.TauMsPerTok
		}

		states[i] = &batchCandidateState{
			engine:         candidateEngine,
			hooks:          candidateHooks,
			spec:           candidateSpec,
			req:            cand,
			artifactDigest: artifactDigest,
			commit:         loadedCommit,
			rollback:       loadedRollback,
			slotName:       loadedSlotName,
		}
		report.Results[i] = HotReloadBatchItem{
			Index:   i,
			Receipt: receipt,
		}
	}

	if (req.ContinueOnError || firstErr == nil) && winnerIdx >= 0 && states[winnerIdx] != nil {
		win := states[winnerIdx]
		if win.commit != nil {
			if err := win.commit(); err != nil {
				closeLoaded(loadedCloses[winnerIdx])
				loadedCloses[winnerIdx] = nil
				report.Results[winnerIdx].Receipt.Status = HotReloadRejected
				report.Results[winnerIdx].Receipt.Reason = fmt.Sprintf("commit loaded component: %v", err)
				report.Results[winnerIdx].Error = err.Error()
				if firstErr == nil {
					firstErr = &Error{Code: CodeConflict, Op: "hotreload.batch.commit", Err: err}
				}
				winnerIdx = -1
			}
		}
	}

	if (req.ContinueOnError || firstErr == nil) && winnerIdx >= 0 && states[winnerIdx] != nil {
		winnerClose := loadedCloses[winnerIdx]
		loadedCloses[winnerIdx] = nil
		win := states[winnerIdx]
		newGen := prevGen + 1
		newComps := updateComponentStates(prevComps, win.spec.Components, win.req.Plane, win.req.ComponentID, newGen, win.artifactDigest, now)
		newSlotRollbacks := maps.Clone(prevSlotRollbacks)
		if win.slotName != "" && win.rollback != nil {
			if newSlotRollbacks == nil {
				newSlotRollbacks = make(map[string]slotRollbackEntry, 1)
			}
			newSlotRollbacks[win.slotName] = slotRollbackEntry{generation: newGen, fn: win.rollback}
		}
		newSnap := runnerSnapshot{
			generation:    newGen,
			engine:        win.engine,
			hooks:         win.hooks,
			components:    cloneComponentStates(newComps),
			slotRollbacks: newSlotRollbacks,
			loadedClose:   winnerClose,
		}

		report.Results[winnerIdx].Receipt.Status = HotReloadApplied
		report.Results[winnerIdx].Receipt.Generation = newGen
		report.Results[winnerIdx].Receipt.Reason = ""
		report.WinnerIndex = winnerIdx
		report.WinnerGeneration = newGen

		var evictedCloses []func() error
		r.mu.Lock()
		r.engine = win.engine
		r.hooks = win.hooks
		r.generation = newGen
		r.components = newComps
		r.snapshots, evictedCloses = appendSnapshotRing(r.snapshots, newSnap)
		r.history = appendHistoryRing(r.history, report.Results[winnerIdx].Receipt)
		clear(r.baselineCache)
		r.mu.Unlock()
		for _, fn := range evictedCloses {
			closeLoaded(fn)
		}
	}

	for i := range report.Results {
		if i != winnerIdx && report.Results[i].Error == "" && report.Results[i].Receipt.Schema != "" {
			if report.Results[i].Receipt.Status != HotReloadRolledBack {
				report.Results[i].Receipt.Status = HotReloadRejected
			}
			if report.Results[i].Receipt.Reason == "" {
				report.Results[i].Receipt.Reason = "not selected as batch winner"
			}
		}
	}

	report.EvalWallMs = elapsedMs(evalStart)
	report.TotalWallMs = elapsedMs(totalStart)
	if report.TotalWallMs > 0 {
		report.CandidatesPerSec = float64(len(req.Candidates)) / (report.TotalWallMs / 1000.0)
	}
	report.UsefulProgressRate = float64(usefulCount) / float64(len(req.Candidates))

	if !req.ContinueOnError && firstErr != nil {
		return report, firstErr
	}
	return report, nil
}

func defaultProbePrompts(prompts []string) []string {
	if len(prompts) > 0 {
		return prompts
	}
	return []string{
		"probe-1: summarize kv cache state",
		"probe-2: verify deterministic decode",
		"probe-3: check latency envelope",
	}
}

func baselineCacheKey(gen int, specDigest string, prompts []string) string {
	h := sha256.New()
	for _, p := range prompts {
		h.Write([]byte(p))
		h.Write([]byte{0})
	}
	return fmt.Sprintf("%d|%s|%s", gen, specDigest, hex.EncodeToString(h.Sum(nil)))
}

func (r *Runner) getOrRunBaselineProbe(
	ctx context.Context,
	eng Engine,
	hooks Hooks,
	state ControlState,
	step int,
	gen int,
	prompts []string,
) (EvalMetrics, string, bool, float64, error) {
	key := baselineCacheKey(gen, eng.SpecDigest(), prompts)
	r.mu.Lock()
	if cached, ok := r.baselineCache[key]; ok {
		r.mu.Unlock()
		return cached.metrics, cached.oracleDigest, true, 0, nil
	}
	r.mu.Unlock()

	start := time.Now()
	baseline, oracleDigest, err := runProbeSuite(ctx, eng, hooks, state, step, gen, prompts)
	evalMs := elapsedMs(start)
	if err != nil {
		return EvalMetrics{}, "", false, evalMs, err
	}

	r.mu.Lock()
	if r.generation == gen {
		if r.baselineCache == nil {
			r.baselineCache = make(map[string]cachedBaselineProbe)
		}
		if _, exists := r.baselineCache[key]; !exists && len(r.baselineCache) >= maxBaselineCacheEntries {
			for k := range r.baselineCache {
				delete(r.baselineCache, k)
				break
			}
		}
		r.baselineCache[key] = cachedBaselineProbe{
			metrics:      baseline,
			oracleDigest: oracleDigest,
		}
	}
	r.mu.Unlock()
	return baseline, oracleDigest, false, evalMs, nil
}

func elapsedMs(start time.Time) float64 {
	return float64(time.Since(start).Microseconds()) / 1000.0
}

func buildCandidateSpec(base EngineSpec, req HotReloadRequest) (EngineSpec, error) {
	s := cloneEngineSpec(base)
	comp := Component{
		ID:         req.ComponentID,
		Plane:      req.Plane,
		Config:     maps.Clone(req.Config),
		Provenance: req.Provenance,
	}
	for _, existing := range s.Components {
		if existing.Plane == req.Plane && existing.ID == req.ComponentID {
			comp.Compatibility = existing.Compatibility
			comp.Requires = slices.Clone(existing.Requires)
			comp.Provides = slices.Clone(existing.Provides)
			if len(req.Config) == 0 {
				comp.Config = maps.Clone(existing.Config)
			} else {
				merged := maps.Clone(existing.Config)
				if merged == nil {
					merged = make(map[string]string, len(req.Config))
				}
				maps.Copy(merged, req.Config)
				comp.Config = merged
			}
			if req.Provenance == (Provenance{}) {
				comp.Provenance = existing.Provenance
			}
			break
		}
	}
	s = upsertComponent(s, comp)

	if req.Plane == PlaneCyber && len(req.Config) > 0 {
		if v, ok := req.Config["tenant_isolation"]; ok {
			s.Cyber.TenantIsolation = parseConfigBool(v)
		}
		if v, ok := req.Config["zero_egress"]; ok {
			s.Cyber.ZeroEgress = parseConfigBool(v)
		}
		if v, ok := req.Config["signed_receipts"]; ok {
			s.Cyber.SignedReceipts = parseConfigBool(v)
		}
		if v, ok := req.Config["quarantine_enabled"]; ok {
			s.Cyber.QuarantineEnabled = parseConfigBool(v)
		}
		if v, ok := req.Config["locked_floors"]; ok {
			if strings.TrimSpace(v) == "" {
				s.Cyber.LockedFloors = nil
			} else {
				parts := strings.Split(v, ",")
				floors := make([]string, 0, len(parts))
				for _, p := range parts {
					if trimmed := strings.TrimSpace(p); trimmed != "" {
						floors = append(floors, trimmed)
					}
				}
				s.Cyber.LockedFloors = floors
			}
		}
	}
	return s, nil
}

func parseConfigBool(v string) bool {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "1", "true", "yes", "on":
		return true
	default:
		return false
	}
}

func enforceLockedCyberFloors(prev, next CyberPolicy) error {
	for _, floor := range prev.LockedFloors {
		if !slices.Contains(next.LockedFloors, floor) {
			return &Error{
				Code: CodePolicyViolation,
				Op:   "cyber.floor",
				Err:  fmt.Errorf("cannot drop locked floor %q", floor),
			}
		}
	}
	if prev.TenantIsolation && !next.TenantIsolation {
		return &Error{Code: CodePolicyViolation, Op: "cyber.floor", Err: errors.New("cannot disable TenantIsolation")}
	}
	if prev.ZeroEgress && !next.ZeroEgress {
		return &Error{Code: CodePolicyViolation, Op: "cyber.floor", Err: errors.New("cannot disable ZeroEgress")}
	}
	if prev.SignedReceipts && !next.SignedReceipts {
		return &Error{Code: CodePolicyViolation, Op: "cyber.floor", Err: errors.New("cannot disable SignedReceipts")}
	}
	if prev.QuarantineEnabled && !next.QuarantineEnabled && slices.Contains(prev.LockedFloors, "quarantine") {
		return &Error{Code: CodePolicyViolation, Op: "cyber.floor", Err: errors.New("cannot disable QuarantineEnabled")}
	}
	return nil
}

func upsertComponent(s EngineSpec, comp Component) EngineSpec {
	for i, c := range s.Components {
		if c.Plane == comp.Plane && c.ID == comp.ID {
			s.Components[i] = comp
			return s
		}
	}
	s.Components = append(s.Components, comp)
	return s
}

func mergeHooks(base Hooks, overlay *Hooks) Hooks {
	if overlay == nil {
		return base
	}
	out := base
	if overlay.AdmitCyber != nil {
		out.AdmitCyber = overlay.AdmitCyber
	}
	if overlay.Schedule != nil {
		out.Schedule = overlay.Schedule
	}
	if overlay.DecodeStep != nil {
		out.DecodeStep = overlay.DecodeStep
	}
	if overlay.DecodeStream != nil {
		out.DecodeStream = overlay.DecodeStream
	}
	if overlay.ControlTick != nil {
		out.ControlTick = overlay.ControlTick
	}
	if overlay.CountTokens != nil {
		out.CountTokens = overlay.CountTokens
	}
	return out
}

func runProbeSuite(
	ctx context.Context,
	eng Engine,
	hooks Hooks,
	state ControlState,
	step int,
	gen int,
	prompts []string,
) (EvalMetrics, string, error) {
	var (
		sumTau      float64
		sumTTFT     float64
		sumKV       float64
		sumLatency  float64
		outputs     strings.Builder
		localState  = state
		localStep   = step
		sampleCount = len(prompts)
	)
	for i, prompt := range prompts {
		req := TurnRequest{
			SessionID: fmt.Sprintf("hotreload-probe-%d", i),
			TenantID:  "hotreload-probe",
			Prompt:    prompt,
			MaxTokens: 16,
		}
		start := time.Now()
		receipt, nextState, err := runTurnWithSnapshot(ctx, eng, hooks, localState, localStep+1, gen, req, nil)
		elapsedMs := float64(time.Since(start).Microseconds()) / 1000.0
		if err != nil {
			return EvalMetrics{}, "", err
		}
		localState = nextState
		localStep++
		sumTau += receipt.Decode.TauMsPerTok
		sumTTFT += receipt.Decode.TTFTMs
		sumKV += receipt.Decode.KVPressure
		sumLatency += elapsedMs
		outputs.WriteString(receipt.Decode.Text)
		outputs.WriteByte('\n')
	}

	metrics := EvalMetrics{Samples: sampleCount}
	if sampleCount > 0 {
		n := float64(sampleCount)
		metrics.TauMsPerTok = sumTau / n
		metrics.TTFTMs = sumTTFT / n
		metrics.KVPressure = sumKV / n
		metrics.LatencyMs = sumLatency / n
		if metrics.TauMsPerTok > 0 {
			metrics.TokensPerSec = 1000.0 / metrics.TauMsPerTok
		}
	}
	sum := sha256.Sum256([]byte(outputs.String()))
	return metrics, "sha256:" + hex.EncodeToString(sum[:]), nil
}

func computeMetricDelta(baseline, candidate EvalMetrics, tolPct float64) MetricDelta {
	delta := MetricDelta{
		SpeedupX: 1.0,
		Verdict:  VerdictNeutral,
	}
	if candidate.TauMsPerTok > 0 && baseline.TauMsPerTok > 0 {
		delta.SpeedupX = baseline.TauMsPerTok / candidate.TauMsPerTok
	}
	if baseline.TauMsPerTok > 0 {
		delta.TauDeltaPct = ((candidate.TauMsPerTok - baseline.TauMsPerTok) / baseline.TauMsPerTok) * 100.0
	}
	if baseline.TTFTMs > 0 {
		delta.TTFTDeltaPct = ((candidate.TTFTMs - baseline.TTFTMs) / baseline.TTFTMs) * 100.0
	}
	if delta.TauDeltaPct > tolPct {
		delta.Verdict = VerdictRegressed
	} else if delta.TauDeltaPct < -tolPct {
		delta.Verdict = VerdictImproved
	}
	return delta
}

func updateComponentStates(
	prev []ComponentState,
	specComps []Component,
	plane EnginePlane,
	compID string,
	gen int,
	artifactDigest string,
	now string,
) []ComponentState {
	prevMap := make(map[string]ComponentState, len(prev))
	for _, cs := range prev {
		prevMap[string(cs.Plane)+"/"+cs.ID] = cs
	}
	out := make([]ComponentState, len(specComps))
	for i, c := range specComps {
		key := string(c.Plane) + "/" + c.ID
		if c.Plane == plane && c.ID == compID {
			digest := artifactDigest
			if digest == "" {
				digest = c.Provenance.Digest
			}
			out[i] = ComponentState{
				Component:      c,
				Generation:     gen,
				ArtifactDigest: digest,
				UpdatedAt:      now,
			}
			continue
		}
		if old, ok := prevMap[key]; ok {
			old.Component = c
			out[i] = old
			continue
		}
		out[i] = ComponentState{
			Component:      c,
			Generation:     gen,
			ArtifactDigest: c.Provenance.Digest,
			UpdatedAt:      now,
		}
	}
	return out
}

func cloneComponentStates(in []ComponentState) []ComponentState {
	out := slices.Clone(in)
	for i := range out {
		out[i].Requires = slices.Clone(out[i].Requires)
		out[i].Provides = slices.Clone(out[i].Provides)
		out[i].Config = maps.Clone(out[i].Config)
	}
	return out
}

func appendHistoryRing(history []HotReloadReceipt, receipt HotReloadReceipt) []HotReloadReceipt {
	history = append(history, receipt)
	if len(history) > maxHotReloadHistory {
		history = slices.Clone(history[len(history)-maxHotReloadHistory:])
	}
	return history
}

func appendSnapshotRing(snapshots []runnerSnapshot, snap runnerSnapshot) ([]runnerSnapshot, []func() error) {
	snapshots = append(snapshots, snap)
	var evicted []func() error
	if len(snapshots) > maxRunnerSnapshots {
		drop := len(snapshots) - maxRunnerSnapshots
		for _, s := range snapshots[:drop] {
			if s.loadedClose != nil {
				evicted = append(evicted, s.loadedClose)
			}
		}
		snapshots = slices.Clone(snapshots[drop:])
	}
	return snapshots, evicted
}

func closeLoaded(fn func() error) {
	if fn != nil {
		_ = fn()
	}
}
