package climb

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

const HotReloadClimbSchema = "fak.engine.hotreload.climb/v1alpha1"

type HotReloadCandidate struct {
	Name           string                `json:"name"`
	ComponentID    string                `json:"component_id,omitempty"`
	Plane          enginekit.EnginePlane `json:"plane,omitempty"`
	SourcePath     string                `json:"source_path,omitempty"`
	ArtifactPath   string                `json:"artifact_path,omitempty"`
	Toolchain      string                `json:"toolchain,omitempty"`
	BuildCmd       []string              `json:"build_cmd,omitempty"`
	Config         map[string]string     `json:"config,omitempty"`
	KernelName     string                `json:"kernel_name,omitempty"`
	OpFamily       string                `json:"op_family,omitempty"`
	Arch           string                `json:"arch,omitempty"`
	Disasm         string                `json:"disasm,omitempty"`
	RegCount       int                   `json:"reg_count,omitempty"`
	LocalSizeBytes int                   `json:"local_size_bytes,omitempty"`
	Cost           float64               `json:"cost,omitempty"`
}

type HotReloadClimbConfig struct {
	ComponentID            string                `json:"component_id"`
	Plane                  enginekit.EnginePlane `json:"plane"`
	BaselineSourcePath     string                `json:"baseline_source_path,omitempty"`
	Candidates             []HotReloadCandidate  `json:"candidates"`
	ProbePrompts           []string              `json:"probe_prompts,omitempty"`
	RegressionTolerancePct float64               `json:"regression_tolerance_pct,omitempty"`
	Tournament             bool                  `json:"tournament,omitempty"`
	MaxConcurrency         int                   `json:"max_concurrency,omitempty"`
	ContinueOnError        bool                  `json:"continue_on_error,omitempty"`
	PriorScorer            PriorScorer           `json:"-"`
	StaticGate             StaticGate            `json:"-"`
	WinnerPairSink         WinnerPairSink        `json:"-"`
	ContextSpec            *ContextSpec          `json:"context_spec,omitempty"`
	AllowPreflightOverride bool                  `json:"allow_preflight_override,omitempty"`
}

type HotReloadRungResult struct {
	Rung           int                        `json:"rung"`
	Name           string                     `json:"name"`
	Receipt        enginekit.HotReloadReceipt `json:"receipt"`
	PriorScore     *PriorScore                `json:"prior_score,omitempty"`
	StaticRejected bool                       `json:"static_rejected,omitempty"`
	StaticFindings []string                   `json:"static_findings,omitempty"`
	Kept           bool                       `json:"kept"`
}

type HotReloadClimbReport struct {
	Schema              string                `json:"schema"`
	EngineID            string                `json:"engine_id"`
	BaselineGeneration  int                   `json:"baseline_generation"`
	BestGeneration      int                   `json:"best_generation"`
	BaselineTauMs       float64               `json:"baseline_tau_ms"`
	BestTauMs           float64               `json:"best_tau_ms"`
	OverallSpeedupX     float64               `json:"overall_speedup_x"`
	KeptRungs           int                   `json:"kept_rungs"`
	RejectedRungs       int                   `json:"rejected_rungs"`
	StaticRejectedRungs int                   `json:"static_rejected_rungs,omitempty"`
	RolledBackRungs     int                   `json:"rolled_back_rungs"`
	FailedRungs         int                   `json:"failed_rungs"`
	TotalWallMs         float64               `json:"total_wall_ms"`
	CompileWallMs       float64               `json:"compile_wall_ms"`
	EvalWallMs          float64               `json:"eval_wall_ms"`
	CandidatesPerSec    float64               `json:"candidates_per_sec"`
	UsefulProgressRate  float64               `json:"useful_progress_rate"`
	Preflight           *PreflightReport      `json:"preflight,omitempty"`
	Rungs               []HotReloadRungResult `json:"rungs"`
}

func RunHotReloadClimb(ctx context.Context, r *enginekit.Runner, cfg HotReloadClimbConfig) (HotReloadClimbReport, error) {
	if r == nil {
		return HotReloadClimbReport{}, errors.New("climb: runner is nil")
	}
	if err := ctx.Err(); err != nil {
		return HotReloadClimbReport{}, err
	}

	totalStart := time.Now()
	inv := r.Components()

	var contextSpec ContextSpec
	if cfg.ContextSpec != nil {
		contextSpec = *cfg.ContextSpec
	} else {
		contextSpec = inferContextSpecFromHotReload(r, cfg)
	}
	preflight := EvaluateContext(contextSpec)
	if preflight.Verdict != VerdictProceed && !cfg.AllowPreflightOverride {
		return HotReloadClimbReport{
			Schema:    HotReloadClimbSchema,
			EngineID:  inv.EngineID,
			Preflight: &preflight,
		}, fmt.Errorf("climb: context preflight %s: %s", preflight.Verdict, preflight.Summary)
	}

	baselineGen := inv.Generation
	baselineTauMs := 0.0

	if strings.TrimSpace(cfg.BaselineSourcePath) != "" {
		baseRec, err := r.HotReload(ctx, enginekit.HotReloadRequest{
			ComponentID:  cfg.ComponentID,
			Plane:        cfg.Plane,
			SourcePath:   cfg.BaselineSourcePath,
			ProbePrompts: cfg.ProbePrompts,
		})
		if err != nil {
			return HotReloadClimbReport{}, fmt.Errorf("climb: seed baseline: %w", err)
		}
		if baseRec.Status != enginekit.HotReloadApplied {
			return HotReloadClimbReport{}, fmt.Errorf("climb: seed baseline status %s: %s", baseRec.Status, baseRec.Reason)
		}
		baselineGen = baseRec.Generation
		baselineTauMs = baseRec.Candidate.TauMsPerTok
	}

	report := HotReloadClimbReport{
		Schema:             HotReloadClimbSchema,
		EngineID:           inv.EngineID,
		BaselineGeneration: baselineGen,
		BestGeneration:     baselineGen,
		BaselineTauMs:      baselineTauMs,
		BestTauMs:          baselineTauMs,
		OverallSpeedupX:    1.0,
		Preflight:          &preflight,
		Rungs:              make([]HotReloadRungResult, 0, len(cfg.Candidates)),
	}

	type scheduledHotReload struct {
		cand       HotReloadCandidate
		priorScore *PriorScore
		origIdx    int
	}
	ordered := make([]scheduledHotReload, len(cfg.Candidates))
	for i, cand := range cfg.Candidates {
		fallbackName := fmt.Sprintf("rung-%d", i+1)
		ordered[i] = scheduledHotReload{cand: cand, origIdx: i}
		if cfg.PriorScorer != nil {
			ps, err := cfg.PriorScorer.Score(ctx, priorCandidateFromHotReloadCandidate(cand, fallbackName))
			if err != nil {
				return report, fmt.Errorf("climb: prior score candidate %q: %w", fallbackName, err)
			}
			psCopy := ps
			ordered[i].priorScore = &psCopy
		}
	}
	if cfg.PriorScorer != nil && len(ordered) > 1 {
		sort.SliceStable(ordered, func(i, j int) bool {
			si := ordered[i].priorScore.EffectiveScore()
			sj := ordered[j].priorScore.EffectiveScore()
			if si != sj {
				return si > sj
			}
			return ordered[i].origIdx < ordered[j].origIdx
		})
	}
	orderedCandidates := make([]HotReloadCandidate, len(ordered))
	orderedPriors := make([]*PriorScore, len(ordered))
	for i, entry := range ordered {
		orderedCandidates[i] = entry.cand
		orderedPriors[i] = entry.priorScore
	}
	cfg.Candidates = orderedCandidates

	if cfg.Tournament {
		return runTournamentClimb(ctx, r, cfg, orderedPriors, report, totalStart)
	}

	hw := r.Engine().Spec().Hardware
	backend := hw.Backend
	defaultArch := hw.Device

	prevKernel := "baseline"
	prevDisasm := ""
	evalStart := time.Now()
	for i, cand := range cfg.Candidates {
		compID := cand.ComponentID
		if compID == "" {
			compID = cfg.ComponentID
		}
		plane := cand.Plane
		if plane == "" {
			plane = cfg.Plane
		}
		name := cand.Name
		if name == "" {
			name = fmt.Sprintf("rung-%d", i+1)
		}

		if cfg.StaticGate != nil {
			sgRes, err := cfg.StaticGate.Check(ctx, staticCheckInputFromHotReloadCandidate(cand, name))
			if err != nil {
				if !cfg.ContinueOnError {
					return report, fmt.Errorf("climb: static gate rung %d (%s): %w", i+1, name, err)
				}
				report.FailedRungs++
				report.RejectedRungs++
				report.StaticRejectedRungs++
				report.Rungs = append(report.Rungs, HotReloadRungResult{
					Rung: i + 1,
					Name: name,
					Receipt: enginekit.HotReloadReceipt{
						ComponentID: compID,
						Plane:       plane,
						Status:      enginekit.HotReloadRejected,
						Reason:      err.Error(),
					},
					PriorScore:     orderedPriors[i],
					StaticRejected: true,
					Kept:           false,
				})
				continue
			}
			if !sgRes.Passed {
				reason := sgRes.Reason
				if reason == "" {
					reason = "rejected by static gate"
				}
				report.RejectedRungs++
				report.StaticRejectedRungs++
				report.Rungs = append(report.Rungs, HotReloadRungResult{
					Rung: i + 1,
					Name: name,
					Receipt: enginekit.HotReloadReceipt{
						ComponentID: compID,
						Plane:       plane,
						Status:      enginekit.HotReloadRejected,
						Reason:      reason,
					},
					PriorScore:     orderedPriors[i],
					StaticRejected: true,
					StaticFindings: sgRes.Findings,
					Kept:           false,
				})
				continue
			}
		}

		rec, err := r.HotReload(ctx, enginekit.HotReloadRequest{
			ComponentID:            compID,
			Plane:                  plane,
			SourcePath:             cand.SourcePath,
			ArtifactPath:           cand.ArtifactPath,
			Toolchain:              cand.Toolchain,
			BuildCmd:               cand.BuildCmd,
			Config:                 cand.Config,
			ProbePrompts:           cfg.ProbePrompts,
			RequireParity:          true,
			RollbackOnRegression:   true,
			RegressionTolerancePct: cfg.RegressionTolerancePct,
		})
		if err != nil {
			if !cfg.ContinueOnError {
				return report, fmt.Errorf("climb: rung %d (%s): %w", i+1, name, err)
			}
			report.FailedRungs++
			report.RejectedRungs++
			report.Rungs = append(report.Rungs, HotReloadRungResult{
				Rung: i + 1,
				Name: name,
				Receipt: enginekit.HotReloadReceipt{
					ComponentID: compID,
					Plane:       plane,
					Status:      enginekit.HotReloadRejected,
					Reason:      err.Error(),
				},
				PriorScore: orderedPriors[i],
				Kept:       false,
			})
			continue
		}

		if report.BaselineTauMs == 0 && rec.Baseline.TauMsPerTok > 0 {
			report.BaselineTauMs = rec.Baseline.TauMsPerTok
			if report.BestTauMs == 0 {
				report.BestTauMs = rec.Baseline.TauMsPerTok
			}
		}

		prevTau := report.BestTauMs
		if prevTau == 0 {
			prevTau = rec.Baseline.TauMsPerTok
		}
		kept := rec.Status == enginekit.HotReloadApplied
		switch rec.Status {
		case enginekit.HotReloadApplied:
			report.KeptRungs++
			report.BestGeneration = rec.Generation
			if rec.Candidate.TauMsPerTok > 0 {
				report.BestTauMs = rec.Candidate.TauMsPerTok
			}
			kernelAfter := cand.KernelName
			if kernelAfter == "" {
				kernelAfter = name
			}
			if cfg.WinnerPairSink != nil {
				pair := buildHotReloadWinnerPair(name, cand, orderedPriors[i], prevKernel, kernelAfter, prevDisasm, backend, defaultArch, prevTau, rec)
				if err := cfg.WinnerPairSink.RecordWinnerPair(ctx, pair); err != nil {
					return report, fmt.Errorf("climb: record winner pair %d (%s): %w", i+1, name, err)
				}
			}
			prevKernel = kernelAfter
			prevDisasm = cand.Disasm
		case enginekit.HotReloadRejected:
			report.RejectedRungs++
		case enginekit.HotReloadRolledBack:
			report.RolledBackRungs++
		}

		report.Rungs = append(report.Rungs, HotReloadRungResult{
			Rung:       i + 1,
			Name:       name,
			Receipt:    rec,
			PriorScore: orderedPriors[i],
			Kept:       kept,
		})
	}
	report.EvalWallMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
	finalizeClimbMetrics(&report, len(cfg.Candidates), totalStart)

	return report, nil
}

func runTournamentClimb(ctx context.Context, r *enginekit.Runner, cfg HotReloadClimbConfig, priors []*PriorScore, report HotReloadClimbReport, totalStart time.Time) (HotReloadClimbReport, error) {
	if len(cfg.Candidates) == 0 {
		finalizeClimbMetrics(&report, 0, totalStart)
		return report, nil
	}

	reqs := make([]enginekit.HotReloadRequest, 0, len(cfg.Candidates))
	admittedIdx := make([]int, 0, len(cfg.Candidates))
	for i, cand := range cfg.Candidates {
		compID := cand.ComponentID
		if compID == "" {
			compID = cfg.ComponentID
		}
		plane := cand.Plane
		if plane == "" {
			plane = cfg.Plane
		}
		name := cand.Name
		if name == "" {
			name = fmt.Sprintf("rung-%d", i+1)
		}
		if cfg.StaticGate != nil {
			sgRes, err := cfg.StaticGate.Check(ctx, staticCheckInputFromHotReloadCandidate(cand, name))
			if err != nil {
				if !cfg.ContinueOnError {
					return report, fmt.Errorf("climb: static gate rung %d (%s): %w", i+1, name, err)
				}
				report.FailedRungs++
				report.RejectedRungs++
				report.StaticRejectedRungs++
				report.Rungs = append(report.Rungs, HotReloadRungResult{
					Rung: i + 1,
					Name: name,
					Receipt: enginekit.HotReloadReceipt{
						ComponentID: compID,
						Plane:       plane,
						Status:      enginekit.HotReloadRejected,
						Reason:      err.Error(),
					},
					PriorScore:     priors[i],
					StaticRejected: true,
					Kept:           false,
				})
				continue
			}
			if !sgRes.Passed {
				reason := sgRes.Reason
				if reason == "" {
					reason = "rejected by static gate"
				}
				report.RejectedRungs++
				report.StaticRejectedRungs++
				report.Rungs = append(report.Rungs, HotReloadRungResult{
					Rung: i + 1,
					Name: name,
					Receipt: enginekit.HotReloadReceipt{
						ComponentID: compID,
						Plane:       plane,
						Status:      enginekit.HotReloadRejected,
						Reason:      reason,
					},
					PriorScore:     priors[i],
					StaticRejected: true,
					StaticFindings: sgRes.Findings,
					Kept:           false,
				})
				continue
			}
		}
		admittedIdx = append(admittedIdx, i)
		reqs = append(reqs, enginekit.HotReloadRequest{
			ComponentID:            compID,
			Plane:                  plane,
			SourcePath:             cand.SourcePath,
			ArtifactPath:           cand.ArtifactPath,
			Toolchain:              cand.Toolchain,
			BuildCmd:               cand.BuildCmd,
			Config:                 cand.Config,
			ProbePrompts:           cfg.ProbePrompts,
			RequireParity:          true,
			RollbackOnRegression:   true,
			RegressionTolerancePct: cfg.RegressionTolerancePct,
		})
	}

	if len(reqs) == 0 {
		finalizeClimbMetrics(&report, len(cfg.Candidates), totalStart)
		return report, nil
	}

	batchReport, err := r.HotReloadBatch(ctx, enginekit.HotReloadBatchRequest{
		Candidates:      reqs,
		MaxConcurrency:  cfg.MaxConcurrency,
		ContinueOnError: cfg.ContinueOnError,
		SelectBest:      true,
	})
	if err != nil {
		return report, fmt.Errorf("climb: tournament: %w", err)
	}

	report.CompileWallMs = batchReport.CompileWallMs
	report.EvalWallMs = batchReport.EvalWallMs
	if batchReport.WinnerIndex >= 0 {
		report.BestGeneration = batchReport.WinnerGeneration
	}

	hw := r.Engine().Spec().Hardware
	backend := hw.Backend
	defaultArch := hw.Device

	for _, item := range batchReport.Results {
		origPos := item.Index
		if item.Index >= 0 && item.Index < len(admittedIdx) {
			origPos = admittedIdx[item.Index]
		}
		name := fmt.Sprintf("rung-%d", origPos+1)
		var cand HotReloadCandidate
		var prior *PriorScore
		if origPos >= 0 && origPos < len(cfg.Candidates) {
			cand = cfg.Candidates[origPos]
			if cand.Name != "" {
				name = cand.Name
			}
			prior = priors[origPos]
		}
		rec := item.Receipt
		kept := false
		if item.Error != "" {
			report.FailedRungs++
			report.RejectedRungs++
			if rec.Status == "" {
				rec.Status = enginekit.HotReloadRejected
				rec.Reason = item.Error
			}
		} else {
			if report.BaselineTauMs == 0 && rec.Baseline.TauMsPerTok > 0 {
				report.BaselineTauMs = rec.Baseline.TauMsPerTok
				if report.BestTauMs == 0 {
					report.BestTauMs = rec.Baseline.TauMsPerTok
				}
			}
			prevTau := report.BaselineTauMs
			if prevTau == 0 {
				prevTau = rec.Baseline.TauMsPerTok
			}
			kept = item.Index == batchReport.WinnerIndex && rec.Status == enginekit.HotReloadApplied
			switch rec.Status {
			case enginekit.HotReloadApplied:
				report.KeptRungs++
				if kept {
					if rec.Candidate.TauMsPerTok > 0 {
						report.BestTauMs = rec.Candidate.TauMsPerTok
					}
					if cfg.WinnerPairSink != nil {
						kernelAfter := cand.KernelName
						if kernelAfter == "" {
							kernelAfter = name
						}
						pair := buildHotReloadWinnerPair(name, cand, prior, "baseline", kernelAfter, "", backend, defaultArch, prevTau, rec)
						if err := cfg.WinnerPairSink.RecordWinnerPair(ctx, pair); err != nil {
							return report, fmt.Errorf("climb: record winner pair %d (%s): %w", origPos+1, name, err)
						}
					}
				}
			case enginekit.HotReloadRejected:
				report.RejectedRungs++
			case enginekit.HotReloadRolledBack:
				report.RolledBackRungs++
			}
		}
		report.Rungs = append(report.Rungs, HotReloadRungResult{
			Rung:       origPos + 1,
			Name:       name,
			Receipt:    rec,
			PriorScore: prior,
			Kept:       kept,
		})
	}

	finalizeClimbMetrics(&report, len(cfg.Candidates), totalStart)
	return report, nil
}

func buildHotReloadWinnerPair(
	name string,
	cand HotReloadCandidate,
	prior *PriorScore,
	kernelBefore string,
	kernelAfter string,
	beforeDisasm string,
	backend string,
	defaultArch string,
	beforeTau float64,
	rec enginekit.HotReloadReceipt,
) WinnerClimbPair {
	arch := cand.Arch
	if arch == "" {
		arch = defaultArch
	}
	rootCause := ""
	if prior != nil {
		rootCause = prior.RootCausePipe
	}
	speedupNote := ""
	if beforeTau > 0 && rec.Candidate.TauMsPerTok > 0 {
		speedupNote = fmt.Sprintf("%.2fx speedup (%.4f -> %.4f ms/tok)", beforeTau/rec.Candidate.TauMsPerTok, beforeTau, rec.Candidate.TauMsPerTok)
	}
	fixSummary := rec.Reason
	if fixSummary == "" {
		fixSummary = name
	}
	return WinnerClimbPair{
		Schema:         WinnerClimbPairSchema,
		ID:             "hotreload-" + name,
		OpFamily:       cand.OpFamily,
		KernelBefore:   kernelBefore,
		KernelAfter:    kernelAfter,
		Backend:        backend,
		TargetArch:     arch,
		RootCausePipe:  rootCause,
		BeforeSASSOrIR: splitDisasmLines(beforeDisasm),
		AfterSASSOrIR:  splitDisasmLines(cand.Disasm),
		BeforeMetric:   fmt.Sprintf("tau_ms_per_tok=%.4f", beforeTau),
		AfterMetric:    fmt.Sprintf("tau_ms_per_tok=%.4f", rec.Candidate.TauMsPerTok),
		SpeedupNote:    speedupNote,
		FixSummary:     fixSummary,
		BitExactSafe:   !rec.Parity.Checked || rec.Parity.Passed,
		ProvenanceTag:  "hotreload-climb",
		LessonOrCommit: name,
		SourceRef:      cand.SourcePath,
	}
}

func finalizeClimbMetrics(report *HotReloadClimbReport, totalCandidates int, totalStart time.Time) {
	if report.BaselineTauMs > 0 && report.BestTauMs > 0 {
		report.OverallSpeedupX = report.BaselineTauMs / report.BestTauMs
	}
	report.TotalWallMs = float64(time.Since(totalStart).Microseconds()) / 1000.0
	if report.TotalWallMs > 0 && totalCandidates > 0 {
		report.CandidatesPerSec = float64(totalCandidates) / (report.TotalWallMs / 1000.0)
	}
	if totalCandidates > 0 {
		report.UsefulProgressRate = float64(report.KeptRungs) / float64(totalCandidates)
	}
}
