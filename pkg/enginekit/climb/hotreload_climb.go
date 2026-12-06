package climb

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

const HotReloadClimbSchema = "fak.engine.hotreload.climb/v1alpha1"

type HotReloadCandidate struct {
	Name         string                `json:"name"`
	ComponentID  string                `json:"component_id,omitempty"`
	Plane        enginekit.EnginePlane `json:"plane,omitempty"`
	SourcePath   string                `json:"source_path,omitempty"`
	ArtifactPath string                `json:"artifact_path,omitempty"`
	Toolchain    string                `json:"toolchain,omitempty"`
	BuildCmd     []string              `json:"build_cmd,omitempty"`
	Config       map[string]string     `json:"config,omitempty"`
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
}

type HotReloadRungResult struct {
	Rung    int                        `json:"rung"`
	Name    string                     `json:"name"`
	Receipt enginekit.HotReloadReceipt `json:"receipt"`
	Kept    bool                       `json:"kept"`
}

type HotReloadClimbReport struct {
	Schema             string                `json:"schema"`
	EngineID           string                `json:"engine_id"`
	BaselineGeneration int                   `json:"baseline_generation"`
	BestGeneration     int                   `json:"best_generation"`
	BaselineTauMs      float64               `json:"baseline_tau_ms"`
	BestTauMs          float64               `json:"best_tau_ms"`
	OverallSpeedupX    float64               `json:"overall_speedup_x"`
	KeptRungs          int                   `json:"kept_rungs"`
	RejectedRungs      int                   `json:"rejected_rungs"`
	RolledBackRungs    int                   `json:"rolled_back_rungs"`
	FailedRungs        int                   `json:"failed_rungs"`
	TotalWallMs        float64               `json:"total_wall_ms"`
	CompileWallMs      float64               `json:"compile_wall_ms"`
	EvalWallMs         float64               `json:"eval_wall_ms"`
	CandidatesPerSec   float64               `json:"candidates_per_sec"`
	UsefulProgressRate float64               `json:"useful_progress_rate"`
	Rungs              []HotReloadRungResult `json:"rungs"`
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
		Rungs:              make([]HotReloadRungResult, 0, len(cfg.Candidates)),
	}

	if cfg.Tournament {
		return runTournamentClimb(ctx, r, cfg, report, totalStart)
	}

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
				Kept: false,
			})
			continue
		}

		if report.BaselineTauMs == 0 && rec.Baseline.TauMsPerTok > 0 {
			report.BaselineTauMs = rec.Baseline.TauMsPerTok
			if report.BestTauMs == 0 {
				report.BestTauMs = rec.Baseline.TauMsPerTok
			}
		}

		kept := rec.Status == enginekit.HotReloadApplied
		switch rec.Status {
		case enginekit.HotReloadApplied:
			report.KeptRungs++
			report.BestGeneration = rec.Generation
			if rec.Candidate.TauMsPerTok > 0 {
				report.BestTauMs = rec.Candidate.TauMsPerTok
			}
		case enginekit.HotReloadRejected:
			report.RejectedRungs++
		case enginekit.HotReloadRolledBack:
			report.RolledBackRungs++
		}

		report.Rungs = append(report.Rungs, HotReloadRungResult{
			Rung:    i + 1,
			Name:    name,
			Receipt: rec,
			Kept:    kept,
		})
	}
	report.EvalWallMs = float64(time.Since(evalStart).Microseconds()) / 1000.0
	finalizeClimbMetrics(&report, len(cfg.Candidates), totalStart)

	return report, nil
}

func runTournamentClimb(ctx context.Context, r *enginekit.Runner, cfg HotReloadClimbConfig, report HotReloadClimbReport, totalStart time.Time) (HotReloadClimbReport, error) {
	if len(cfg.Candidates) == 0 {
		finalizeClimbMetrics(&report, 0, totalStart)
		return report, nil
	}

	reqs := make([]enginekit.HotReloadRequest, 0, len(cfg.Candidates))
	for _, cand := range cfg.Candidates {
		compID := cand.ComponentID
		if compID == "" {
			compID = cfg.ComponentID
		}
		plane := cand.Plane
		if plane == "" {
			plane = cfg.Plane
		}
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

	for _, item := range batchReport.Results {
		i := item.Index
		name := fmt.Sprintf("rung-%d", i+1)
		if i >= 0 && i < len(cfg.Candidates) && cfg.Candidates[i].Name != "" {
			name = cfg.Candidates[i].Name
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
			kept = i == batchReport.WinnerIndex && rec.Status == enginekit.HotReloadApplied
			switch rec.Status {
			case enginekit.HotReloadApplied:
				report.KeptRungs++
				if kept && rec.Candidate.TauMsPerTok > 0 {
					report.BestTauMs = rec.Candidate.TauMsPerTok
				}
			case enginekit.HotReloadRejected:
				report.RejectedRungs++
			case enginekit.HotReloadRolledBack:
				report.RolledBackRungs++
			}
		}
		report.Rungs = append(report.Rungs, HotReloadRungResult{
			Rung:    i + 1,
			Name:    name,
			Receipt: rec,
			Kept:    kept,
		})
	}

	finalizeClimbMetrics(&report, len(cfg.Candidates), totalStart)
	return report, nil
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
