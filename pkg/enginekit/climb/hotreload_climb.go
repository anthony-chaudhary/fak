package climb

import (
	"context"
	"errors"
	"fmt"
	"strings"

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
	Rungs              []HotReloadRungResult `json:"rungs"`
}

func RunHotReloadClimb(ctx context.Context, r *enginekit.Runner, cfg HotReloadClimbConfig) (HotReloadClimbReport, error) {
	if r == nil {
		return HotReloadClimbReport{}, errors.New("climb: runner is nil")
	}
	if err := ctx.Err(); err != nil {
		return HotReloadClimbReport{}, err
	}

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
			return report, fmt.Errorf("climb: rung %d (%s): %w", i+1, name, err)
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

	if report.BaselineTauMs > 0 && report.BestTauMs > 0 {
		report.OverallSpeedupX = report.BaselineTauMs / report.BestTauMs
	}

	return report, nil
}
