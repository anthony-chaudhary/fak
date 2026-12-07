package climb

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

func writeInklingKernelSource(t *testing.T, dir, name, textPrefix string, tau float64) string {
	t.Helper()
	src := fmt.Sprintf(`package main

import (
	"encoding/json"
	"os"
)

type req struct {
	Prompt    string `+"`json:\"prompt\"`"+`
	MaxTokens int    `+"`json:\"max_tokens\"`"+`
}

type resp struct {
	Text        string  `+"`json:\"text\"`"+`
	Tokens      int     `+"`json:\"tokens\"`"+`
	TauMsPerTok float64 `+"`json:\"tau_ms_per_tok\"`"+`
	TTFTMs      float64 `+"`json:\"ttft_ms\"`"+`
	KVPressure  float64 `+"`json:\"kv_pressure\"`"+`
}

func main() {
	var r req
	if err := json.NewDecoder(os.Stdin).Decode(&r); err != nil {
		os.Exit(2)
	}
	toks := r.MaxTokens
	if toks <= 0 {
		toks = 4
	}
	out := resp{
		Text:        %q + r.Prompt,
		Tokens:      toks,
		TauMsPerTok: %v,
		TTFTMs:      10.0,
		KVPressure:  0.1,
	}
	_ = json.NewEncoder(os.Stdout).Encode(out)
}
`, textPrefix, tau)

	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte(src), 0o644); err != nil {
		t.Fatalf("write %s: %v", p, err)
	}
	return p
}

func TestRunHotReloadClimbFourCandidateInkling(t *testing.T) {
	srcDir := t.TempDir()
	cacheDir := filepath.Join(t.TempDir(), "kernel-cache")

	basePath := writeInklingKernelSource(t, srcDir, "inkling_v0.go", "inkling:", 10.0)
	fasterPath := writeInklingKernelSource(t, srcDir, "inkling_v1.go", "inkling:", 6.0)
	brokenParityPath := writeInklingKernelSource(t, srcDir, "inkling_v2_bad.go", "corrupt:", 2.0)
	regressedPath := writeInklingKernelSource(t, srcDir, "inkling_v3_slow.go", "inkling:", 12.0)
	evenFasterPath := writeInklingKernelSource(t, srcDir, "inkling_v4.go", "inkling:", 3.0)

	eng, err := enginekit.New("inkling-climb-engine", "0.1.0").
		WithHardware(enginekit.HardwareTarget{Backend: "cuda", Device: "workstation", VRAMGB: 16, Count: 1}).
		WithModel(enginekit.ModelTarget{ID: "qwen3.8-8b", Family: "qwen3.8", Format: "gguf", ContextWindow: 32768}).
		WithUseCase(enginekit.UseCaseProfile{Audience: "local-dev", UseCase: "hotreload-climb"}).
		WithComponent(enginekit.Component{
			ID:    "inkling-decode",
			Plane: enginekit.PlaneDecoding,
			Provenance: enginekit.Provenance{
				Source:  "builtin",
				Version: "1.0.0",
			},
		}).
		WithCyber(enginekit.CyberPolicy{
			Posture:        enginekit.CyberDefaultOpen,
			SignedReceipts: true,
		}).
		Build()
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	runner := enginekit.NewRunner(eng, enginekit.Hooks{})
	runner.RegisterLoader(enginekit.PlaneDecoding, enginekit.NewSourceKernelReloader(enginekit.SourceKernelOptions{
		CacheDir: cacheDir,
	}))

	report, err := RunHotReloadClimb(context.Background(), runner, HotReloadClimbConfig{
		ComponentID:        "inkling-decode",
		Plane:              enginekit.PlaneDecoding,
		BaselineSourcePath: basePath,
		ProbePrompts:       []string{"probe-alpha", "probe-beta"},
		Candidates: []HotReloadCandidate{
			{Name: "faster-valid", SourcePath: fasterPath},
			{Name: "broken-parity", SourcePath: brokenParityPath},
			{Name: "slower-regressed", SourcePath: regressedPath},
			{Name: "even-faster-valid", SourcePath: evenFasterPath},
		},
	})
	if err != nil {
		t.Fatalf("RunHotReloadClimb: %v", err)
	}

	if report.Schema != HotReloadClimbSchema {
		t.Fatalf("Schema = %q, want %q", report.Schema, HotReloadClimbSchema)
	}
	if report.EngineID != "inkling-climb-engine" {
		t.Fatalf("EngineID = %q, want %q", report.EngineID, "inkling-climb-engine")
	}
	if report.KeptRungs != 2 {
		t.Fatalf("KeptRungs = %d, want 2", report.KeptRungs)
	}
	if report.RejectedRungs != 1 {
		t.Fatalf("RejectedRungs = %d, want 1", report.RejectedRungs)
	}
	if report.RolledBackRungs != 1 {
		t.Fatalf("RolledBackRungs = %d, want 1", report.RolledBackRungs)
	}
	if report.OverallSpeedupX <= 2.0 {
		t.Fatalf("OverallSpeedupX = %.3f, want > 2.0", report.OverallSpeedupX)
	}
	if len(report.Rungs) != 4 {
		t.Fatalf("len(Rungs) = %d, want 4", len(report.Rungs))
	}

	wantStatuses := []enginekit.HotReloadStatus{
		enginekit.HotReloadApplied,
		enginekit.HotReloadRejected,
		enginekit.HotReloadRolledBack,
		enginekit.HotReloadApplied,
	}
	wantKept := []bool{true, false, false, true}
	for i := range report.Rungs {
		if report.Rungs[i].Rung != i+1 {
			t.Fatalf("Rungs[%d].Rung = %d, want %d", i, report.Rungs[i].Rung, i+1)
		}
		if report.Rungs[i].Receipt.Status != wantStatuses[i] {
			t.Fatalf("Rungs[%d].Receipt.Status = %s, want %s", i, report.Rungs[i].Receipt.Status, wantStatuses[i])
		}
		if report.Rungs[i].Kept != wantKept[i] {
			t.Fatalf("Rungs[%d].Kept = %v, want %v", i, report.Rungs[i].Kept, wantKept[i])
		}
	}

	if report.BestGeneration != runner.Generation() {
		t.Fatalf("BestGeneration = %d, want runner.Generation() = %d", report.BestGeneration, runner.Generation())
	}

	raw, err := json.Marshal(report)
	if err != nil {
		t.Fatalf("json.Marshal(report): %v", err)
	}
	var decoded HotReloadClimbReport
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("json.Unmarshal(report): %v", err)
	}
	if decoded.KeptRungs != 2 || decoded.RejectedRungs != 1 || decoded.RolledBackRungs != 1 {
		t.Fatalf("roundtrip mismatch: %+v", decoded)
	}
}

func newClimbTestRunner(t *testing.T) *enginekit.Runner {
	t.Helper()
	cacheDir := filepath.Join(t.TempDir(), "kernel-cache")
	eng, err := enginekit.New("inkling-climb-engine", "0.1.0").
		WithHardware(enginekit.HardwareTarget{Backend: "cuda", Device: "workstation", VRAMGB: 16, Count: 1}).
		WithModel(enginekit.ModelTarget{ID: "qwen3.8-8b", Family: "qwen3.8", Format: "gguf", ContextWindow: 32768}).
		WithUseCase(enginekit.UseCaseProfile{Audience: "local-dev", UseCase: "hotreload-climb"}).
		WithComponent(enginekit.Component{
			ID:         "inkling-decode",
			Plane:      enginekit.PlaneDecoding,
			Provenance: enginekit.Provenance{Source: "builtin", Version: "1.0.0"},
		}).
		WithCyber(enginekit.CyberPolicy{
			Posture:        enginekit.CyberDefaultOpen,
			SignedReceipts: true,
		}).
		Build()
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	runner := enginekit.NewRunner(eng, enginekit.Hooks{})
	runner.RegisterLoader(enginekit.PlaneDecoding, enginekit.NewSourceKernelReloader(enginekit.SourceKernelOptions{
		CacheDir: cacheDir,
	}))
	return runner
}

func TestRunHotReloadClimbContinueOnError(t *testing.T) {
	srcDir := t.TempDir()
	basePath := writeInklingKernelSource(t, srcDir, "base.go", "inkling:", 10.0)
	brokenCompilePath := filepath.Join(srcDir, "broken_compile.go")
	if err := os.WriteFile(brokenCompilePath, []byte("package main\nfunc main() { syntax error }\n"), 0o644); err != nil {
		t.Fatalf("write broken source: %v", err)
	}
	fasterPath := writeInklingKernelSource(t, srcDir, "faster.go", "inkling:", 4.0)

	runner := newClimbTestRunner(t)
	report, err := RunHotReloadClimb(context.Background(), runner, HotReloadClimbConfig{
		ComponentID:        "inkling-decode",
		Plane:              enginekit.PlaneDecoding,
		BaselineSourcePath: basePath,
		ProbePrompts:       []string{"probe-alpha"},
		ContinueOnError:    true,
		Candidates: []HotReloadCandidate{
			{Name: "broken-compile", SourcePath: brokenCompilePath},
			{Name: "faster-valid", SourcePath: fasterPath},
		},
	})
	if err != nil {
		t.Fatalf("RunHotReloadClimb: %v", err)
	}
	if report.FailedRungs != 1 {
		t.Fatalf("FailedRungs = %d, want 1", report.FailedRungs)
	}
	if report.RejectedRungs != 1 {
		t.Fatalf("RejectedRungs = %d, want 1", report.RejectedRungs)
	}
	if report.KeptRungs != 1 {
		t.Fatalf("KeptRungs = %d, want 1", report.KeptRungs)
	}
	if report.OverallSpeedupX <= 2.0 {
		t.Fatalf("OverallSpeedupX = %.3f, want > 2.0", report.OverallSpeedupX)
	}
	if report.TotalWallMs <= 0 || report.CandidatesPerSec <= 0 || report.UsefulProgressRate <= 0 {
		t.Fatalf("expected positive metrics: %+v", report)
	}
}

func TestRunHotReloadClimbTournament(t *testing.T) {
	srcDir := t.TempDir()
	basePath := writeInklingKernelSource(t, srcDir, "base.go", "inkling:", 10.0)
	fasterPath := writeInklingKernelSource(t, srcDir, "v1.go", "inkling:", 6.0)
	brokenParityPath := writeInklingKernelSource(t, srcDir, "v2_bad.go", "corrupt:", 2.0)
	brokenCompilePath := filepath.Join(srcDir, "v3_compile_err.go")
	if err := os.WriteFile(brokenCompilePath, []byte("package main\nfunc main( {}\n"), 0o644); err != nil {
		t.Fatalf("write broken source: %v", err)
	}
	evenFasterPath := writeInklingKernelSource(t, srcDir, "v4.go", "inkling:", 2.5)

	runner := newClimbTestRunner(t)
	report, err := RunHotReloadClimb(context.Background(), runner, HotReloadClimbConfig{
		ComponentID:        "inkling-decode",
		Plane:              enginekit.PlaneDecoding,
		BaselineSourcePath: basePath,
		ProbePrompts:       []string{"probe-alpha", "probe-beta"},
		Tournament:         true,
		MaxConcurrency:     2,
		ContinueOnError:    true,
		Candidates: []HotReloadCandidate{
			{Name: "faster", SourcePath: fasterPath},
			{Name: "broken-parity", SourcePath: brokenParityPath},
			{Name: "broken-compile", SourcePath: brokenCompilePath},
			{Name: "even-faster", SourcePath: evenFasterPath},
		},
	})
	if err != nil {
		t.Fatalf("RunHotReloadClimb tournament: %v", err)
	}
	if report.FailedRungs != 1 {
		t.Fatalf("FailedRungs = %d, want 1", report.FailedRungs)
	}
	if report.KeptRungs != 1 {
		t.Fatalf("KeptRungs = %d, want 1", report.KeptRungs)
	}
	if report.BestTauMs != 2.5 {
		t.Fatalf("BestTauMs = %v, want 2.5", report.BestTauMs)
	}
	if report.BestGeneration != runner.Generation() {
		t.Fatalf("BestGeneration = %d, want %d", report.BestGeneration, runner.Generation())
	}
	if !report.Rungs[3].Kept || report.Rungs[0].Kept {
		t.Fatalf("expected only rung 4 to be kept: %+v", report.Rungs)
	}
}

type parallelClimbMockLoader struct {
	active        atomic.Int32
	maxConcurrent atomic.Int32
}

func (p *parallelClimbMockLoader) Precompile(_ context.Context, req enginekit.HotReloadRequest) (string, string, error) {
	cur := p.active.Add(1)
	for {
		prev := p.maxConcurrent.Load()
		if cur <= prev || p.maxConcurrent.CompareAndSwap(prev, cur) {
			break
		}
	}
	time.Sleep(30 * time.Millisecond)
	p.active.Add(-1)
	return "art:" + req.SourcePath, "sha256:" + req.SourcePath, nil
}

func (p *parallelClimbMockLoader) Load(_ context.Context, req enginekit.HotReloadRequest, _ enginekit.EngineSpec) (enginekit.LoadedComponent, error) {
	tau := 5.0
	switch req.ArtifactPath {
	case "art:fast":
		tau = 2.0
	case "art:slow":
		tau = 20.0
	case "art:med":
		tau = 6.0
	}
	return enginekit.LoadedComponent{
		Component:      enginekit.Component{ID: req.ComponentID, Plane: req.Plane},
		ArtifactDigest: "sha256:" + req.ArtifactPath,
		Hooks: &enginekit.Hooks{
			DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, turn enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
				return enginekit.DecodeResult{
					Tokens:      4,
					Text:        "ok:" + turn.Prompt,
					TauMsPerTok: tau,
					TTFTMs:      10.0,
					KVPressure:  0.1,
				}, nil
			},
		},
	}, nil
}

func TestRunHotReloadClimbTournamentParallelMaxConcurrency(t *testing.T) {
	eng, err := enginekit.New("parallel-climb-engine", "0.1.0").
		WithHardware(enginekit.HardwareTarget{Backend: "cuda", Device: "workstation", VRAMGB: 16, Count: 1}).
		WithModel(enginekit.ModelTarget{ID: "qwen3.8-8b", Family: "qwen3.8", Format: "gguf", ContextWindow: 32768}).
		WithUseCase(enginekit.UseCaseProfile{Audience: "local-dev", UseCase: "hotreload-climb"}).
		WithComponent(enginekit.Component{
			ID:         "inkling-decode",
			Plane:      enginekit.PlaneDecoding,
			Provenance: enginekit.Provenance{Source: "builtin", Version: "1.0.0"},
		}).
		Build()
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	runner := enginekit.NewRunner(eng, enginekit.Hooks{
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, turn enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
			return enginekit.DecodeResult{
				Tokens:      4,
				Text:        "ok:" + turn.Prompt,
				TauMsPerTok: 10.0,
				TTFTMs:      10.0,
				KVPressure:  0.1,
			}, nil
		},
	})
	loader := &parallelClimbMockLoader{}
	runner.RegisterLoader(enginekit.PlaneDecoding, loader)

	report, err := RunHotReloadClimb(context.Background(), runner, HotReloadClimbConfig{
		ComponentID:    "inkling-decode",
		Plane:          enginekit.PlaneDecoding,
		Tournament:     true,
		MaxConcurrency: 3,
		Candidates: []HotReloadCandidate{
			{Name: "slow", SourcePath: "slow"},
			{Name: "med", SourcePath: "med"},
			{Name: "fast", SourcePath: "fast"},
		},
	})
	if err != nil {
		t.Fatalf("RunHotReloadClimb: %v", err)
	}
	if loader.maxConcurrent.Load() < 2 {
		t.Fatalf("expected parallel precompile >= 2, got %d", loader.maxConcurrent.Load())
	}
	if report.KeptRungs != 1 || report.RolledBackRungs != 1 || report.BestTauMs != 2.0 {
		t.Fatalf("unexpected parallel tournament report: %+v", report)
	}
}

func TestRunHotReloadClimbDefaultContextPreflight(t *testing.T) {
	t.Run("dominated quant blocked when ContextSpec is nil", func(t *testing.T) {
		runner := newClimbTestRunner(t)
		startGen := runner.Generation()
		report, err := RunHotReloadClimb(context.Background(), runner, HotReloadClimbConfig{
			ComponentID:        "inkling-decode",
			Plane:              enginekit.PlaneDecoding,
			BaselineSourcePath: "nonexistent-baseline.go",
			Candidates: []HotReloadCandidate{
				{
					Name:       "q8-cand",
					SourcePath: "nonexistent-cand.go",
					Arch:       "sm_120",
					Config:     map[string]string{"quant": "Q8_0"},
				},
			},
		})
		if err == nil || (!strings.Contains(err.Error(), "context preflight BLOCK") && !strings.Contains(err.Error(), "context preflight JUMP")) {
			t.Fatalf("expected preflight BLOCK/JUMP error, got %v", err)
		}
		if runner.Generation() != startGen {
			t.Fatalf("runner generation changed from %d to %d despite preflight block", startGen, runner.Generation())
		}
		if report.Preflight == nil || report.Preflight.Verdict == VerdictProceed {
			t.Fatalf("expected non-PROCEED preflight, got %+v", report.Preflight)
		}
		if _, ok := hasFinding(*report.Preflight, P01_DOMINATED_QUANT_CLIMB); !ok {
			t.Fatalf("expected P01 finding, got %+v", report.Preflight.Findings)
		}
	})

	t.Run("saturated roof blocked when ContextSpec is nil", func(t *testing.T) {
		runner := newClimbTestRunner(t)
		report, err := RunHotReloadClimb(context.Background(), runner, HotReloadClimbConfig{
			ComponentID: "inkling-decode",
			Plane:       enginekit.PlaneDecoding,
			Candidates: []HotReloadCandidate{
				{
					Name:       "roof-cand",
					SourcePath: "nonexistent.go",
					Config:     map[string]string{"pct_of_floor": "84"},
				},
			},
		})
		if err == nil || !strings.Contains(err.Error(), "context preflight BLOCK") {
			t.Fatalf("expected preflight BLOCK error, got %v", err)
		}
		if report.Preflight == nil || report.Preflight.Verdict != VerdictBlock {
			t.Fatalf("expected BLOCK preflight, got %+v", report.Preflight)
		}
		if _, ok := hasFinding(*report.Preflight, P04_ROOF_SATURATED_MICRO_CLIMB); !ok {
			t.Fatalf("expected P04 finding, got %+v", report.Preflight.Findings)
		}

		reportRatio, err := RunHotReloadClimb(context.Background(), runner, HotReloadClimbConfig{
			ComponentID: "inkling-decode",
			Plane:       enginekit.PlaneDecoding,
			Candidates: []HotReloadCandidate{
				{
					Name:       "ratio-cand",
					SourcePath: "nonexistent.go",
					Config:     map[string]string{"token_floor_ratio": "1.22"},
				},
			},
		})
		if err == nil || !strings.Contains(err.Error(), "context preflight BLOCK") {
			t.Fatalf("expected preflight BLOCK error for token_floor_ratio, got %v", err)
		}
		if reportRatio.Preflight == nil || reportRatio.Preflight.Verdict != VerdictBlock {
			t.Fatalf("expected BLOCK preflight for token_floor_ratio, got %+v", reportRatio.Preflight)
		}
	})

	t.Run("valid exception and AllowPreflightOverride proceed and record preflight", func(t *testing.T) {
		srcDir := t.TempDir()
		basePath := writeInklingKernelSource(t, srcDir, "base.go", "inkling:", 10.0)
		fastPath := writeInklingKernelSource(t, srcDir, "fast.go", "inkling:", 4.0)

		runner := newClimbTestRunner(t)
		reportExc, err := RunHotReloadClimb(context.Background(), runner, HotReloadClimbConfig{
			ComponentID:        "inkling-decode",
			Plane:              enginekit.PlaneDecoding,
			BaselineSourcePath: basePath,
			ProbePrompts:       []string{"probe-alpha"},
			Candidates: []HotReloadCandidate{
				{
					Name:       "q8-excused",
					SourcePath: fastPath,
					Arch:       "sm_120",
					Config: map[string]string{
						"quant":     "Q8_0",
						"exception": "parity_reference",
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("RunHotReloadClimb with exception: %v", err)
		}
		if reportExc.Preflight == nil || reportExc.Preflight.Verdict != VerdictProceed {
			t.Fatalf("expected PROCEED preflight, got %+v", reportExc.Preflight)
		}
		if reportExc.KeptRungs != 1 {
			t.Fatalf("KeptRungs = %d, want 1", reportExc.KeptRungs)
		}

		runner2 := newClimbTestRunner(t)
		reportOverride, err := RunHotReloadClimb(context.Background(), runner2, HotReloadClimbConfig{
			ComponentID:            "inkling-decode",
			Plane:                  enginekit.PlaneDecoding,
			BaselineSourcePath:     basePath,
			ProbePrompts:           []string{"probe-alpha"},
			AllowPreflightOverride: true,
			Candidates: []HotReloadCandidate{
				{
					Name:       "roof-override",
					SourcePath: fastPath,
					Config:     map[string]string{"pct_of_floor": "88"},
				},
			},
		})
		if err != nil {
			t.Fatalf("RunHotReloadClimb with override: %v", err)
		}
		if reportOverride.Preflight == nil || reportOverride.Preflight.Verdict != VerdictBlock {
			t.Fatalf("expected recorded BLOCK preflight, got %+v", reportOverride.Preflight)
		}
		if reportOverride.KeptRungs != 1 {
			t.Fatalf("KeptRungs = %d, want 1", reportOverride.KeptRungs)
		}
	})
}
