package climb

import (
	"context"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

func TestAllPatterns(t *testing.T) {
	patterns := AllPatterns()
	if len(patterns) != 10 {
		t.Fatalf("expected 10 patterns, got %d", len(patterns))
	}
	want := []PatternID{
		P01_DOMINATED_QUANT_CLIMB,
		P02_RANDOM_FORMAT_SPRAWL,
		P03_COLD_LOOP_WHEN_HOT_EXISTS,
		P04_ROOF_SATURATED_MICRO_CLIMB,
		P05_SUB_THRESHOLD_BOTTLENECK_SHARE,
		P06_REGIME_MISMATCH_OPTIMIZATION,
		P07_LOCAL_TUNE_OVER_STRUCTURAL_UNLOCK,
		P08_SUPERSEDED_MODEL_OR_DRAFT_CLIMB,
		P09_UNGROUNDED_PROXY_OR_NOISE_FLOOR,
		P10_UNCHECKED_PRIOR_ART_RETRY,
	}
	for i, id := range want {
		if patterns[i].ID != id {
			t.Errorf("pattern[%d]: got %s, want %s", i, patterns[i].ID, id)
		}
		if patterns[i].Title == "" || patterns[i].Rule == "" || patterns[i].Action == "" {
			t.Errorf("pattern %s has empty metadata", id)
		}
	}
}

func TestBestQuantFor(t *testing.T) {
	tests := []struct {
		name      string
		hw        string
		regime    string
		supported []string
		want      string
	}{
		{
			name:      "blackwell single picks nvfp4",
			hw:        "rtx5090",
			regime:    "single",
			supported: []string{"q4_k_m", "nvfp4", "fp8"},
			want:      "NVFP4",
		},
		{
			name:      "sm120 serving picks w8a8_fp8",
			hw:        "sm_120",
			regime:    "serving",
			supported: []string{"nvfp4", "w8a8_fp8", "q4_k_m"},
			want:      "W8A8_FP8",
		},
		{
			name:      "rtx6000 blackwell small picks mxfp4 when nvfp4 absent",
			hw:        "rtx6000_blackwell",
			regime:    "small",
			supported: []string{"q4_k_m", "mxfp4"},
			want:      "MXFP4",
		},
		{
			name:      "hopper serving picks w8a8_fp8",
			hw:        "H100",
			regime:    "serving",
			supported: []string{"fp8", "w8a8_fp8", "q4_k_m"},
			want:      "W8A8_FP8",
		},
		{
			name:      "hopper single picks q4_k_m",
			hw:        "h200",
			regime:    "single",
			supported: []string{"fp8", "q4_0", "q4_k_m"},
			want:      "Q4_K_M",
		},
		{
			name:      "ada small picks q4_k_m",
			hw:        "rtx4090",
			regime:    "small",
			supported: []string{"q8_0", "q4_k_m", "bf16"},
			want:      "Q4_K_M",
		},
		{
			name:      "zen5 single picks q4_0_4_8",
			hw:        "avx512",
			regime:    "single",
			supported: []string{"q4_k_m", "q4_0_4_8"},
			want:      "Q4_0_4_8",
		},
		{
			name:      "apple silicon single picks q4_0_4_8",
			hw:        "metal",
			regime:    "single",
			supported: []string{"q4_0", "q4_0_4_8"},
			want:      "Q4_0_4_8",
		},
		{
			name:      "unknown default picks q4_k_m",
			hw:        "custom_gpu",
			regime:    "single",
			supported: []string{"bf16", "q4_k_m", "q8_0"},
			want:      "Q4_K_M",
		},
		{
			name:      "empty supported returns empty",
			hw:        "sm_120",
			regime:    "single",
			supported: nil,
			want:      "",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := BestQuantFor(tc.hw, tc.regime, tc.supported)
			if got != tc.want {
				t.Fatalf("BestQuantFor(%q, %q, %v) = %q, want %q", tc.hw, tc.regime, tc.supported, got, tc.want)
			}
		})
	}
}

func hasFinding(r PreflightReport, id PatternID) (PatternFinding, bool) {
	for _, f := range r.Findings {
		if f.Pattern == id {
			return f, true
		}
	}
	return PatternFinding{}, false
}

func TestEvaluateContextAllPatterns(t *testing.T) {
	t.Run("P01 dominated quant jump and exception", func(t *testing.T) {
		r := EvaluateContext(ContextSpec{
			Hardware:        "rtx5090",
			BatchRegime:     "single",
			TargetQuant:     "Q4_K_M",
			SupportedQuants: []string{"NVFP4", "Q4_K_M"},
			DemandSource:    "user-request",
		})
		if r.Verdict != VerdictJump {
			t.Fatalf("expected JUMP, got %s", r.Verdict)
		}
		f, ok := hasFinding(r, P01_DOMINATED_QUANT_CLIMB)
		if !ok || f.Excused {
			t.Fatalf("expected unexcused P01 finding, got %+v (ok=%v)", f, ok)
		}

		excused := EvaluateContext(ContextSpec{
			Hardware:        "rtx5090",
			BatchRegime:     "single",
			TargetQuant:     "Q4_K_M",
			SupportedQuants: []string{"NVFP4", "Q4_K_M"},
			DemandSource:    "user-request",
			Exception:       "parity_reference",
		})
		if excused.Verdict != VerdictProceed {
			t.Fatalf("expected PROCEED when excused, got %s", excused.Verdict)
		}
		fExc, ok := hasFinding(excused, P01_DOMINATED_QUANT_CLIMB)
		if !ok || !fExc.Excused {
			t.Fatalf("expected excused P01 finding, got %+v (ok=%v)", fExc, ok)
		}
	})

	t.Run("P02 random format sprawl", func(t *testing.T) {
		r := EvaluateContext(ContextSpec{
			Hardware:        "rtx5090",
			BatchRegime:     "single",
			TargetQuant:     "Q4_K_M",
			SupportedQuants: []string{"NVFP4", "Q4_K_M"},
		})
		if r.Verdict != VerdictBlock {
			t.Fatalf("expected BLOCK, got %s", r.Verdict)
		}
		if _, ok := hasFinding(r, P02_RANDOM_FORMAT_SPRAWL); !ok {
			t.Fatalf("expected P02 finding")
		}

		r2 := EvaluateContext(ContextSpec{UnrequestedVariant: true})
		if r2.Verdict != VerdictBlock {
			t.Fatalf("expected BLOCK for UnrequestedVariant, got %s", r2.Verdict)
		}
		if _, ok := hasFinding(r2, P02_RANDOM_FORMAT_SPRAWL); !ok {
			t.Fatalf("expected P02 finding for UnrequestedVariant")
		}
	})

	t.Run("P03 cold loop when hot exists", func(t *testing.T) {
		r := EvaluateContext(ContextSpec{HotReloadAvailable: true, UsingHotReload: false})
		if r.Verdict != VerdictJump {
			t.Fatalf("expected JUMP, got %s", r.Verdict)
		}
		if _, ok := hasFinding(r, P03_COLD_LOOP_WHEN_HOT_EXISTS); !ok {
			t.Fatalf("expected P03 finding")
		}
	})

	t.Run("P04 roof saturated micro climb", func(t *testing.T) {
		r := EvaluateContext(ContextSpec{PctOfFloor: 82})
		if r.Verdict != VerdictBlock {
			t.Fatalf("expected BLOCK, got %s", r.Verdict)
		}
		if _, ok := hasFinding(r, P04_ROOF_SATURATED_MICRO_CLIMB); !ok {
			t.Fatalf("expected P04 finding")
		}

		r2 := EvaluateContext(ContextSpec{TokenFloorRatio: 1.2})
		if r2.Verdict != VerdictBlock {
			t.Fatalf("expected BLOCK for TokenFloorRatio, got %s", r2.Verdict)
		}
	})

	t.Run("P05 sub-threshold bottleneck share", func(t *testing.T) {
		r := EvaluateContext(ContextSpec{AmdahlSharePct: 3.5})
		if r.Verdict != VerdictBlock {
			t.Fatalf("expected BLOCK, got %s", r.Verdict)
		}
		if _, ok := hasFinding(r, P05_SUB_THRESHOLD_BOTTLENECK_SHARE); !ok {
			t.Fatalf("expected P05 finding")
		}

		rClamped := EvaluateContext(ContextSpec{AmdahlSharePct: 1.5, MinSharePct: 0.5})
		if rClamped.Verdict != VerdictBlock {
			t.Fatalf("expected BLOCK with clamped MinSharePct=2.0, got %s", rClamped.Verdict)
		}
	})

	t.Run("P06 regime mismatch optimization", func(t *testing.T) {
		r := EvaluateContext(ContextSpec{
			Hardware:        "h100",
			BatchRegime:     "serving",
			TargetQuant:     "Q4_K_M",
			SupportedQuants: []string{"W8A8_FP8", "Q4_K_M"},
			DemandSource:    "serving-req",
			Exception:       "hardware_constraint",
		})
		if r.Verdict != VerdictJump {
			t.Fatalf("expected JUMP, got %s", r.Verdict)
		}
		if _, ok := hasFinding(r, P06_REGIME_MISMATCH_OPTIMIZATION); !ok {
			t.Fatalf("expected P06 finding")
		}

		rPhase := EvaluateContext(ContextSpec{Phase: "prefill", Lever: "decode_kv_pack"})
		if _, ok := hasFinding(rPhase, P06_REGIME_MISMATCH_OPTIMIZATION); !ok {
			t.Fatalf("expected P06 finding for prefill/decode mismatch")
		}

		rSingle := EvaluateContext(ContextSpec{BatchRegime: "single", Lever: "fp8_compute_gemm"})
		if _, ok := hasFinding(rSingle, P06_REGIME_MISMATCH_OPTIMIZATION); !ok {
			t.Fatalf("expected P06 finding for single/fp8_compute mismatch")
		}
	})

	t.Run("P07 local tune over structural unlock", func(t *testing.T) {
		r := EvaluateContext(ContextSpec{StructuralUnlockPending: "cuda-graphs"})
		if r.Verdict != VerdictJump {
			t.Fatalf("expected JUMP, got %s", r.Verdict)
		}
		if _, ok := hasFinding(r, P07_LOCAL_TUNE_OVER_STRUCTURAL_UNLOCK); !ok {
			t.Fatalf("expected P07 finding")
		}
	})

	t.Run("P08 superseded model or draft climb", func(t *testing.T) {
		rModel := EvaluateContext(ContextSpec{ModelSuperseded: true})
		if rModel.Verdict != VerdictBlock {
			t.Fatalf("expected BLOCK, got %s", rModel.Verdict)
		}
		if _, ok := hasFinding(rModel, P08_SUPERSEDED_MODEL_OR_DRAFT_CLIMB); !ok {
			t.Fatalf("expected P08 finding")
		}

		rExcused := EvaluateContext(ContextSpec{ModelSuperseded: true, Exception: "regression"})
		if rExcused.Verdict != VerdictProceed {
			t.Fatalf("expected PROCEED with regression exception, got %s", rExcused.Verdict)
		}

		rMTP := EvaluateContext(ContextSpec{NativeMTPAvailable: true, UsingNativeMTP: false})
		if rMTP.Verdict != VerdictJump {
			t.Fatalf("expected JUMP for missing native MTP, got %s", rMTP.Verdict)
		}
	})

	t.Run("P09 ungrounded proxy or noise floor", func(t *testing.T) {
		rProxy := EvaluateContext(ContextSpec{ProxyOnlyMetric: true})
		if rProxy.Verdict != VerdictBlock {
			t.Fatalf("expected BLOCK, got %s", rProxy.Verdict)
		}
		if _, ok := hasFinding(rProxy, P09_UNGROUNDED_PROXY_OR_NOISE_FLOOR); !ok {
			t.Fatalf("expected P09 finding")
		}

		rNoise := EvaluateContext(ContextSpec{ExpectedGainPct: 2.0, BaselineNoisePct: 2.0})
		if rNoise.Verdict != VerdictBlock {
			t.Fatalf("expected BLOCK below 1.5x noise floor, got %s", rNoise.Verdict)
		}
	})

	t.Run("P10 unchecked prior art or blind retry", func(t *testing.T) {
		rDomain := EvaluateContext(ContextSpec{Domain: "kernel", PriorArtChecked: false})
		if rDomain.Verdict != VerdictBlock {
			t.Fatalf("expected BLOCK, got %s", rDomain.Verdict)
		}
		if _, ok := hasFinding(rDomain, P10_UNCHECKED_PRIOR_ART_RETRY); !ok {
			t.Fatalf("expected P10 finding")
		}

		rRetryBad := EvaluateContext(ContextSpec{RetryingKilledLever: true, FailureClass: "unknown"})
		if rRetryBad.Verdict != VerdictBlock {
			t.Fatalf("expected BLOCK for invalid failure class, got %s", rRetryBad.Verdict)
		}

		rRetryGood := EvaluateContext(ContextSpec{
			Domain:              "perf",
			PriorArtChecked:     true,
			RetryingKilledLever: true,
			FailureClass:        "implementation_bug",
		})
		if rRetryGood.Verdict != VerdictProceed {
			t.Fatalf("expected PROCEED for valid failure class, got %s", rRetryGood.Verdict)
		}
	})
}

func TestRunnerRunContextPreflight(t *testing.T) {
	t.Run("aborts before measureBaseline on BLOCK", func(t *testing.T) {
		called := false
		runner := NewRunner(Config{
			ContextSpec: &ContextSpec{
				ProxyOnlyMetric: true,
			},
		})
		receipt, err := runner.Run(context.Background(), func(context.Context) (Measurement, error) {
			called = true
			return Measurement{Value: 100, EvalSnapshot: enginekit.EvalSnapshot{GreedyParity: 1.0}}, nil
		}, nil)
		if err == nil || !strings.Contains(err.Error(), "context preflight BLOCK") {
			t.Fatalf("expected preflight BLOCK error, got %v", err)
		}
		if called {
			t.Fatalf("measureBaseline should not have been called on BLOCK")
		}
		if receipt.Preflight == nil || receipt.Preflight.Verdict != VerdictBlock {
			t.Fatalf("expected receipt.Preflight BLOCK, got %+v", receipt.Preflight)
		}
	})

	t.Run("aborts before measureBaseline on JUMP", func(t *testing.T) {
		called := false
		runner := NewRunner(Config{
			ContextSpec: &ContextSpec{
				HotReloadAvailable: true,
				UsingHotReload:     false,
			},
		})
		receipt, err := runner.Run(context.Background(), func(context.Context) (Measurement, error) {
			called = true
			return Measurement{Value: 100, EvalSnapshot: enginekit.EvalSnapshot{GreedyParity: 1.0}}, nil
		}, nil)
		if err == nil || !strings.Contains(err.Error(), "context preflight JUMP") {
			t.Fatalf("expected preflight JUMP error, got %v", err)
		}
		if called {
			t.Fatalf("measureBaseline should not have been called on JUMP")
		}
		if receipt.Preflight == nil || receipt.Preflight.Verdict != VerdictJump {
			t.Fatalf("expected receipt.Preflight JUMP, got %+v", receipt.Preflight)
		}
	})

	t.Run("succeeds on PROCEED", func(t *testing.T) {
		called := false
		runner := NewRunner(Config{
			ContextSpec: &ContextSpec{
				Hardware:        "rtx5090",
				BatchRegime:     "single",
				TargetQuant:     "NVFP4",
				SupportedQuants: []string{"NVFP4", "Q4_K_M"},
				Domain:          "kernel",
				PriorArtChecked: true,
			},
		})
		receipt, err := runner.Run(context.Background(), func(context.Context) (Measurement, error) {
			called = true
			return Measurement{Value: 100, EvalSnapshot: enginekit.EvalSnapshot{GreedyParity: 1.0}}, nil
		}, nil)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if !called {
			t.Fatalf("expected measureBaseline to be called")
		}
		if receipt.Preflight == nil || receipt.Preflight.Verdict != VerdictProceed {
			t.Fatalf("expected receipt.Preflight PROCEED, got %+v", receipt.Preflight)
		}
	})

	t.Run("succeeds when AllowPreflightOverride is true", func(t *testing.T) {
		called := false
		runner := NewRunner(Config{
			ContextSpec: &ContextSpec{
				ProxyOnlyMetric: true,
			},
			AllowPreflightOverride: true,
		})
		receipt, err := runner.Run(context.Background(), func(context.Context) (Measurement, error) {
			called = true
			return Measurement{Value: 100, EvalSnapshot: enginekit.EvalSnapshot{GreedyParity: 1.0}}, nil
		}, nil)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if !called {
			t.Fatalf("expected measureBaseline to be called when overridden")
		}
		if receipt.Preflight == nil || receipt.Preflight.Verdict != VerdictBlock {
			t.Fatalf("expected receipt.Preflight BLOCK to be recorded, got %+v", receipt.Preflight)
		}
	})
}

func TestRunnerRunInferredContextPreflight(t *testing.T) {
	t.Run("dominated quant blocked when ContextSpec is nil", func(t *testing.T) {
		called := false
		runner := NewRunner(Config{})
		receipt, err := runner.Run(context.Background(), func(context.Context) (Measurement, error) {
			called = true
			return Measurement{Value: 100, EvalSnapshot: enginekit.EvalSnapshot{GreedyParity: 1.0}}, nil
		}, []Rung{
			{
				ID:   "q8-rung",
				Arch: "sm_120",
				Config: map[string]string{
					"quant": "Q8_0",
				},
				Measure: func(context.Context) (Measurement, error) {
					return Measurement{Value: 110}, nil
				},
			},
		})
		if err == nil || (!strings.Contains(err.Error(), "context preflight BLOCK") && !strings.Contains(err.Error(), "context preflight JUMP")) {
			t.Fatalf("expected preflight BLOCK/JUMP error, got %v", err)
		}
		if called {
			t.Fatalf("measureBaseline should not have been called on dominated quant")
		}
		if receipt.Preflight == nil || receipt.Preflight.Verdict == VerdictProceed {
			t.Fatalf("expected non-PROCEED preflight, got %+v", receipt.Preflight)
		}
		if _, ok := hasFinding(*receipt.Preflight, P01_DOMINATED_QUANT_CLIMB); !ok {
			t.Fatalf("expected P01 finding, got %+v", receipt.Preflight.Findings)
		}
	})

	t.Run("saturated roof pct_of_floor blocked when ContextSpec is nil", func(t *testing.T) {
		called := false
		runner := NewRunner(Config{})
		receipt, err := runner.Run(context.Background(), func(context.Context) (Measurement, error) {
			called = true
			return Measurement{Value: 100}, nil
		}, []Rung{
			{
				ID: "roof-rung",
				Config: map[string]string{
					"pct_of_floor": "85",
				},
				Measure: func(context.Context) (Measurement, error) {
					return Measurement{Value: 105}, nil
				},
			},
		})
		if err == nil || !strings.Contains(err.Error(), "context preflight BLOCK") {
			t.Fatalf("expected preflight BLOCK error, got %v", err)
		}
		if called {
			t.Fatalf("measureBaseline should not have been called on saturated roof")
		}
		if receipt.Preflight == nil || receipt.Preflight.Verdict != VerdictBlock {
			t.Fatalf("expected BLOCK preflight, got %+v", receipt.Preflight)
		}
		if _, ok := hasFinding(*receipt.Preflight, P04_ROOF_SATURATED_MICRO_CLIMB); !ok {
			t.Fatalf("expected P04 finding, got %+v", receipt.Preflight.Findings)
		}
	})

	t.Run("saturated roof token_floor_ratio blocked when ContextSpec is nil", func(t *testing.T) {
		called := false
		runner := NewRunner(Config{})
		receipt, err := runner.Run(context.Background(), func(context.Context) (Measurement, error) {
			called = true
			return Measurement{Value: 100}, nil
		}, []Rung{
			{
				ID: "ratio-rung",
				Config: map[string]string{
					"token_floor_ratio": "1.20",
				},
				Measure: func(context.Context) (Measurement, error) {
					return Measurement{Value: 105}, nil
				},
			},
		})
		if err == nil || !strings.Contains(err.Error(), "context preflight BLOCK") {
			t.Fatalf("expected preflight BLOCK error, got %v", err)
		}
		if called {
			t.Fatalf("measureBaseline should not have been called on saturated token_floor_ratio")
		}
		if receipt.Preflight == nil || receipt.Preflight.Verdict != VerdictBlock {
			t.Fatalf("expected BLOCK preflight, got %+v", receipt.Preflight)
		}
	})

	t.Run("valid exception in rung config allows proceeding", func(t *testing.T) {
		called := false
		runner := NewRunner(Config{})
		receipt, err := runner.Run(context.Background(), func(context.Context) (Measurement, error) {
			called = true
			return Measurement{Value: 100, EvalSnapshot: enginekit.EvalSnapshot{GreedyParity: 1.0}}, nil
		}, []Rung{
			{
				ID:   "q8-excused",
				Arch: "sm_120",
				Config: map[string]string{
					"quant":     "Q8_0",
					"exception": "parity_reference",
				},
				Measure: func(context.Context) (Measurement, error) {
					return Measurement{Value: 110, EvalSnapshot: enginekit.EvalSnapshot{GreedyParity: 1.0}}, nil
				},
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if !called {
			t.Fatalf("expected measureBaseline to be called")
		}
		if receipt.Preflight == nil || receipt.Preflight.Verdict != VerdictProceed {
			t.Fatalf("expected PROCEED preflight, got %+v", receipt.Preflight)
		}
	})

	t.Run("AllowPreflightOverride allows saturated roof and records preflight", func(t *testing.T) {
		called := false
		runner := NewRunner(Config{AllowPreflightOverride: true})
		receipt, err := runner.Run(context.Background(), func(context.Context) (Measurement, error) {
			called = true
			return Measurement{Value: 100, EvalSnapshot: enginekit.EvalSnapshot{GreedyParity: 1.0}}, nil
		}, []Rung{
			{
				ID: "roof-override",
				Config: map[string]string{
					"pct_of_floor": "90",
				},
				Measure: func(context.Context) (Measurement, error) {
					return Measurement{Value: 110, EvalSnapshot: enginekit.EvalSnapshot{GreedyParity: 1.0}}, nil
				},
			},
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if !called {
			t.Fatalf("expected measureBaseline to be called with override")
		}
		if receipt.Preflight == nil || receipt.Preflight.Verdict != VerdictBlock {
			t.Fatalf("expected recorded BLOCK preflight, got %+v", receipt.Preflight)
		}
	})
}
