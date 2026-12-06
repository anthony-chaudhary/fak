package rsi

import (
	"context"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

type scriptedJointBatchProposer struct {
	label     string
	batches   [][]JointProposal
	callCount int
	inputs    []JointProposalInput
}

func (p *scriptedJointBatchProposer) Name() string {
	if p.label != "" {
		return p.label
	}
	return "scripted-joint-batch"
}

func (p *scriptedJointBatchProposer) Propose(_ context.Context, input JointProposalInput) (JointProposal, error) {
	p.inputs = append(p.inputs, input)
	idx := p.callCount
	p.callCount++
	if idx >= len(p.batches) || len(p.batches[idx]) == 0 {
		return JointProposal{}, nil
	}
	return p.batches[idx][0], nil
}

func (p *scriptedJointBatchProposer) ProposeBatch(_ context.Context, input JointProposalInput, _ int) ([]JointProposal, error) {
	p.inputs = append(p.inputs, input)
	idx := p.callCount
	p.callCount++
	if idx >= len(p.batches) {
		return nil, nil
	}
	return p.batches[idx], nil
}

func newJointTestRunner(t *testing.T) *enginekit.Runner {
	t.Helper()
	eng, err := enginekit.New("joint-rsi-engine", "0.1.0").
		WithHardware(enginekit.HardwareTarget{Backend: "cuda", Device: "rtx4090", VRAMGB: 24, Count: 1}).
		WithModel(enginekit.ModelTarget{ID: "qwen3.8-8b", Family: "qwen3.8", Format: "gguf", Quantization: "q4_k_m", ContextWindow: 32768}).
		WithUseCase(enginekit.UseCaseProfile{Audience: "ops", UseCase: "mixed-traffic", Workload: "serving", LatencySLOMs: 40}).
		WithCybernetics(enginekit.CyberneticsPolicy{
			Enabled:   true,
			Mode:      "bounded-pid",
			Objective: "minimize_tau",
			Guardrails: enginekit.ControlGuardrails{
				Enabled:              true,
				MinBatchSize:         1,
				MaxBatchSize:         8,
				MinDraftDepth:        0,
				MaxDraftDepth:        4,
				MinConcurrency:       1,
				MaxConcurrency:       4,
				AllowedKVTIers:       []string{"fp8", "fp16"},
				CooldownSteps:        2,
				HysteresisPct:        5.0,
				RollbackOnRegression: true,
			},
		}).
		WithCyber(enginekit.CyberPolicy{
			Posture:        enginekit.CyberFailClosed,
			LockedFloors:   []string{"zero_egress", "signed_receipts"},
			ZeroEgress:     true,
			SignedReceipts: true,
		}).
		Build()
	if err != nil {
		t.Fatalf("build engine: %v", err)
	}

	return enginekit.NewRunner(eng, enginekit.Hooks{
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, state enginekit.ControlState) (enginekit.DecodeResult, error) {
			ttft := 70.0 + float64(state.BatchSize)*10.0
			kv := 0.82
			if req.Metadata["rsi.prefix_pin"] == "true" {
				ttft -= 40.0
			}
			if req.Metadata["rsi.kv_eviction"] == "lru-pinned" {
				kv = 0.45
			}
			return enginekit.DecodeResult{
				Tokens:      req.MaxTokens,
				Text:        "ok:" + req.Prompt,
				TauMsPerTok: 20.0,
				TTFTMs:      ttft,
				KVPressure:  kv,
			}, nil
		},
	})
}

func makeKernelHook(tau float64, kv float64, ttft float64, textPrefix string) *enginekit.Hooks {
	return &enginekit.Hooks{
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, state enginekit.ControlState) (enginekit.DecodeResult, error) {
			effectiveTTFT := ttft
			if req.Metadata["rsi.prefix_pin"] == "true" {
				effectiveTTFT -= 15.0
			}
			if state.BatchSize > 1 {
				effectiveTTFT += float64(state.BatchSize) * 2.0
			}
			return enginekit.DecodeResult{
				Tokens:      req.MaxTokens,
				Text:        textPrefix + req.Prompt,
				TauMsPerTok: tau,
				TTFTMs:      effectiveTTFT,
				KVPressure:  kv,
			}, nil
		},
	}
}

func TestJointRSIDriverKernelBatchSelectsStrictBest(t *testing.T) {
	runner := newJointTestRunner(t)
	proposer := &scriptedJointBatchProposer{
		batches: [][]JointProposal{
			{
				{
					Hypothesis: "slower kernel",
					Kernel: &enginekit.HotReloadRequest{
						ComponentID: "decode-kernel",
						Plane:       enginekit.PlaneDecoding,
						Config:      map[string]string{"variant": "slow"},
						Hook:        makeKernelHook(25.0, 0.50, 30.0, "ok:"),
					},
				},
				{
					Hypothesis: "medium kernel",
					Kernel: &enginekit.HotReloadRequest{
						ComponentID: "decode-kernel",
						Plane:       enginekit.PlaneDecoding,
						Config:      map[string]string{"variant": "medium"},
						Hook:        makeKernelHook(14.0, 0.50, 30.0, "ok:"),
					},
				},
				{
					Hypothesis: "fastest kernel",
					Kernel: &enginekit.HotReloadRequest{
						ComponentID: "decode-kernel",
						Plane:       enginekit.PlaneDecoding,
						Config:      map[string]string{"variant": "fast"},
						Hook:        makeKernelHook(8.0, 0.50, 30.0, "ok:"),
					},
				},
			},
		},
	}

	report, err := NewJointRSIDriver().Run(context.Background(), JointLoopConfig{
		Runner:        runner,
		MaxRounds:     1,
		BatchSize:     3,
		RequireParity: true,
		Objective: Objective{
			Name:              "minimize_tau",
			TargetMetric:      "avg_tau_ms_per_tok",
			Direction:         "minimize",
			MinImprovementPct: 10.0,
			Invariants: Invariants{
				MaxKVPressure: 0.75,
				MaxP95TTFTMs:  50.0,
			},
		},
		Proposer: proposer,
	})
	if err != nil {
		t.Fatalf("joint driver run: %v", err)
	}
	if !report.Passed || report.KeptRounds != 1 {
		t.Fatalf("expected 1 kept round, got %+v", report)
	}
	if report.FinalScore != 8.0 || report.FinalGeneration != report.BaselineGeneration+1 {
		t.Fatalf("expected final score 8.0 and gen+1, got score=%.2f gen=%d->%d", report.FinalScore, report.BaselineGeneration, report.FinalGeneration)
	}
	if report.Rounds[0].Hypothesis != "fastest kernel" || report.Rounds[0].Kind != "kernel" || !report.Rounds[0].ParityPassed {
		t.Fatalf("unexpected winning round receipt: %+v", report.Rounds[0])
	}
}

func TestJointRSIDriverMixedBatchJointWinner(t *testing.T) {
	runner := newJointTestRunner(t)
	proposer := &scriptedJointBatchProposer{
		batches: [][]JointProposal{
			{
				{
					Hypothesis: "policy only",
					Policy: &enginekit.ExternalPolicy{
						WorkloadRules: []enginekit.WorkloadRule{
							{Name: "pin-int", Workload: "interactive", PrefixPin: true, BatchCap: 1},
						},
						CustomParams: map[string]string{"kv_eviction": "lru-pinned"},
					},
				},
				{
					Hypothesis: "kernel only",
					Kernel: &enginekit.HotReloadRequest{
						ComponentID: "decode-kernel",
						Plane:       enginekit.PlaneDecoding,
						Config:      map[string]string{"variant": "k1"},
						Hook:        makeKernelHook(12.0, 0.50, 45.0, "ok:"),
					},
				},
				{
					Hypothesis: "joint policy and kernel",
					Policy: &enginekit.ExternalPolicy{
						WorkloadRules: []enginekit.WorkloadRule{
							{Name: "pin-int", Workload: "interactive", PrefixPin: true, BatchCap: 1},
						},
						CustomParams: map[string]string{"kv_eviction": "lru-pinned"},
					},
					Kernel: &enginekit.HotReloadRequest{
						ComponentID: "decode-kernel",
						Plane:       enginekit.PlaneDecoding,
						Config:      map[string]string{"variant": "k2"},
						Hook:        makeKernelHook(6.0, 0.40, 35.0, "ok:"),
					},
				},
			},
		},
	}

	report, err := NewJointRSIDriver().Run(context.Background(), JointLoopConfig{
		Runner:        runner,
		MaxRounds:     1,
		BatchSize:     3,
		RequireParity: true,
		Objective: Objective{
			Name:              "minimize_interactive_p95_ttft",
			TargetMetric:      "interactive_p95_ttft_ms",
			Direction:         "minimize",
			MinImprovementPct: 10.0,
			Invariants: Invariants{
				MaxKVPressure: 0.70,
			},
		},
		Proposer: proposer,
	})
	if err != nil {
		t.Fatalf("joint driver run: %v", err)
	}
	if !report.Passed || report.KeptRounds != 1 {
		t.Fatalf("expected 1 kept round, got %+v", report)
	}
	if report.Rounds[0].Kind != "joint" || report.Rounds[0].Hypothesis != "joint policy and kernel" {
		t.Fatalf("expected joint winner, got %+v", report.Rounds[0])
	}
	if runner.Generation() != report.BaselineGeneration+1 || runner.ActivePolicy().PolicyDigest == "" {
		t.Fatalf("expected runner gen+1 and active policy set, got gen=%d digest=%q", runner.Generation(), runner.ActivePolicy().PolicyDigest)
	}
}

func TestJointRSIDriverParityAndSLOGatesRevert(t *testing.T) {
	runner := newJointTestRunner(t)
	proposer := &scriptedJointBatchProposer{
		batches: [][]JointProposal{
			{
				{
					Hypothesis: "parity mismatch kernel",
					Kernel: &enginekit.HotReloadRequest{
						ComponentID:   "decode-kernel",
						Plane:         enginekit.PlaneDecoding,
						RequireParity: true,
						Config:        map[string]string{"variant": "bad-parity"},
						Hook:          makeKernelHook(5.0, 0.40, 20.0, "corrupt:"),
					},
				},
			},
			{
				{
					Hypothesis: "fast kernel violating kv invariant",
					Kernel: &enginekit.HotReloadRequest{
						ComponentID: "decode-kernel",
						Plane:       enginekit.PlaneDecoding,
						Config:      map[string]string{"variant": "high-kv"},
						Hook:        makeKernelHook(5.0, 0.95, 20.0, "ok:"),
					},
				},
			},
		},
	}

	report, err := NewJointRSIDriver().Run(context.Background(), JointLoopConfig{
		Runner:        runner,
		MaxRounds:     2,
		RequireParity: true,
		Objective: Objective{
			Name:              "minimize_tau",
			TargetMetric:      "avg_tau_ms_per_tok",
			Direction:         "minimize",
			MinImprovementPct: 5.0,
			Invariants: Invariants{
				MaxKVPressure: 0.70,
			},
		},
		Proposer: proposer,
	})
	if err != nil {
		t.Fatalf("joint driver run: %v", err)
	}
	if report.KeptRounds != 0 || report.FinalGeneration != report.BaselineGeneration {
		t.Fatalf("expected 0 kept rounds and baseline generation preserved, got %+v", report)
	}
	if report.Rounds[0].Decision != "rejected" || !strings.Contains(report.Rounds[0].Reason, "parity") {
		t.Fatalf("expected round 1 parity rejection, got %+v", report.Rounds[0])
	}
	if report.Rounds[1].Decision != "revert" || len(report.Rounds[1].GateFailures) == 0 {
		t.Fatalf("expected round 2 SLO revert, got %+v", report.Rounds[1])
	}
	if len(proposer.inputs) < 2 || len(proposer.inputs[1].BottleneckHints) == 0 || len(proposer.inputs[1].FailureLessons) == 0 {
		t.Fatalf("expected bottleneck hints and failure lessons in round 2 input, got %+v", proposer.inputs[1])
	}
}

func TestJointRSIDriverDedupPatienceAndFloorRejection(t *testing.T) {
	runner := newJointTestRunner(t)
	dupKernel := &enginekit.HotReloadRequest{
		ComponentID: "decode-kernel",
		Plane:       enginekit.PlaneDecoding,
		Config:      map[string]string{"variant": "dup"},
		Hook:        makeKernelHook(25.0, 0.50, 30.0, "ok:"),
	}
	proposer := &scriptedJointBatchProposer{
		batches: [][]JointProposal{
			{
				{
					Hypothesis: "disable locked floor",
					Policy: &enginekit.ExternalPolicy{
						DisableFloors: []string{"zero_egress"},
					},
				},
			},
			{
				{
					Hypothesis: "first eval of non-improving kernel",
					Kernel:     dupKernel,
				},
			},
			{
				{
					Hypothesis: "duplicate kernel",
					Kernel:     dupKernel,
				},
			},
			{
				{
					Hypothesis: "should not run due to patience",
					Kernel: &enginekit.HotReloadRequest{
						ComponentID: "decode-kernel",
						Plane:       enginekit.PlaneDecoding,
						Config:      map[string]string{"variant": "never"},
						Hook:        makeKernelHook(5.0, 0.40, 20.0, "ok:"),
					},
				},
			},
		},
	}

	report, err := NewJointRSIDriver().Run(context.Background(), JointLoopConfig{
		Runner:    runner,
		MaxRounds: 4,
		Patience:  3,
		Objective: Objective{
			Name:              "minimize_tau",
			TargetMetric:      "avg_tau_ms_per_tok",
			Direction:         "minimize",
			MinImprovementPct: 5.0,
		},
		Proposer: proposer,
	})
	if err != nil {
		t.Fatalf("joint driver run: %v", err)
	}
	if !report.EarlyStopped || len(report.Rounds) != 3 {
		t.Fatalf("expected early stop at round 3, got early_stopped=%v rounds=%d", report.EarlyStopped, len(report.Rounds))
	}
	if report.RejectedRounds != 1 || report.RevertedRounds != 1 || report.SkippedDuplicates != 1 {
		t.Fatalf("unexpected round counts: %+v", report)
	}
	if report.Rounds[0].Decision != "rejected" || report.Rounds[1].Decision != "revert" || report.Rounds[2].Decision != "skipped" {
		t.Fatalf("unexpected round decisions: %+v", report.Rounds)
	}
}
