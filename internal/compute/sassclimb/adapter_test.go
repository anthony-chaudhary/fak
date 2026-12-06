package sassclimb

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute/sasscorpus"
	"github.com/anthony-chaudhary/fak/pkg/enginekit"
	"github.com/anthony-chaudhary/fak/pkg/enginekit/climb"
	"github.com/anthony-chaudhary/fak/pkg/enginekit/rsi"
)

const cleanTestDisasm = `Function : k_clean_gemv
	/*0000*/ LDG.E.128 R4, [R2.64] ;
	/*0010*/ LOP3.LUT R8, R4, R5, R6, 0xea ;
	/*0020*/ FFMA R10, R8, R9, R10 ;
	/*0030*/ EXIT ;
`

const badI2FU64Disasm = `Function : k_bad_i2f_gemv
	/*0000*/ I2F.U64 R4, R2 ;
	/*0010*/ STL [R1], R4 ;
	/*0020*/ EXIT ;
`

func TestAdapterConstructorsAndScoring(t *testing.T) {
	if _, err := NewAdapter(nil, "sm_120"); err == nil {
		t.Fatalf("expected error for nil corpus")
	}

	adapter, err := NewEmbeddedAdapter("sm_120")
	if err != nil {
		t.Fatalf("NewEmbeddedAdapter: %v", err)
	}

	ctx := context.Background()

	goodScore, err := adapter.Score(ctx, climb.PriorCandidate{
		ID:          "iq-fix",
		Name:        "eliminate_i2f_u64_with_lop3",
		Description: "eliminate I2F.U64 with LOP3.LUT and LDG.E.128 in gemv_quant",
		KernelName:  "fak_q3k_mmvq::mul_mat_vec_q",
		OpFamily:    "gemv_quant",
		Disasm:      cleanTestDisasm,
		Cost:        1.0,
	})
	if err != nil {
		t.Fatalf("Score good: %v", err)
	}
	if goodScore.RootCausePipe == "" {
		t.Fatalf("expected RootCausePipe from corpus kernel prediction, got empty")
	}
	if len(goodScore.MatchedClimbPairs) == 0 {
		t.Fatalf("expected MatchedClimbPairs to be non-empty, got %+v", goodScore)
	}
	if len(goodScore.MatchedAntiPatterns) == 0 {
		t.Fatalf("expected MatchedAntiPatterns to be non-empty for mitigated I2F.U64, got %+v", goodScore)
	}

	badScore, err := adapter.Score(ctx, climb.PriorCandidate{
		ID:          "iq-bad",
		Name:        "scalar_spill",
		Description: "naive scalar loop",
		OpFamily:    "misc",
		Disasm:      badI2FU64Disasm,
		Cost:        1.0,
	})
	if err != nil {
		t.Fatalf("Score bad: %v", err)
	}
	if len(badScore.MatchedAntiPatterns) == 0 {
		t.Fatalf("expected MatchedAntiPatterns for bad disasm, got %+v", badScore)
	}
	if goodScore.Score <= badScore.Score {
		t.Fatalf("expected goodScore (%v) > badScore (%v)", goodScore.Score, badScore.Score)
	}

	halfCostScore, err := adapter.Score(ctx, climb.PriorCandidate{
		ID:          "iq-fix-cost",
		Name:        "eliminate_i2f_u64_with_lop3",
		Description: "eliminate I2F.U64 with LOP3.LUT and LDG.E.128 in gemv_quant",
		KernelName:  "fak_q3k_mmvq::mul_mat_vec_q",
		OpFamily:    "gemv_quant",
		Disasm:      cleanTestDisasm,
		Cost:        2.0,
	})
	if err != nil {
		t.Fatalf("Score halfCost: %v", err)
	}
	if want := goodScore.ExpectedGain / 2.0; halfCostScore.Score != want {
		t.Fatalf("Score with cost=2.0 = %v, want %v", halfCostScore.Score, want)
	}
}

func TestAdapterStaticGateDisasmAndMetadata(t *testing.T) {
	adapter, err := NewEmbeddedAdapter("sm_120")
	if err != nil {
		t.Fatalf("NewEmbeddedAdapter: %v", err)
	}
	ctx := context.Background()

	passRes, err := adapter.Check(ctx, climb.StaticCheckInput{
		CandidateName: "clean",
		KernelName:    "k_clean_gemv",
		Disasm:        cleanTestDisasm,
	})
	if err != nil {
		t.Fatalf("Check clean: %v", err)
	}
	if !passRes.Passed {
		t.Fatalf("expected clean disasm to pass, got findings=%v reason=%s", passRes.Findings, passRes.Reason)
	}

	failRes, err := adapter.Check(ctx, climb.StaticCheckInput{
		CandidateName: "bad-i2f",
		KernelName:    "k_bad_i2f_gemv",
		Disasm:        badI2FU64Disasm,
	})
	if err != nil {
		t.Fatalf("Check bad: %v", err)
	}
	if failRes.Passed || len(failRes.Findings) == 0 {
		t.Fatalf("expected bad disasm to fail with findings, got %+v", failRes)
	}

	regFail, err := adapter.Check(ctx, climb.StaticCheckInput{
		CandidateName: "reg-over-budget",
		KernelName:    "fak_q4k_mmvq::quantize_q8_1",
		RegCount:      64,
	})
	if err != nil {
		t.Fatalf("Check metadata regs: %v", err)
	}
	if regFail.Passed || len(regFail.Findings) == 0 || !strings.Contains(regFail.Findings[0], "REGCOUNT_BUDGET") {
		t.Fatalf("expected metadata reg budget failure, got %+v", regFail)
	}

	spillFail, err := adapter.Check(ctx, climb.StaticCheckInput{
		CandidateName:  "local-spill",
		KernelName:     "fak_q4k_mmvq::quantize_q8_1",
		RegCount:       20,
		LocalSizeBytes: 32,
	})
	if err != nil {
		t.Fatalf("Check metadata spill: %v", err)
	}
	if spillFail.Passed || len(spillFail.Findings) == 0 || !strings.Contains(spillFail.Findings[0], "ZERO_LOCAL_SPILL_LDL_STL") {
		t.Fatalf("expected metadata local spill failure, got %+v", spillFail)
	}

	metaPass, err := adapter.Check(ctx, climb.StaticCheckInput{
		CandidateName:  "meta-ok",
		KernelName:     "fak_q4k_mmvq::quantize_q8_1",
		RegCount:       20,
		LocalSizeBytes: 0,
	})
	if err != nil {
		t.Fatalf("Check metadata ok: %v", err)
	}
	if !metaPass.Passed {
		t.Fatalf("expected metadata within baseline to pass, got %+v", metaPass)
	}
}

func TestClimbRunnerE2EWithSassAdapterAndWinnerSink(t *testing.T) {
	adapter, err := NewEmbeddedAdapter("sm_120")
	if err != nil {
		t.Fatalf("NewEmbeddedAdapter: %v", err)
	}

	var sinkBuf bytes.Buffer
	sink := NewCorpusWinnerPairSink(&sinkBuf)

	runner := climb.NewRunner(climb.Config{
		Objective: climb.Objective{
			Metric:         climb.MetricDecodeTokPerSec,
			HigherIsBetter: true,
		},
		MeasureRuns:    1,
		MinDeltaPct:    1.0,
		PriorScorer:    adapter,
		StaticGate:     adapter,
		WinnerPairSink: sink,
	})

	var execOrder []string
	var badMeasured atomic.Int32

	rungs := []climb.Rung{
		{
			ID:          "rung-low-prior",
			Description: "generic tweak",
			OpFamily:    "misc",
			Arch:        "sm_120",
			SourcePath:  "kernels/generic.cu",
			Measure: func(context.Context) (climb.Measurement, error) {
				execOrder = append(execOrder, "rung-low-prior")
				return climb.Measurement{Value: 105.0}, nil
			},
		},
		{
			ID:          "rung-bad-static",
			Description: "uses I2F.U64 and STL spill",
			KernelName:  "k_bad_i2f_gemv",
			OpFamily:    "gemv_quant",
			Arch:        "sm_120",
			Disasm:      badI2FU64Disasm,
			SourcePath:  "kernels/bad.cu",
			Measure: func(context.Context) (climb.Measurement, error) {
				badMeasured.Add(1)
				return climb.Measurement{Value: 999.0}, nil
			},
		},
		{
			ID:          "rung-high-prior",
			Description: "eliminate I2F.U64 with LOP3.LUT and LDG.E.128",
			KernelName:  "fak_q3k_mmvq::mul_mat_vec_q",
			OpFamily:    "gemv_quant",
			Arch:        "sm_120",
			Disasm:      cleanTestDisasm,
			SourcePath:  "kernels/iq_v3.cu",
			Measure: func(context.Context) (climb.Measurement, error) {
				execOrder = append(execOrder, "rung-high-prior")
				return climb.Measurement{Value: 135.0}, nil
			},
		},
	}

	receipt, err := runner.Run(context.Background(), func(context.Context) (climb.Measurement, error) {
		return climb.Measurement{Value: 100.0}, nil
	}, rungs)
	if err != nil {
		t.Fatalf("runner.Run: %v", err)
	}

	if badMeasured.Load() != 0 {
		t.Fatalf("statically rejected rung should never run Measure, got %d calls", badMeasured.Load())
	}
	if len(execOrder) != 2 || execOrder[0] != "rung-high-prior" {
		t.Fatalf("expected rung-high-prior to execute first via PriorScorer, got order %v", execOrder)
	}
	if receipt.WinnerRungID != "rung-high-prior" {
		t.Fatalf("WinnerRungID = %q, want rung-high-prior", receipt.WinnerRungID)
	}

	var rejectedFound bool
	for _, rr := range receipt.Rungs {
		if rr.ID == "rung-bad-static" {
			rejectedFound = rr.StaticRejected && len(rr.StaticFindings) > 0
		}
	}
	if !rejectedFound {
		t.Fatalf("expected rung-bad-static to be marked StaticRejected with findings: %+v", receipt.Rungs)
	}

	lines := strings.Split(strings.TrimSpace(sinkBuf.String()), "\n")
	if len(lines) != 1 {
		t.Fatalf("expected 1 winner pair JSONL line, got %d: %s", len(lines), sinkBuf.String())
	}
	var rec sasscorpus.ClimbPairRecord
	if err := json.Unmarshal([]byte(lines[0]), &rec); err != nil {
		t.Fatalf("unmarshal ClimbPairRecord: %v", err)
	}
	if rec.Schema != sasscorpus.ClimbPairSchema {
		t.Fatalf("Schema = %q, want %q", rec.Schema, sasscorpus.ClimbPairSchema)
	}
	if rec.ProvenanceTag != "measured" || rec.KernelAfter != "fak_q3k_mmvq::mul_mat_vec_q" || rec.SourceRef != "kernels/iq_v3.cu" {
		t.Fatalf("unexpected ClimbPairRecord: %+v", rec)
	}
}

type testJointLoader struct {
	calls atomic.Int32
}

func (l *testJointLoader) Load(_ context.Context, req enginekit.HotReloadRequest, _ enginekit.EngineSpec) (enginekit.LoadedComponent, error) {
	l.calls.Add(1)
	tau := 4.0
	if req.Config["variant"] == "slow" {
		tau = 12.0
	}
	return enginekit.LoadedComponent{
		Component: enginekit.Component{
			ID:         req.ComponentID,
			Plane:      req.Plane,
			Provenance: enginekit.Provenance{Source: "sassclimb-test", Version: req.Config["variant"]},
		},
		Hooks: &enginekit.Hooks{
			DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
				return enginekit.DecodeResult{
					Text:        "ok:" + req.Prompt,
					Tokens:      4,
					TauMsPerTok: tau,
					TTFTMs:      10.0,
					KVPressure:  0.2,
				}, nil
			},
		},
		ArtifactDigest: "digest-" + req.Config["variant"],
	}, nil
}

type scriptedJointProposer struct {
	proposals []rsi.JointProposal
}

func (p *scriptedJointProposer) Name() string { return "scripted-sass-joint" }

func (p *scriptedJointProposer) Propose(_ context.Context, in rsi.JointProposalInput) (rsi.JointProposal, error) {
	idx := in.Round - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(p.proposals) {
		idx = len(p.proposals) - 1
	}
	return p.proposals[idx], nil
}

func TestRSIProposerAndJointDriverWithSassAdapter(t *testing.T) {
	adapter, err := NewEmbeddedAdapter("sm_120")
	if err != nil {
		t.Fatalf("NewEmbeddedAdapter: %v", err)
	}

	proposer := &rsi.AdaptiveHeuristicProposer{PriorScorer: adapter}
	batch, err := proposer.ProposeBatch(context.Background(), rsi.ProposalInput{
		Round: 1,
		Objective: rsi.Objective{
			Name:         "gemv_quant",
			TargetMetric: "interactive_p95_ttft_ms",
			Direction:    "minimize",
		},
	}, 3)
	if err != nil {
		t.Fatalf("AdaptiveHeuristicProposer.ProposeBatch: %v", err)
	}
	if len(batch) != 3 {
		t.Fatalf("expected 3 proposals, got %d", len(batch))
	}

	eng, err := enginekit.New("sassclimb-rsi-engine", "0.1.0").
		WithHardware(enginekit.HardwareTarget{Backend: "cuda", Device: "sm_120", VRAMGB: 16, Count: 1}).
		WithModel(enginekit.ModelTarget{ID: "qwen3.8-8b", Family: "qwen3.8", Format: "gguf", Quantization: "q4_k_m", ContextWindow: 32768}).
		WithComponent(enginekit.Component{
			ID:         "decode-kernel",
			Plane:      enginekit.PlaneDecoding,
			Provenance: enginekit.Provenance{Source: "builtin", Version: "1.0.0"},
		}).
		Build()
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	runner := enginekit.NewRunner(eng, enginekit.Hooks{
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
			return enginekit.DecodeResult{
				Text:        "ok:" + req.Prompt,
				Tokens:      4,
				TauMsPerTok: 10.0,
				TTFTMs:      20.0,
				KVPressure:  0.3,
			}, nil
		},
	})
	loader := &testJointLoader{}
	runner.RegisterLoader(enginekit.PlaneDecoding, loader)

	outPath := filepath.Join(t.TempDir(), "winners.jsonl")
	sink := NewCorpusFileWinnerPairSink(outPath)

	driver := rsi.NewJointRSIDriver()
	report, err := driver.Run(context.Background(), rsi.JointLoopConfig{
		Runner:    runner,
		Objective: rsi.Objective{Name: "minimize-tau", TargetMetric: "avg_tau_ms_per_tok", Direction: "minimize"},
		MaxRounds: 2,
		BatchSize: 1,
		Proposer: &scriptedJointProposer{
			proposals: []rsi.JointProposal{
				{
					Hypothesis: "bad i2f u64 spill kernel",
					Kernel: &enginekit.HotReloadRequest{
						ComponentID: "decode-kernel",
						Plane:       enginekit.PlaneDecoding,
						SourcePath:  "kernels/bad.cu",
						Config: map[string]string{
							"variant":     "bad",
							"kernel_name": "k_bad_i2f_gemv",
							"op_family":   "gemv_quant",
							"arch":        "sm_120",
							"disasm":      badI2FU64Disasm,
						},
					},
				},
				{
					Hypothesis: "clean vectorized gemv kernel",
					Kernel: &enginekit.HotReloadRequest{
						ComponentID: "decode-kernel",
						Plane:       enginekit.PlaneDecoding,
						SourcePath:  "kernels/clean.cu",
						Config: map[string]string{
							"variant":     "fast",
							"kernel_name": "k_clean_gemv",
							"op_family":   "gemv_quant",
							"arch":        "sm_120",
							"disasm":      cleanTestDisasm,
						},
					},
				},
			},
		},
		StaticGate:     adapter,
		WinnerPairSink: sink,
	})
	if err != nil {
		t.Fatalf("JointRSIDriver.Run: %v", err)
	}
	if loader.calls.Load() != 1 {
		t.Fatalf("loader calls = %d, want 1 (bad disasm rejected statically)", loader.calls.Load())
	}
	if report.RejectedRounds != 1 || report.KeptRounds != 1 {
		t.Fatalf("RejectedRounds=%d KeptRounds=%d, want 1 and 1", report.RejectedRounds, report.KeptRounds)
	}

	raw, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read winner file: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	if len(lines) != 1 {
		t.Fatalf("expected 1 winner pair record, got %d: %s", len(lines), string(raw))
	}
	var rec sasscorpus.ClimbPairRecord
	if err := json.Unmarshal([]byte(lines[0]), &rec); err != nil {
		t.Fatalf("unmarshal ClimbPairRecord: %v", err)
	}
	if rec.Schema != sasscorpus.ClimbPairSchema || rec.KernelAfter != "k_clean_gemv" || rec.TargetArch != "sm_120" {
		t.Fatalf("unexpected winner record: %+v", rec)
	}
}
