package rsi

import (
	"bytes"
	"context"
	"encoding/json"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
	"github.com/anthony-chaudhary/fak/pkg/enginekit/climb"
)

type stubRSIPriorScorer struct {
	targetSubstring string
	boost           float64
	calls           int
}

func (s *stubRSIPriorScorer) Score(_ context.Context, cand climb.PriorCandidate) (climb.PriorScore, error) {
	s.calls++
	if strings.Contains(cand.Hypothesis, s.targetSubstring) {
		return climb.PriorScore{ExpectedGain: s.boost, Cost: 1.0}, nil
	}
	return climb.PriorScore{ExpectedGain: 0.1, Cost: 1.0}, nil
}

type stubRSIStaticGate struct {
	rejectSubstring string
	calls           atomic.Int32
}

func (g *stubRSIStaticGate) Check(_ context.Context, in climb.StaticCheckInput) (climb.StaticGateResult, error) {
	g.calls.Add(1)
	if strings.Contains(in.CandidateName, g.rejectSubstring) || strings.Contains(in.KernelName, g.rejectSubstring) {
		return climb.StaticGateResult{
			Passed:   false,
			Reason:   "register spill exceeds static budget",
			Findings: []string{"STL.E"},
		}, nil
	}
	return climb.StaticGateResult{Passed: true}, nil
}

type countingKernelLoader struct {
	calls atomic.Int32
}

func (l *countingKernelLoader) Load(_ context.Context, req enginekit.HotReloadRequest, _ enginekit.EngineSpec) (enginekit.LoadedComponent, error) {
	l.calls.Add(1)
	variant := req.Config["variant"]
	tau := 10.0
	if variant == "bad-spill" {
		tau = 5.0
	}
	return enginekit.LoadedComponent{
		Component: enginekit.Component{
			ID:         req.ComponentID,
			Plane:      req.Plane,
			Provenance: enginekit.Provenance{Source: "test", Version: variant},
		},
		Hooks:          makeKernelHook(tau, 0.45, 25.0, "ok:"),
		ArtifactDigest: "digest-" + variant,
	}, nil
}

func TestAdaptiveHeuristicProposerHonorsPriorScorer(t *testing.T) {
	input := ProposalInput{
		Round: 1,
		Objective: Objective{
			Name:         "mixed-traffic-ttft",
			TargetMetric: "interactive_p95_ttft_ms",
			Direction:    "minimize",
		},
	}

	baselineProposer := &AdaptiveHeuristicProposer{}
	baseBatch, err := baselineProposer.ProposeBatch(context.Background(), input, 3)
	if err != nil {
		t.Fatalf("baseline ProposeBatch: %v", err)
	}
	if len(baseBatch) < 3 {
		t.Fatalf("expected at least 3 candidates, got %d", len(baseBatch))
	}

	scorer := &stubRSIPriorScorer{
		targetSubstring: "batch=8",
		boost:           100.0,
	}
	priorProposer := &AdaptiveHeuristicProposer{PriorScorer: scorer}
	boostedBatch, err := priorProposer.ProposeBatch(context.Background(), input, 3)
	if err != nil {
		t.Fatalf("prior ProposeBatch: %v", err)
	}
	if scorer.calls == 0 {
		t.Fatalf("expected PriorScorer.Score to be invoked")
	}
	if !strings.Contains(boostedBatch[0].Hypothesis, "batch=8") {
		t.Fatalf("expected boosted candidate batch=8 first, got %q (baseline was %q)", boostedBatch[0].Hypothesis, baseBatch[0].Hypothesis)
	}
}

func TestJointRSIDriverStaticGateRejectsZeroGPUAndRecordsLesson(t *testing.T) {
	runner := newJointTestRunner(t)
	loader := &countingKernelLoader{}
	runner.RegisterLoader(enginekit.PlaneDecoding, loader)

	gate := &stubRSIStaticGate{rejectSubstring: "bad-spill"}

	proposer := &scriptedJointBatchProposer{
		batches: [][]JointProposal{
			{
				{
					Hypothesis: "bad-spill kernel",
					Kernel: &enginekit.HotReloadRequest{
						ComponentID: "decode-kernel",
						Plane:       enginekit.PlaneDecoding,
						Config:      map[string]string{"variant": "bad-spill"},
					},
				},
			},
			{
				{
					Hypothesis: "clean fast kernel",
					Kernel: &enginekit.HotReloadRequest{
						ComponentID: "decode-kernel",
						Plane:       enginekit.PlaneDecoding,
						Config:      map[string]string{"variant": "clean-fast", "kernel_name": "gemv_clean_v2", "op_family": "gemv", "arch": "sm_89"},
					},
				},
			},
		},
	}

	var sinkBuf bytes.Buffer
	sink := climb.NewJSONLWinnerPairSink(&sinkBuf)

	driver := NewJointRSIDriver()
	report, err := driver.Run(context.Background(), JointLoopConfig{
		Runner:         runner,
		Objective:      Objective{Name: "minimize-tau", TargetMetric: "avg_tau_ms_per_tok", Direction: "minimize"},
		MaxRounds:      2,
		BatchSize:      1,
		Proposer:       proposer,
		StaticGate:     gate,
		WinnerPairSink: sink,
	})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}

	if gate.calls.Load() != 2 {
		t.Fatalf("StaticGate calls = %d, want 2", gate.calls.Load())
	}
	if loader.calls.Load() != 1 {
		t.Fatalf("loader calls = %d, want 1 (bad-spill must be rejected with zero hot-reload)", loader.calls.Load())
	}
	if report.RejectedRounds != 1 || report.KeptRounds != 1 {
		t.Fatalf("RejectedRounds=%d KeptRounds=%d, want 1 and 1", report.RejectedRounds, report.KeptRounds)
	}
	if report.Rounds[0].Decision != "rejected" || !strings.Contains(report.Rounds[0].Reason, "static gate") {
		t.Fatalf("round 1 expected static gate rejection, got %+v", report.Rounds[0])
	}
	if len(proposer.inputs) < 2 || len(proposer.inputs[1].FailureLessons) == 0 {
		t.Fatalf("expected round 2 to receive static gate failure lesson, got %+v", proposer.inputs)
	}
	if !strings.Contains(proposer.inputs[1].FailureLessons[0], "static gate rejected") {
		t.Fatalf("unexpected failure lesson: %q", proposer.inputs[1].FailureLessons[0])
	}
	if report.EvaluatedCandidates != 1 {
		t.Fatalf("EvaluatedCandidates = %d, want 1 (statically rejected proposal must not be evaluated)", report.EvaluatedCandidates)
	}

	lines := strings.Split(strings.TrimSpace(sinkBuf.String()), "\n")
	if len(lines) != 1 {
		t.Fatalf("expected 1 winner pair record, got %d: %s", len(lines), sinkBuf.String())
	}
	var pair climb.WinnerClimbPair
	if err := json.Unmarshal([]byte(lines[0]), &pair); err != nil {
		t.Fatalf("unmarshal WinnerClimbPair: %v", err)
	}
	if pair.Schema != climb.WinnerClimbPairSchema {
		t.Fatalf("Schema = %q, want %q", pair.Schema, climb.WinnerClimbPairSchema)
	}
	if pair.KernelBefore != "baseline" || pair.KernelAfter != "gemv_clean_v2" {
		t.Fatalf("kernels = %q -> %q", pair.KernelBefore, pair.KernelAfter)
	}
	if pair.OpFamily != "gemv" || pair.TargetArch != "sm_89" || pair.Backend != "cuda" {
		t.Fatalf("unexpected pair metadata: %+v", pair)
	}
}
