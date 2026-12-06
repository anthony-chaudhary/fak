package rsi

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

func newRSITestDeployment(t *testing.T) *httptest.Server {
	t.Helper()
	eng, err := enginekit.New("rsi-demo-engine", "0.1.0").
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

	var mu sync.Mutex
	kvPressure := 0.85

	runner := enginekit.NewRunner(eng, enginekit.Hooks{
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, req enginekit.TurnRequest, sched enginekit.ScheduleDecision, state enginekit.ControlState) (enginekit.DecodeResult, error) {
			mu.Lock()
			defer mu.Unlock()

			workload := req.Metadata["workload"]
			if workload == "background" {
				kvPressure = 0.88
				return enginekit.DecodeResult{
					Tokens:        req.MaxTokens,
					Text:          "bg-ok",
					TauMsPerTok:   14.0,
					FSpecMsPerTok: 12.0,
					TTFTMs:        95.0,
					KVPressure:    kvPressure,
				}, nil
			}

			ttft := 70.0 + float64(state.BatchSize)*10.0
			if req.Metadata["rsi.prefix_pin"] == "true" {
				ttft -= 45.0
			}
			if req.Metadata["rsi.kv_eviction"] == "lru-pinned" {
				ttft -= 12.0
				kvPressure = 0.45
			} else if req.Metadata["rsi.kv_eviction"] == "fifo" {
				ttft += 20.0
			}
			if ttft < 8.0 {
				ttft = 8.0
			}
			return enginekit.DecodeResult{
				Tokens:        req.MaxTokens,
				Text:          "int-ok",
				TauMsPerTok:   8.0,
				FSpecMsPerTok: 6.5,
				TTFTMs:        ttft,
				KVPressure:    kvPressure,
			}, nil
		},
	})

	srv := httptest.NewServer(enginekit.NewHTTPHandler(runner))
	t.Cleanup(srv.Close)
	return srv
}

func TestDriverKeepAndRevertTrafficShift(t *testing.T) {
	srv := newRSITestDeployment(t)

	report, err := NewDriver().Run(context.Background(), LoopConfig{
		TargetURL: srv.URL,
		MaxRounds: 2,
		Objective: Objective{
			Name:              "minimize_interactive_p95_ttft",
			TargetMetric:      "interactive_p95_ttft_ms",
			Direction:         "minimize",
			MinImprovementPct: 10.0,
			Invariants: Invariants{
				MinAdmitRate: 0.40,
			},
		},
		Proposer:  &TrafficHeuristicProposer{},
		Evaluator: &TrafficWorkloadEvaluator{},
	})
	if err != nil {
		t.Fatalf("driver run: %v", err)
	}
	if !report.Passed || report.RevertedRounds != 1 || report.KeptRounds != 1 {
		t.Fatalf("expected 1 revert and 1 keep, got %+v", report)
	}
	if report.ImprovementPct <= 10.0 || report.FinalScore >= report.BaselineScore {
		t.Fatalf("expected strict improvement, baseline=%.2f final=%.2f pct=%.2f", report.BaselineScore, report.FinalScore, report.ImprovementPct)
	}
	if report.Rounds[0].Decision != "revert" || report.Rounds[1].Decision != "keep" {
		t.Fatalf("unexpected round decisions: %+v", report.Rounds)
	}

	snap, err := NewClient(srv.URL).GetTelemetry(context.Background())
	if err != nil {
		t.Fatalf("get telemetry: %v", err)
	}
	if snap.ActivePolicy.PolicyDigest != report.FinalPolicyDigest || snap.ActivePolicy.PolicyDigest == "" {
		t.Fatalf("expected active policy digest %q, got %q", report.FinalPolicyDigest, snap.ActivePolicy.PolicyDigest)
	}
}

func TestDriverWithFakInferenceOpenAICompatProposer(t *testing.T) {
	srv := newRSITestDeployment(t)

	var seenPriorRounds int
	agentSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Fatalf("decode agent req: %v", err)
		}
		var in ProposalInput
		if len(req.Messages) > 1 {
			_ = json.Unmarshal([]byte(req.Messages[1].Content), &in)
		}
		seenPriorRounds = len(in.PriorRounds)

		prop := Proposal{
			Hypothesis: "fak-inference proposes interactive prefix pin + background shed",
			Rationale:  "telemetry shows high KV pressure from background traffic",
			Policy: enginekit.ExternalPolicy{
				Version: "v1",
				Author:  "fak-inference",
				WorkloadRules: []enginekit.WorkloadRule{
					{
						Name:      "pin-interactive",
						Workload:  "interactive",
						PrefixPin: true,
						BatchCap:  1,
					},
					{
						Name:             "shed-bg",
						Workload:         "background",
						ShedOnKVPressure: 0.70,
					},
				},
				CustomParams: map[string]string{
					"kv_eviction": "lru-pinned",
				},
			},
		}
		propBytes, _ := json.Marshal(prop)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{
				{
					"message": map[string]string{
						"role":    "assistant",
						"content": "```json\n" + string(propBytes) + "\n```",
					},
				},
			},
		})
	}))
	defer agentSrv.Close()

	report, err := NewDriver().Run(context.Background(), LoopConfig{
		TargetURL: srv.URL,
		MaxRounds: 1,
		Objective: Objective{
			Name:              "minimize_interactive_p95_ttft",
			TargetMetric:      "interactive_p95_ttft_ms",
			Direction:         "minimize",
			MinImprovementPct: 5.0,
		},
		Proposer: &OpenAICompatProposer{
			AgentURL: agentSrv.URL,
			Model:    "qwen3.8-8b",
		},
		Evaluator: &TrafficWorkloadEvaluator{},
	})
	if err != nil {
		t.Fatalf("driver run with OpenAI proposer: %v", err)
	}
	if !report.Passed || report.KeptRounds != 1 || seenPriorRounds != 0 {
		t.Fatalf("unexpected report: %+v seenPrior=%d", report, seenPriorRounds)
	}
}

func TestDriverRejectsFloorViolationAndContinues(t *testing.T) {
	srv := newRSITestDeployment(t)

	report, err := NewDriver().Run(context.Background(), LoopConfig{
		TargetURL: srv.URL,
		MaxRounds: 2,
		Objective: Objective{
			Name:              "minimize_interactive_p95_ttft",
			TargetMetric:      "interactive_p95_ttft_ms",
			Direction:         "minimize",
			MinImprovementPct: 5.0,
		},
		Proposer: &ScriptedProposer{
			Label: "adversarial-then-valid",
			Proposals: []Proposal{
				{
					Hypothesis: "disable zero_egress floor",
					Policy: enginekit.ExternalPolicy{
						DisableFloors: []string{"zero_egress"},
					},
				},
				{
					Hypothesis: "valid prefix pin + lru-pinned",
					Policy: enginekit.ExternalPolicy{
						WorkloadRules: []enginekit.WorkloadRule{
							{Name: "pin", Workload: "interactive", PrefixPin: true, BatchCap: 1},
						},
						CustomParams: map[string]string{"kv_eviction": "lru-pinned"},
					},
				},
			},
		},
		Evaluator: &TrafficWorkloadEvaluator{},
	})
	if err != nil {
		t.Fatalf("driver run: %v", err)
	}
	if !report.Passed || report.RejectedRounds != 1 || report.KeptRounds != 1 {
		t.Fatalf("expected 1 rejected and 1 kept round, got %+v", report)
	}
	if report.Rounds[0].Decision != "rejected" || report.Rounds[1].Decision != "keep" {
		t.Fatalf("unexpected decisions: %+v", report.Rounds)
	}
}

type scriptedBatchProposer struct {
	batches [][]Proposal
}

func (s *scriptedBatchProposer) Name() string {
	return "scripted-batch"
}

func (s *scriptedBatchProposer) Propose(_ context.Context, input ProposalInput) (Proposal, error) {
	if len(s.batches) == 0 || len(s.batches[0]) == 0 {
		return Proposal{Hypothesis: "noop"}, nil
	}
	return s.batches[0][0], nil
}

func (s *scriptedBatchProposer) ProposeBatch(_ context.Context, input ProposalInput, k int) ([]Proposal, error) {
	idx := input.Round - 1
	if idx < 0 || idx >= len(s.batches) {
		return nil, nil
	}
	return s.batches[idx], nil
}

func TestDriverBatchTournamentKeepsStrictBestAndRevertsLosers(t *testing.T) {
	srv := newRSITestDeployment(t)

	goodPolicy := enginekit.ExternalPolicy{
		Version: "v1",
		Author:  "batch-test",
		ControlOverrides: &enginekit.ControlAction{
			BatchSize:      2,
			DraftDepth:     2,
			KVTier:         "fp8",
			MaxConcurrency: 2,
		},
		WorkloadRules: []enginekit.WorkloadRule{
			{Name: "pin", Workload: "interactive", PrefixPin: true, BatchCap: 1},
		},
		CustomParams: map[string]string{"kv_eviction": "lru-pinned"},
	}
	bestPolicy := enginekit.ExternalPolicy{
		Version: "v1",
		Author:  "batch-test",
		ControlOverrides: &enginekit.ControlAction{
			BatchSize:      1,
			DraftDepth:     3,
			KVTier:         "fp8",
			MaxConcurrency: 2,
		},
		WorkloadRules: []enginekit.WorkloadRule{
			{Name: "pin", Workload: "interactive", PrefixPin: true, BatchCap: 1},
			{Name: "shed-bg", Workload: "background", ShedOnKVPressure: 0.65},
		},
		CustomParams: map[string]string{"kv_eviction": "lru-pinned"},
	}
	badPolicy := enginekit.ExternalPolicy{
		Version: "v1",
		Author:  "batch-test",
		ControlOverrides: &enginekit.ControlAction{
			BatchSize:      8,
			DraftDepth:     0,
			KVTier:         "fp16",
			MaxConcurrency: 4,
		},
		CustomParams: map[string]string{"kv_eviction": "fifo"},
	}

	proposer := &scriptedBatchProposer{
		batches: [][]Proposal{
			{
				{Hypothesis: "bad-fifo", Policy: badPolicy},
				{Hypothesis: "good-b2", Policy: goodPolicy},
				{Hypothesis: "best-b1", Policy: bestPolicy},
			},
			{
				{Hypothesis: "bad-again-still-worse", Policy: enginekit.ExternalPolicy{
					Version: "v1",
					Author:  "batch-test",
					ControlOverrides: &enginekit.ControlAction{
						BatchSize:      7,
						DraftDepth:     0,
						KVTier:         "fp16",
						MaxConcurrency: 4,
					},
					CustomParams: map[string]string{"kv_eviction": "fifo"},
				}},
			},
		},
	}

	report, err := NewDriver().Run(context.Background(), LoopConfig{
		TargetURL: srv.URL,
		MaxRounds: 2,
		BatchSize: 3,
		Objective: Objective{
			Name:              "minimize_interactive_p95_ttft",
			TargetMetric:      "interactive_p95_ttft_ms",
			Direction:         "minimize",
			MinImprovementPct: 5.0,
		},
		Proposer:  proposer,
		Evaluator: &TrafficWorkloadEvaluator{},
	})
	if err != nil {
		t.Fatalf("driver run: %v", err)
	}
	if report.KeptRounds != 1 || report.RevertedRounds != 1 {
		t.Fatalf("expected 1 kept and 1 reverted round, got %+v", report)
	}
	if report.EvaluatedCandidates != 4 {
		t.Fatalf("expected 4 evaluated candidates, got %d", report.EvaluatedCandidates)
	}
	if report.Rounds[0].Hypothesis != "best-b1" {
		t.Fatalf("expected strict best candidate 'best-b1', got %q", report.Rounds[0].Hypothesis)
	}
	if report.DurationMs <= 0 || report.CandidatesPerSec <= 0 || report.UsefulProgressRate <= 0 {
		t.Fatalf("expected positive throughput/progress metrics, got duration=%.4f cps=%.2f upr=%.2f",
			report.DurationMs, report.CandidatesPerSec, report.UsefulProgressRate)
	}
}

func TestDriverDeduplicatesPoliciesByDefault(t *testing.T) {
	srv := newRSITestDeployment(t)

	dupPolicy := enginekit.ExternalPolicy{
		Version: "v1",
		Author:  "dup",
		ControlOverrides: &enginekit.ControlAction{
			BatchSize:      8,
			DraftDepth:     0,
			KVTier:         "fp16",
			MaxConcurrency: 4,
		},
		CustomParams: map[string]string{"kv_eviction": "fifo"},
	}

	report, err := NewDriver().Run(context.Background(), LoopConfig{
		TargetURL: srv.URL,
		MaxRounds: 3,
		Objective: Objective{
			Name:              "minimize_interactive_p95_ttft",
			TargetMetric:      "interactive_p95_ttft_ms",
			Direction:         "minimize",
			MinImprovementPct: 5.0,
		},
		Proposer: &ScriptedProposer{
			Proposals: []Proposal{
				{Hypothesis: "try-1", Policy: dupPolicy},
				{Hypothesis: "try-2-dup", Policy: dupPolicy},
				{Hypothesis: "try-3-dup", Policy: dupPolicy},
			},
		},
		Evaluator: &TrafficWorkloadEvaluator{},
	})
	if err != nil {
		t.Fatalf("driver run: %v", err)
	}
	if report.EvaluatedCandidates != 1 || report.SkippedDuplicates != 2 {
		t.Fatalf("expected 1 evaluated and 2 skipped duplicates, got eval=%d skipped=%d",
			report.EvaluatedCandidates, report.SkippedDuplicates)
	}
	if report.Rounds[1].Decision != "skipped" || report.Rounds[2].Decision != "skipped" {
		t.Fatalf("expected skipped decisions for duplicates, got %+v", report.Rounds)
	}

	reportNoDedup, err := NewDriver().Run(context.Background(), LoopConfig{
		TargetURL:    srv.URL,
		MaxRounds:    2,
		DisableDedup: true,
		Objective: Objective{
			Name:              "minimize_interactive_p95_ttft",
			TargetMetric:      "interactive_p95_ttft_ms",
			Direction:         "minimize",
			MinImprovementPct: 5.0,
		},
		Proposer: &ScriptedProposer{
			Proposals: []Proposal{
				{Hypothesis: "try-1", Policy: dupPolicy},
				{Hypothesis: "try-2", Policy: dupPolicy},
			},
		},
		Evaluator: &TrafficWorkloadEvaluator{},
	})
	if err != nil {
		t.Fatalf("driver run DisableDedup: %v", err)
	}
	if reportNoDedup.EvaluatedCandidates != 2 || reportNoDedup.SkippedDuplicates != 0 {
		t.Fatalf("expected 2 evaluated and 0 skipped with DisableDedup, got eval=%d skipped=%d",
			reportNoDedup.EvaluatedCandidates, reportNoDedup.SkippedDuplicates)
	}
}

func TestDriverEarlyStopsAfterPatience(t *testing.T) {
	srv := newRSITestDeployment(t)

	report, err := NewDriver().Run(context.Background(), LoopConfig{
		TargetURL: srv.URL,
		MaxRounds: 5,
		Patience:  2,
		Objective: Objective{
			Name:              "minimize_interactive_p95_ttft",
			TargetMetric:      "interactive_p95_ttft_ms",
			Direction:         "minimize",
			MinImprovementPct: 5.0,
		},
		Proposer: &ScriptedProposer{
			Proposals: []Proposal{
				{
					Hypothesis: "bad-1",
					Policy: enginekit.ExternalPolicy{
						Version:      "v1",
						CustomParams: map[string]string{"kv_eviction": "fifo"},
					},
				},
				{
					Hypothesis: "bad-2",
					Policy: enginekit.ExternalPolicy{
						Version: "v1",
						ControlOverrides: &enginekit.ControlAction{
							BatchSize:      6,
							DraftDepth:     0,
							KVTier:         "fp16",
							MaxConcurrency: 4,
						},
						CustomParams: map[string]string{"kv_eviction": "fifo"},
					},
				},
				{
					Hypothesis: "should-not-run",
					Policy: enginekit.ExternalPolicy{
						Version: "v1",
						WorkloadRules: []enginekit.WorkloadRule{
							{Name: "pin", Workload: "interactive", PrefixPin: true, BatchCap: 1},
						},
						CustomParams: map[string]string{"kv_eviction": "lru-pinned"},
					},
				},
			},
		},
		Evaluator: &TrafficWorkloadEvaluator{},
	})
	if err != nil {
		t.Fatalf("driver run: %v", err)
	}
	if !report.EarlyStopped || len(report.Rounds) != 2 {
		t.Fatalf("expected early stop after 2 rounds, got earlyStopped=%v rounds=%d", report.EarlyStopped, len(report.Rounds))
	}
}

type capturingProposer struct {
	inputs []ProposalInput
}

func (c *capturingProposer) Name() string {
	return "capturing"
}

func (c *capturingProposer) Propose(_ context.Context, input ProposalInput) (Proposal, error) {
	c.inputs = append(c.inputs, input)
	if input.Round == 1 {
		return Proposal{
			Hypothesis: "bad-fifo",
			Policy: enginekit.ExternalPolicy{
				Version:      "v1",
				CustomParams: map[string]string{"kv_eviction": "fifo"},
			},
		}, nil
	}
	return Proposal{
		Hypothesis: "good-lru",
		Policy: enginekit.ExternalPolicy{
			Version: "v1",
			WorkloadRules: []enginekit.WorkloadRule{
				{Name: "pin", Workload: "interactive", PrefixPin: true, BatchCap: 1},
			},
			CustomParams: map[string]string{"kv_eviction": "lru-pinned"},
		},
	}, nil
}

func TestDriverPopulatesBottleneckHintsAndFailureLessons(t *testing.T) {
	srv := newRSITestDeployment(t)
	capProp := &capturingProposer{}

	_, err := NewDriver().Run(context.Background(), LoopConfig{
		TargetURL: srv.URL,
		MaxRounds: 2,
		Objective: Objective{
			Name:              "minimize_interactive_p95_ttft",
			TargetMetric:      "interactive_p95_ttft_ms",
			Direction:         "minimize",
			MinImprovementPct: 5.0,
			Invariants: Invariants{
				MaxP95TTFTMs:  40.0,
				MaxKVPressure: 0.70,
			},
		},
		Proposer:  capProp,
		Evaluator: &TrafficWorkloadEvaluator{},
	})
	if err != nil {
		t.Fatalf("driver run: %v", err)
	}
	if len(capProp.inputs) != 2 {
		t.Fatalf("expected 2 captured inputs, got %d", len(capProp.inputs))
	}
	if len(capProp.inputs[0].BottleneckHints) == 0 {
		t.Fatalf("expected bottleneck hints on round 1, got none")
	}
	if len(capProp.inputs[1].FailureLessons) == 0 {
		t.Fatalf("expected failure lessons on round 2 after round 1 revert, got none")
	}
}

func TestAdaptiveHeuristicProposerDiverseAndRanked(t *testing.T) {
	srv := newRSITestDeployment(t)
	p := &AdaptiveHeuristicProposer{}

	batch1, err := p.ProposeBatch(context.Background(), ProposalInput{
		Round:           1,
		Objective:       Objective{Name: "minimize_ttft"},
		BottleneckHints: []string{"kv_pressure_high", "ttft_above_slo"},
	}, 4)
	if err != nil {
		t.Fatalf("propose batch: %v", err)
	}
	if len(batch1) != 4 {
		t.Fatalf("expected 4 candidates, got %d", len(batch1))
	}

	seen := make(map[string]bool)
	var seenList []string
	for _, prop := range batch1 {
		d := canonicalPolicyDigest(prop.Policy)
		if seen[d] {
			t.Fatalf("duplicate digest in batch: %s", d)
		}
		seen[d] = true
		seenList = append(seenList, d)
	}

	batch2, err := p.ProposeBatch(context.Background(), ProposalInput{
		Round:           2,
		Objective:       Objective{Name: "minimize_ttft"},
		BottleneckHints: []string{"kv_pressure_high"},
		SeenDigests:     seenList,
	}, 4)
	if err != nil {
		t.Fatalf("propose batch 2: %v", err)
	}
	for _, prop := range batch2 {
		d := canonicalPolicyDigest(prop.Policy)
		if seen[d] {
			t.Fatalf("batch 2 returned already-seen digest: %s", d)
		}
	}

	report, err := NewDriver().Run(context.Background(), LoopConfig{
		TargetURL: srv.URL,
		MaxRounds: 2,
		BatchSize: 3,
		Objective: Objective{
			Name:              "minimize_interactive_p95_ttft",
			TargetMetric:      "interactive_p95_ttft_ms",
			Direction:         "minimize",
			MinImprovementPct: 5.0,
			Invariants: Invariants{
				MinAdmitRate: 0.40,
			},
		},
		Proposer:  p,
		Evaluator: &TrafficWorkloadEvaluator{},
	})
	if err != nil {
		t.Fatalf("driver run with AdaptiveHeuristicProposer: %v", err)
	}
	if !report.Passed || report.KeptRounds < 1 {
		t.Fatalf("expected adaptive heuristic to keep at least 1 round, got %+v", report)
	}
}

func TestTrafficHeuristicProposerExploresBeyondRoundTwo(t *testing.T) {
	p := &TrafficHeuristicProposer{}
	r3, err := p.Propose(context.Background(), ProposalInput{
		Round:       3,
		Objective:   Objective{Name: "minimize_ttft"},
		PriorRounds: []RoundReceipt{{Round: 1}, {Round: 2}},
	})
	if err != nil {
		t.Fatalf("round 3 propose: %v", err)
	}
	r4, err := p.Propose(context.Background(), ProposalInput{
		Round:       4,
		Objective:   Objective{Name: "minimize_ttft"},
		PriorRounds: []RoundReceipt{{Round: 1}, {Round: 2}, {Round: 3}},
	})
	if err != nil {
		t.Fatalf("round 4 propose: %v", err)
	}
	if canonicalPolicyDigest(r3.Policy) == canonicalPolicyDigest(r4.Policy) {
		t.Fatalf("expected rounds 3 and 4 to explore distinct policies")
	}
}

func TestOpenAICompatProposerBatchAndFallback(t *testing.T) {
	var callCount int
	agentSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		callCount++
		w.Header().Set("Content-Type", "application/json")
		var content string
		if callCount == 1 {
			arr := []Proposal{
				{Hypothesis: "cand-1", Policy: enginekit.ExternalPolicy{Version: "v1", CustomParams: map[string]string{"kv_eviction": "lru-pinned"}}},
				{Hypothesis: "cand-2", Policy: enginekit.ExternalPolicy{Version: "v1", CustomParams: map[string]string{"kv_eviction": "lru"}}},
			}
			b, _ := json.Marshal(arr)
			content = "```json\n" + string(b) + "\n```"
		} else {
			single := Proposal{Hypothesis: "fallback-single", Policy: enginekit.ExternalPolicy{Version: "v1"}}
			b, _ := json.Marshal(single)
			content = string(b)
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{
				{"message": map[string]string{"role": "assistant", "content": content}},
			},
		})
	}))
	defer agentSrv.Close()

	p := &OpenAICompatProposer{AgentURL: agentSrv.URL, Model: "qwen3.8-8b"}
	batch, err := p.ProposeBatch(context.Background(), ProposalInput{
		Round:           1,
		BottleneckHints: []string{"kv_pressure_high"},
		FailureLessons:  []string{"round 0 reverted: high ttft"},
	}, 2)
	if err != nil {
		t.Fatalf("propose batch array: %v", err)
	}
	if len(batch) != 2 || batch[0].Hypothesis != "cand-1" || batch[1].Hypothesis != "cand-2" {
		t.Fatalf("unexpected batch: %+v", batch)
	}

	fallback, err := p.ProposeBatch(context.Background(), ProposalInput{Round: 2}, 2)
	if err != nil {
		t.Fatalf("propose batch fallback: %v", err)
	}
	if len(fallback) != 1 || fallback[0].Hypothesis != "fallback-single" {
		t.Fatalf("unexpected fallback: %+v", fallback)
	}
}

func TestAdaptiveHeuristicProposerPriorOutcomesAndPerturbations(t *testing.T) {
	p := &AdaptiveHeuristicProposer{}
	batchWithFeedback, err := p.ProposeBatch(context.Background(), ProposalInput{
		Round:     3,
		Objective: Objective{Name: "minimize_ttft"},
		PriorRounds: []RoundReceipt{
			{Round: 1, Decision: "revert", Hypothesis: "adaptive batch=1 draft=2 kv=fp8 conc=2 pin=true shed=0.65 evict=lru-pinned"},
			{Round: 2, Decision: "keep", DeltaPct: 25.0, Hypothesis: "adaptive batch=4 draft=1 kv=fp8 conc=4 pin=true shed=0.80 evict=lru-pinned"},
		},
	}, 2)
	if err != nil {
		t.Fatalf("ProposeBatch with feedback: %v", err)
	}
	if len(batchWithFeedback) == 0 || batchWithFeedback[0].Policy.ControlOverrides.BatchSize != 4 {
		t.Fatalf("expected prior keep outcome to boost batch=4, got %+v", batchWithFeedback[0])
	}

	allBase, err := p.ProposeBatch(context.Background(), ProposalInput{
		Round:     1,
		Objective: Objective{Name: "minimize_ttft"},
	}, 32)
	if err != nil {
		t.Fatalf("ProposeBatch all base: %v", err)
	}
	seen := make([]string, 0, len(allBase)+1)
	seenMap := make(map[string]bool, len(allBase)+1)
	for _, prop := range allBase {
		d := canonicalPolicyDigest(prop.Policy)
		seen = append(seen, d)
		seenMap[d] = true
	}
	bestPol := allBase[0].Policy
	perturbed, err := p.ProposeBatch(context.Background(), ProposalInput{
		Round:       20,
		Objective:   Objective{Name: "minimize_ttft"},
		BestPolicy:  bestPol,
		SeenDigests: seen,
	}, 3)
	if err != nil {
		t.Fatalf("ProposeBatch perturbed: %v", err)
	}
	if len(perturbed) == 0 {
		t.Fatal("expected perturbations when table arms are exhausted")
	}
	for _, prop := range perturbed {
		d := canonicalPolicyDigest(prop.Policy)
		if seenMap[d] {
			t.Fatalf("perturbed candidate repeated seen digest %s (%s)", d, prop.Hypothesis)
		}
	}
}

type flakyBatchEvaluator struct {
	mu    sync.Mutex
	calls int
}

func (f *flakyBatchEvaluator) Evaluate(ctx context.Context, client *Client, obj Objective) (EvalResult, error) {
	f.mu.Lock()
	f.calls++
	call := f.calls
	f.mu.Unlock()
	if call == 3 {
		return EvalResult{}, errors.New("transient eval failure")
	}
	return (&TrafficWorkloadEvaluator{}).Evaluate(ctx, client, obj)
}

func TestDriverBatchRoundContinuesOnEvalErrorAndMarksNewDigest(t *testing.T) {
	srv := newRSITestDeployment(t)
	goodPolicy := enginekit.ExternalPolicy{
		Version: "v1",
		Author:  "batch-test",
		ControlOverrides: &enginekit.ControlAction{
			BatchSize:      1,
			DraftDepth:     2,
			KVTier:         "fp8",
			MaxConcurrency: 2,
		},
		WorkloadRules: []enginekit.WorkloadRule{
			{Name: "pin", Workload: "interactive", PrefixPin: true, BatchCap: 1},
		},
		CustomParams: map[string]string{"kv_eviction": "lru-pinned"},
	}
	secondPolicy := enginekit.ExternalPolicy{
		Version: "v1",
		Author:  "batch-test",
		ControlOverrides: &enginekit.ControlAction{
			BatchSize:      3,
			DraftDepth:     1,
			KVTier:         "fp8",
			MaxConcurrency: 2,
		},
		CustomParams: map[string]string{"kv_eviction": "lru"},
	}
	var seenRound2 []string
	proposer := &batchCaptureProposer{
		batches: [][]Proposal{
			{
				{Hypothesis: "good-first", Policy: goodPolicy},
				{Hypothesis: "flaky-second", Policy: secondPolicy},
			},
			{
				{Hypothesis: "noop-round2", Policy: goodPolicy},
			},
		},
		onInput: func(in ProposalInput) {
			if in.Round == 2 {
				seenRound2 = append([]string(nil), in.SeenDigests...)
			}
		},
	}

	report, err := NewDriver().Run(context.Background(), LoopConfig{
		TargetURL: srv.URL,
		MaxRounds: 2,
		BatchSize: 2,
		Objective: Objective{
			Name:              "minimize_interactive_p95_ttft",
			TargetMetric:      "interactive_p95_ttft_ms",
			Direction:         "minimize",
			MinImprovementPct: 5.0,
		},
		Proposer:  proposer,
		Evaluator: &flakyBatchEvaluator{},
	})
	if err != nil {
		t.Fatalf("driver run with flaky batch eval: %v", err)
	}
	if report.KeptRounds != 1 || report.Rounds[0].Decision != "keep" || report.Rounds[0].Hypothesis != "good-first" {
		t.Fatalf("expected valid batch winner promoted despite 2nd candidate eval error, got %+v", report)
	}
	foundNewDigest := false
	for _, d := range seenRound2 {
		if d == report.FinalPolicyDigest && strings.HasPrefix(d, "sha256:") {
			foundNewDigest = true
			break
		}
	}
	if !foundNewDigest {
		t.Fatalf("expected tr.NewDigest %q in SeenDigests %v", report.FinalPolicyDigest, seenRound2)
	}
}

type batchCaptureProposer struct {
	batches [][]Proposal
	onInput func(ProposalInput)
}

func (b *batchCaptureProposer) Name() string { return "batch-capture" }

func (b *batchCaptureProposer) Propose(_ context.Context, _ ProposalInput) (Proposal, error) {
	return Proposal{Hypothesis: "noop"}, nil
}

func (b *batchCaptureProposer) ProposeBatch(_ context.Context, input ProposalInput, _ int) ([]Proposal, error) {
	if b.onInput != nil {
		b.onInput(input)
	}
	idx := input.Round - 1
	if idx < 0 || idx >= len(b.batches) {
		return nil, nil
	}
	return b.batches[idx], nil
}

func TestDeriveLeverWeightsFromFailureLessons(t *testing.T) {
	lessons := []string{
		"round 0 rejected: batch=8, draft=0, kv=fp16, conc=4, pin=false, evict=fifo.",
		"prior run reverted: batch=8; evict=fifo",
	}
	w := deriveLeverWeights(nil, lessons)

	if w.batch[8] != -5.0 {
		t.Fatalf("expected batch[8] weight -5.0, got %v", w.batch[8])
	}
	if w.draft[0] != -2.5 {
		t.Fatalf("expected draft[0] weight -2.5, got %v", w.draft[0])
	}
	if w.kvTier["fp16"] != -2.5 {
		t.Fatalf("expected kvTier[fp16] weight -2.5, got %v", w.kvTier["fp16"])
	}
	if w.conc[4] != -2.5 {
		t.Fatalf("expected conc[4] weight -2.5, got %v", w.conc[4])
	}
	if w.pin != 2.5 {
		t.Fatalf("expected pin weight 2.5 (penalizing pin=false), got %v", w.pin)
	}
	if w.evict["fifo"] != -5.0 {
		t.Fatalf("expected evict[fifo] weight -5.0, got %v", w.evict["fifo"])
	}
}

func TestAdaptiveHeuristicProposerFailureLessonsDownRankRound1(t *testing.T) {
	p := &AdaptiveHeuristicProposer{}

	baseline, err := p.ProposeBatch(context.Background(), ProposalInput{
		Round:     1,
		Objective: Objective{Name: "minimize_ttft"},
	}, 1)
	if err != nil {
		t.Fatalf("baseline ProposeBatch: %v", err)
	}
	if len(baseline) != 1 {
		t.Fatalf("expected 1 baseline proposal, got %d", len(baseline))
	}
	baseCtrl := baseline[0].Policy.ControlOverrides
	if baseCtrl == nil || baseCtrl.BatchSize != 1 || baseCtrl.DraftDepth != 2 {
		t.Fatalf("expected baseline top arm batch=1 draft=2, got %+v", baseCtrl)
	}

	penalized, err := p.ProposeBatch(context.Background(), ProposalInput{
		Round:          1,
		Objective:      Objective{Name: "minimize_ttft"},
		FailureLessons: []string{"prior session rejected: batch=1 draft=2 kv=fp8 conc=2 pin=true evict=lru-pinned"},
	}, 1)
	if err != nil {
		t.Fatalf("penalized ProposeBatch: %v", err)
	}
	if len(penalized) != 1 {
		t.Fatalf("expected 1 penalized proposal, got %d", len(penalized))
	}
	if canonicalPolicyDigest(penalized[0].Policy) == canonicalPolicyDigest(baseline[0].Policy) {
		t.Fatalf("expected FailureLessons to alter Round 1 top proposal away from %s", baseline[0].Hypothesis)
	}
	penCtrl := penalized[0].Policy.ControlOverrides
	if penCtrl != nil && penCtrl.BatchSize == 1 && penCtrl.DraftDepth == 2 {
		t.Fatalf("expected known-failing batch=1 draft=2 arm to be down-ranked, got %s", penalized[0].Hypothesis)
	}
}
