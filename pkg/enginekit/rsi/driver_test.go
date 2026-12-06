package rsi

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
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
