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
