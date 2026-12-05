package enginekit

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

func buildTestRSIEngine(t *testing.T) Engine {
	t.Helper()
	eng, err := New("rsi-surface-test", "0.1.0").
		WithHardware(HardwareTarget{Backend: "cuda", Device: "rtx4090", VRAMGB: 24, Count: 1}).
		WithModel(ModelTarget{ID: "qwen3.8-8b", Family: "qwen3.8", Format: "gguf", Quantization: "q4_k_m", ContextWindow: 32768}).
		WithUseCase(UseCaseProfile{Audience: "ops", UseCase: "mixed-traffic", Workload: "serving", LatencySLOMs: 40}).
		WithCybernetics(CyberneticsPolicy{
			Enabled:   true,
			Mode:      "bounded-pid",
			Objective: "minimize_tau",
			Guardrails: ControlGuardrails{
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
		WithCyber(CyberPolicy{
			Posture:         CyberFailClosed,
			LockedFloors:    []string{"zero_egress", "signed_receipts"},
			ZeroEgress:      true,
			SignedReceipts:  true,
			TenantIsolation: false,
		}).
		Build()
	if err != nil {
		t.Fatalf("build engine: %v", err)
	}
	return eng
}

func TestRunnerTelemetryAndPolicyApplyRevert(t *testing.T) {
	eng := buildTestRSIEngine(t)
	var seenPrefixPin string
	var seenCustom string
	r := NewRunner(eng, Hooks{
		DecodeStep: func(_ context.Context, _ EngineSpec, req TurnRequest, sched ScheduleDecision, state ControlState) (DecodeResult, error) {
			seenPrefixPin = req.Metadata["rsi.prefix_pin"]
			seenCustom = req.Metadata["rsi.kv_eviction"]
			ttft := 80.0
			if seenPrefixPin == "true" {
				ttft = 20.0
			}
			return DecodeResult{
				Tokens:        req.MaxTokens,
				Text:          "ok",
				TauMsPerTok:   9.0,
				FSpecMsPerTok: 7.0,
				TTFTMs:        ttft,
				KVPressure:    0.85,
			}, nil
		},
	})

	if _, err := r.ExecuteTurn(context.Background(), TurnRequest{
		SessionID: "s1",
		TenantID:  "t1",
		Prompt:    "hello",
		MaxTokens: 16,
		Metadata:  map[string]string{"workload": "interactive"},
	}); err != nil {
		t.Fatalf("baseline turn: %v", err)
	}

	draft := 99
	tr, err := r.ApplyExternalPolicy(ExternalPolicy{
		Version:    "v1",
		Author:     "external-agent",
		Hypothesis: "pin interactive prefix and shed background on high KV pressure",
		ControlOverrides: &ControlAction{
			BatchSize:      64,
			DraftDepth:     9,
			KVTier:         "invalid-tier",
			MaxConcurrency: 16,
		},
		WorkloadRules: []WorkloadRule{
			{
				Name:         "interactive-pin",
				Workload:     "interactive",
				PrefixPin:    true,
				MaxTokensCap: 8,
				DraftDepth:   &draft,
			},
			{
				Name:             "shed-bg",
				Workload:         "background",
				ShedOnKVPressure: 0.75,
			},
		},
		CustomParams: map[string]string{"kv_eviction": "lru-pinned"},
	})
	if err != nil {
		t.Fatalf("apply policy: %v", err)
	}
	if tr.Action != "apply" || tr.NewDigest == "" || tr.HistoryDepth != 1 {
		t.Fatalf("unexpected transition: %+v", tr)
	}
	if tr.Policy.ControlOverrides.BatchSize != 8 || tr.Policy.ControlOverrides.DraftDepth != 4 || tr.Policy.ControlOverrides.KVTier != "fp8" {
		t.Fatalf("expected clamped control overrides, got %+v", tr.Policy.ControlOverrides)
	}
	if *tr.Policy.WorkloadRules[0].DraftDepth != 4 {
		t.Fatalf("expected clamped rule draft depth 4, got %d", *tr.Policy.WorkloadRules[0].DraftDepth)
	}

	rec, err := r.ExecuteTurn(context.Background(), TurnRequest{
		SessionID: "s2",
		TenantID:  "t1",
		Prompt:    "hi",
		MaxTokens: 32,
		Metadata:  map[string]string{"workload": "interactive"},
	})
	if err != nil {
		t.Fatalf("interactive turn under policy: %v", err)
	}
	if seenPrefixPin != "true" || seenCustom != "lru-pinned" {
		t.Fatalf("expected metadata injection, got pin=%q custom=%q", seenPrefixPin, seenCustom)
	}
	if rec.Decode.Tokens != 8 || rec.Decode.TTFTMs != 20.0 {
		t.Fatalf("expected capped tokens=8 and ttft=20, got %+v", rec.Decode)
	}

	if _, err := r.ExecuteTurn(context.Background(), TurnRequest{
		SessionID: "s3",
		TenantID:  "t2",
		Prompt:    "batch job",
		MaxTokens: 32,
		Metadata:  map[string]string{"workload": "background"},
	}); err == nil {
		t.Fatalf("expected background turn to be shed at kv_pressure 0.85")
	}

	obs := r.Observe()
	if obs.TotalTurns != 3 || obs.AdmittedTurns != 2 || obs.RejectedTurns != 1 {
		t.Fatalf("unexpected telemetry counts: %+v", obs)
	}
	if obs.PromptClassCounts["interactive"] != 2 || obs.PromptClassCounts["background"] != 1 {
		t.Fatalf("unexpected prompt class counts: %+v", obs.PromptClassCounts)
	}
	if obs.P95TTFTMs != 80.0 {
		t.Fatalf("expected p95 TTFT 80.0, got %.2f", obs.P95TTFTMs)
	}

	rev, err := r.RevertExternalPolicy()
	if err != nil {
		t.Fatalf("revert policy: %v", err)
	}
	if rev.Action != "revert" || rev.HistoryDepth != 0 || r.ActivePolicy().PolicyDigest != "" {
		t.Fatalf("unexpected revert transition: %+v", rev)
	}
}

func TestHTTPExternalRSISurfaceAndFloorEnforcement(t *testing.T) {
	eng := buildTestRSIEngine(t)
	r := NewRunner(eng, Hooks{})
	srv := httptest.NewServer(NewHTTPHandler(r))
	defer srv.Close()

	badBody, _ := json.Marshal(ExternalPolicy{
		DisableFloors: []string{"zero_egress"},
	})
	resp, err := http.Post(srv.URL+"/v1/engine/rsi/policy", "application/json", bytes.NewReader(badBody))
	if err != nil {
		t.Fatalf("post bad policy: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusForbidden {
		t.Fatalf("expected 403 Forbidden for locked floor disable, got %d", resp.StatusCode)
	}

	goodBody, _ := json.Marshal(ExternalPolicy{
		Author:     "agent-1",
		Hypothesis: "tune kv eviction",
		CustomParams: map[string]string{
			"kv_eviction": "lru",
		},
	})
	resp, err = http.Post(srv.URL+"/v1/engine/rsi/policy", "application/json", bytes.NewReader(goodBody))
	if err != nil {
		t.Fatalf("post good policy: %v", err)
	}
	var tr PolicyTransition
	if err := json.NewDecoder(resp.Body).Decode(&tr); err != nil {
		t.Fatalf("decode policy transition: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK || tr.NewDigest == "" {
		t.Fatalf("expected 200 OK with digest, got %d %+v", resp.StatusCode, tr)
	}

	telResp, err := http.Get(srv.URL + "/v1/engine/telemetry")
	if err != nil {
		t.Fatalf("get telemetry: %v", err)
	}
	var telPayload struct {
		PolicyHistoryDepth int                `json:"policy_history_depth"`
		Telemetry          TrafficObservation `json:"telemetry"`
	}
	if err := json.NewDecoder(telResp.Body).Decode(&telPayload); err != nil {
		t.Fatalf("decode telemetry: %v", err)
	}
	telResp.Body.Close()
	if telResp.StatusCode != http.StatusOK || telPayload.PolicyHistoryDepth != 1 {
		t.Fatalf("unexpected telemetry response: status=%d %+v", telResp.StatusCode, telPayload)
	}

	revResp, err := http.Post(srv.URL+"/v1/engine/rsi/revert", "application/json", nil)
	if err != nil {
		t.Fatalf("post revert: %v", err)
	}
	revResp.Body.Close()
	if revResp.StatusCode != http.StatusOK || r.PolicyHistoryDepth() != 0 {
		t.Fatalf("expected 200 OK revert, got %d depth=%d", revResp.StatusCode, r.PolicyHistoryDepth())
	}
}
