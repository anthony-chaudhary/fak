package enginekit

import (
	"context"
	"fmt"
	"strconv"
	"sync"
	"testing"
)

func newW11B2TestEngine(t *testing.T) Engine {
	t.Helper()
	eng, err := New("w11-b2-engine", "0.1.0").
		WithHardware(HardwareTarget{Backend: "cuda", Device: "rtx4090", VRAMGB: 24, Count: 1}).
		WithModel(ModelTarget{ID: "qwen3.8-8b", Family: "qwen3.8", Format: "gguf", ContextWindow: 32768}).
		WithUseCase(UseCaseProfile{Audience: "local-dev", UseCase: "hotpath-w11-b2"}).
		WithComponent(Component{
			ID:    "decode-v1",
			Plane: PlaneDecoding,
			Provenance: Provenance{
				Source:  "builtin",
				Version: "1.0.0",
			},
		}).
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
			Posture:        CyberFailClosed,
			LockedFloors:   []string{"zero_egress", "signed_receipts"},
			ZeroEgress:     true,
			SignedReceipts: true,
		}).
		Build()
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	return eng
}

func TestHotPathNext100Bug113_MergeHooksPreservesStreamAndTokenCount(t *testing.T) {
	eng := newW11B2TestEngine(t)
	r := NewRunner(eng, Hooks{
		DecodeStep: func(_ context.Context, _ EngineSpec, _ TurnRequest, _ ScheduleDecision, _ ControlState) (DecodeResult, error) {
			return DecodeResult{
				Tokens:      2,
				Text:        "step-v1",
				TauMsPerTok: 10.0,
				TTFTMs:      10.0,
				KVPressure:  0.1,
			}, nil
		},
		DecodeStream: func(_ context.Context, _ EngineSpec, _ TurnRequest, _ ScheduleDecision, _ ControlState, onChunk func(StreamChunk) error) (DecodeResult, error) {
			if err := onChunk(StreamChunk{Text: "stream-v1", Done: true, FinishReason: "stop"}); err != nil {
				return DecodeResult{}, err
			}
			return DecodeResult{
				Tokens:      2,
				Text:        "stream-v1",
				TauMsPerTok: 10.0,
				TTFTMs:      10.0,
				KVPressure:  0.1,
			}, nil
		},
		CountTokens: func(string) int {
			return 11
		},
	})

	ctx := t.Context()
	rec, err := r.HotReload(ctx, HotReloadRequest{
		ComponentID: "decode-v1",
		Plane:       PlaneDecoding,
		Hook: &Hooks{
			DecodeStream: func(_ context.Context, _ EngineSpec, _ TurnRequest, _ ScheduleDecision, _ ControlState, onChunk func(StreamChunk) error) (DecodeResult, error) {
				if err := onChunk(StreamChunk{Text: "stream-v2", Done: true, FinishReason: "stop"}); err != nil {
					return DecodeResult{}, err
				}
				return DecodeResult{
					Tokens:      3,
					Text:        "stream-v2",
					TauMsPerTok: 5.0,
					TTFTMs:      5.0,
					KVPressure:  0.1,
				}, nil
			},
			CountTokens: func(string) int {
				return 42
			},
		},
		Provenance: Provenance{Source: "test", Version: "2.0.0"},
	})
	if err != nil {
		t.Fatalf("HotReload: %v", err)
	}
	if rec.Status != HotReloadApplied {
		t.Fatalf("HotReload status = %q, want %q", rec.Status, HotReloadApplied)
	}

	var chunks []string
	streamRec, err := r.ExecuteStream(ctx, TurnRequest{
		SessionID: "s1",
		TenantID:  "t1",
		Prompt:    "hello",
		MaxTokens: 4,
	}, func(ch StreamChunk) error {
		chunks = append(chunks, ch.Text)
		return nil
	})
	if err != nil {
		t.Fatalf("ExecuteStream: %v", err)
	}
	if streamRec.Decode.Text != "stream-v2" {
		t.Fatalf("ExecuteStream Decode.Text = %q, want %q", streamRec.Decode.Text, "stream-v2")
	}
	if len(chunks) != 1 || chunks[0] != "stream-v2" {
		t.Fatalf("ExecuteStream chunks = %v, want [stream-v2]", chunks)
	}
	if streamRec.Decode.PromptTokens != 42 {
		t.Fatalf("ExecuteStream PromptTokens = %d, want 42", streamRec.Decode.PromptTokens)
	}

	turnRec, err := r.ExecuteTurn(ctx, TurnRequest{
		SessionID: "s2",
		TenantID:  "t1",
		Prompt:    "hello",
		MaxTokens: 4,
	})
	if err != nil {
		t.Fatalf("ExecuteTurn: %v", err)
	}
	if turnRec.Decode.Text != "step-v1" {
		t.Fatalf("ExecuteTurn Decode.Text = %q, want %q", turnRec.Decode.Text, "step-v1")
	}
	if turnRec.Decode.PromptTokens != 42 {
		t.Fatalf("ExecuteTurn PromptTokens = %d, want 42", turnRec.Decode.PromptTokens)
	}

	if _, err := r.HotReload(ctx, HotReloadRequest{
		ComponentID: "sched-v1",
		Plane:       PlaneScheduler,
		Hook: &Hooks{
			Schedule: func(_ context.Context, _ EngineSpec, _ TurnRequest, state ControlState) (ScheduleDecision, error) {
				return ScheduleDecision{Admitted: true, BatchSize: state.BatchSize, Reason: "sched-v2"}, nil
			},
		},
	}); err != nil {
		t.Fatalf("HotReload scheduler: %v", err)
	}
	streamRec2, err := r.ExecuteStream(ctx, TurnRequest{
		SessionID: "s3",
		TenantID:  "t1",
		Prompt:    "hello",
		MaxTokens: 4,
	}, nil)
	if err != nil {
		t.Fatalf("ExecuteStream after scheduler reload: %v", err)
	}
	if streamRec2.Decode.Text != "stream-v2" || streamRec2.Decode.PromptTokens != 42 {
		t.Fatalf("expected preserved DecodeStream and CountTokens, got text=%q prompt_tokens=%d", streamRec2.Decode.Text, streamRec2.Decode.PromptTokens)
	}
}

func TestHotPathNext100Bug114_ApplyExternalPolicyEngineRace(t *testing.T) {
	eng := newW11B2TestEngine(t)
	r := NewRunner(eng, Hooks{
		DecodeStep: func(_ context.Context, _ EngineSpec, _ TurnRequest, _ ScheduleDecision, _ ControlState) (DecodeResult, error) {
			return DecodeResult{
				Tokens:      2,
				Text:        "ok",
				TauMsPerTok: 5.0,
				TTFTMs:      5.0,
				KVPressure:  0.1,
			}, nil
		},
	})

	ctx := t.Context()
	const iterations = 25
	start := make(chan struct{})
	errCh := make(chan error, 4)
	var wg sync.WaitGroup

	wg.Add(1)
	go func() {
		defer wg.Done()
		<-start
		for i := 0; i < iterations; i++ {
			if _, err := r.HotReload(ctx, HotReloadRequest{
				ComponentID: "decode-v1",
				Plane:       PlaneDecoding,
				Config:      map[string]string{"step": strconv.Itoa(i)},
			}); err != nil {
				errCh <- fmt.Errorf("HotReload(%d): %w", i, err)
				return
			}
			if i%2 == 1 {
				if _, err := r.Rollback(ctx, 0); err != nil {
					errCh <- fmt.Errorf("Rollback(%d): %w", i, err)
					return
				}
			}
		}
	}()

	wg.Add(1)
	go func() {
		defer wg.Done()
		<-start
		for i := 0; i < iterations; i++ {
			if _, err := r.ApplyExternalPolicy(ExternalPolicy{
				Version:          "v1",
				ControlOverrides: &ControlAction{BatchSize: 2, KVTier: "fp8", MaxConcurrency: 2},
				WorkloadRules:    []WorkloadRule{{Name: "cap", BatchCap: 4}},
				CustomParams:     map[string]string{"iter": strconv.Itoa(i)},
			}); err != nil {
				errCh <- fmt.Errorf("ApplyExternalPolicy(%d): %w", i, err)
				return
			}
		}
	}()

	close(start)
	wg.Wait()
	close(errCh)

	for err := range errCh {
		t.Fatal(err)
	}
}
