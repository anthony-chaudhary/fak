package enginekit

import (
	"context"
	"encoding/json"
	"math"
	"sync"
	"testing"
	"time"
)

type recordingBillingSink struct {
	mu     sync.Mutex
	events []UsageEvent
}

func (s *recordingBillingSink) RecordUsage(_ context.Context, ev UsageEvent) error {
	s.mu.Lock()
	s.events = append(s.events, ev)
	s.mu.Unlock()
	return nil
}

func (s *recordingBillingSink) snapshot() []UsageEvent {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]UsageEvent, len(s.events))
	copy(out, s.events)
	return out
}

func TestMeteringComponentCommercialMetadata(t *testing.T) {
	c := Component{
		ID:    "kv-pro",
		Plane: PlaneKVMMU,
		Commercial: &ComponentCommercial{
			Tier:           TierCommercial,
			UnitBasis:      "1m_tokens",
			Owner:          "fak-platform",
			CostCenter:     "cc-infer-01",
			RatePerUnitUSD: 0.25,
		},
	}
	raw, err := json.Marshal(c)
	if err != nil {
		t.Fatalf("Marshal: %v", err)
	}
	var decoded Component
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}
	if decoded.Commercial == nil {
		t.Fatalf("expected non-nil Commercial")
	}
	if decoded.Commercial.Tier != TierCommercial || decoded.Commercial.UnitBasis != "1m_tokens" ||
		decoded.Commercial.Owner != "fak-platform" || decoded.Commercial.CostCenter != "cc-infer-01" ||
		decoded.Commercial.RatePerUnitUSD != 0.25 {
		t.Fatalf("unexpected Commercial: %+v", decoded.Commercial)
	}

	plain := Component{ID: "free-sched", Plane: PlaneScheduler}
	plainRaw, err := json.Marshal(plain)
	if err != nil {
		t.Fatalf("Marshal plain: %v", err)
	}
	if string(plainRaw) == "" || json.Valid(plainRaw) == false {
		t.Fatalf("invalid json: %s", plainRaw)
	}
}

func TestMeteringDutyCycleAndCostAttribution(t *testing.T) {
	eng, err := New("meter-engine", "0.1.0").
		WithHardware(HardwareTarget{
			Backend: "cuda",
			Device:  "rtx5090",
			VRAMGB:  32,
			Count:   1,
			Metadata: map[string]string{
				"cost_per_hour_usd": "3.60",
			},
		}).
		WithModel(ModelTarget{ID: "qwen3.8-8b", Family: "qwen3.8", Format: "gguf", ContextWindow: 32768}).
		WithComponent(Component{
			ID:    "base-sched",
			Plane: PlaneScheduler,
			Commercial: &ComponentCommercial{
				Tier: TierFree,
			},
		}).
		WithComponent(Component{
			ID:    "internal-router",
			Plane: PlaneCybernetics,
			Commercial: &ComponentCommercial{
				Tier:           TierInternal,
				UnitBasis:      "turns",
				Owner:          "core",
				CostCenter:     "cc-internal",
				RatePerUnitUSD: 0.001,
			},
		}).
		WithComponent(Component{
			ID:    "metered-kv",
			Plane: PlaneKVMMU,
			Commercial: &ComponentCommercial{
				Tier:           TierMetered,
				UnitBasis:      "1m_tokens",
				Owner:          "kv-team",
				CostCenter:     "cc-kv",
				RatePerUnitUSD: 1.0,
			},
		}).
		WithComponent(Component{
			ID:    "commercial-decode",
			Plane: PlaneDecoding,
			Commercial: &ComponentCommercial{
				Tier:           TierCommercial,
				UnitBasis:      "turns",
				Owner:          "partner-a",
				CostCenter:     "cc-partner",
				RatePerUnitUSD: 0.002,
			},
		}).
		Build()
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	r := NewRunner(eng, Hooks{
		DecodeStep: func(_ context.Context, _ EngineSpec, _ TurnRequest, _ ScheduleDecision, _ ControlState) (DecodeResult, error) {
			return DecodeResult{
				PromptTokens: 400,
				Tokens:       600,
				Text:         "ok",
				TTFTMs:       0,
				TauMsPerTok:  0,
			}, nil
		},
	})

	r.RecordDutyCycleSample(200*time.Millisecond, 600*time.Millisecond, 100*time.Millisecond, 100*time.Millisecond)

	if _, err := r.ExecuteTurn(context.Background(), TurnRequest{
		SessionID: "s-1",
		TenantID:  "t-1",
		Prompt:    "hello",
		MaxTokens: 600,
	}); err != nil {
		t.Fatalf("ExecuteTurn: %v", err)
	}

	snap := r.Metering()
	if snap.TotalTurns != 1 || snap.TotalTokens != 1000 || snap.PromptTokens != 400 || snap.CompletionTokens != 600 {
		t.Fatalf("unexpected counts: %+v", snap)
	}
	if snap.HostHourlyRateUSD != 3.60 {
		t.Fatalf("HostHourlyRateUSD = %v, want 3.60", snap.HostHourlyRateUSD)
	}
	if snap.DutyCycle <= 0.75 || snap.DutyCycle > 1.0 {
		t.Fatalf("DutyCycle = %v, want in (0.75, 1.0]", snap.DutyCycle)
	}
	if len(snap.Components) != 4 {
		t.Fatalf("len(Components) = %d, want 4", len(snap.Components))
	}
	if snap.TierBreakdown[TierInternal].CostUSD <= 0 || snap.TierBreakdown[TierMetered].CostUSD <= 0 || snap.TierBreakdown[TierCommercial].CostUSD <= 0 {
		t.Fatalf("expected positive tier costs, got %+v", snap.TierBreakdown)
	}
	wantCompCost := 0.001 + 0.001 + 0.002
	if math.Abs(snap.ComponentCostUSD-wantCompCost) > 1e-6 {
		t.Fatalf("ComponentCostUSD = %v, want %v", snap.ComponentCostUSD, wantCompCost)
	}
	if snap.CostPerTurnUSD <= 0 || snap.CostPerMillionTokUSD <= 0 {
		t.Fatalf("expected positive unit costs, got turn=%v mtok=%v", snap.CostPerTurnUSD, snap.CostPerMillionTokUSD)
	}
}

func TestMeteringComputeCostSavingsDelta(t *testing.T) {
	before := MeteringSnapshot{
		DutyCycle:            0.50,
		CostPerMillionTokUSD: 2.00,
		CostPerTurnUSD:       0.020,
	}
	after := MeteringSnapshot{
		DutyCycle:            0.75,
		CostPerMillionTokUSD: 1.50,
		CostPerTurnUSD:       0.015,
	}
	delta := ComputeCostSavingsDelta(before, after)
	if !delta.Improved {
		t.Fatalf("expected Improved=true")
	}
	if math.Abs(delta.DeltaCostPerMillionTokUSD-0.50) > 1e-9 {
		t.Fatalf("DeltaCostPerMillionTokUSD = %v, want 0.50", delta.DeltaCostPerMillionTokUSD)
	}
	if math.Abs(delta.SavingsPctPerMillionTok-25.0) > 1e-9 {
		t.Fatalf("SavingsPctPerMillionTok = %v, want 25.0", delta.SavingsPctPerMillionTok)
	}
	if math.Abs(delta.DeltaCostPerTurnUSD-0.005) > 1e-9 {
		t.Fatalf("DeltaCostPerTurnUSD = %v, want 0.005", delta.DeltaCostPerTurnUSD)
	}
	if math.Abs(delta.DeltaDutyCycle-0.25) > 1e-9 {
		t.Fatalf("DeltaDutyCycle = %v, want 0.25", delta.DeltaDutyCycle)
	}

	zero := ComputeCostSavingsDelta(MeteringSnapshot{}, after)
	if zero.Improved || zero.SavingsPctPerMillionTok != 0 {
		t.Fatalf("unexpected zero baseline delta: %+v", zero)
	}
}

func TestBillingSinkIntegrationAndNilSink(t *testing.T) {
	eng, err := New("billing-engine", "0.1.0").
		WithHardware(HardwareTarget{Backend: "cpu", Device: "host", Count: 1}).
		WithModel(ModelTarget{ID: "qwen3.8-8b", Family: "qwen3.8", Format: "gguf", ContextWindow: 32768}).
		WithComponent(Component{
			ID:    "metered-comp",
			Plane: PlaneDecoding,
			Commercial: &ComponentCommercial{
				Tier:           TierMetered,
				UnitBasis:      "turns",
				RatePerUnitUSD: 0.005,
			},
		}).
		Build()
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	nilRunner := NewRunner(eng, Hooks{})
	if _, err := nilRunner.ExecuteTurn(context.Background(), TurnRequest{
		SessionID: "s-nil",
		TenantID:  "t-nil",
		Prompt:    "hi",
		MaxTokens: 4,
	}); err != nil {
		t.Fatalf("ExecuteTurn with nil sink: %v", err)
	}

	sink := &recordingBillingSink{}
	r := NewRunner(eng, Hooks{
		BillingSink: sink,
		CountTokens: func(s string) int { return len(s) },
		DecodeStep: func(_ context.Context, _ EngineSpec, _ TurnRequest, _ ScheduleDecision, _ ControlState) (DecodeResult, error) {
			return DecodeResult{
				Tokens:      12,
				Text:        "reply",
				TTFTMs:      10,
				TauMsPerTok: 2,
			}, nil
		},
	})
	r.SetMeteringConfig(MeteringConfig{HostHourlyRateUSD: 7.20})

	if _, err := r.ExecuteTurn(context.Background(), TurnRequest{
		SessionID: "s-bill-1",
		TenantID:  "tenant-x",
		Prompt:    "hello",
		MaxTokens: 16,
	}); err != nil {
		t.Fatalf("ExecuteTurn: %v", err)
	}
	if _, err := r.ExecuteStream(context.Background(), TurnRequest{
		SessionID: "s-bill-2",
		TenantID:  "tenant-y",
		Prompt:    "world!",
		MaxTokens: 16,
	}, nil); err != nil {
		t.Fatalf("ExecuteStream: %v", err)
	}

	events := sink.snapshot()
	if len(events) != 2 {
		t.Fatalf("len(events) = %d, want 2", len(events))
	}
	if events[0].SessionID != "s-bill-1" || events[0].TenantID != "tenant-x" ||
		events[0].PromptTokens != 5 || events[0].CompletionTokens != 12 || events[0].TotalTokens != 17 ||
		!events[0].Allowed || !events[0].Admitted || events[0].CostUSD < 0.005 {
		t.Fatalf("unexpected first billing event: %+v", events[0])
	}
	if events[1].SessionID != "s-bill-2" || events[1].TenantID != "tenant-y" || events[1].PromptTokens != 6 {
		t.Fatalf("unexpected second billing event: %+v", events[1])
	}
}
