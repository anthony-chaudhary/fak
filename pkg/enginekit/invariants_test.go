package enginekit_test

import (
	"context"
	"encoding/json"
	"math"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

func TestComposableInvariantsAndEvalGatesWithoutCyberBoilerplate(t *testing.T) {
	sink := &enginekit.MemoryReceiptSink{}
	eng, err := validBaseBuilder().
		WithInvariants(
			enginekit.Invariant{
				Name:   "greedy-parity",
				Kind:   "parity",
				Params: map[string]any{"min_greedy_parity": 1.0},
			},
			enginekit.Invariant{
				Name:   "ctx-concurrency",
				Kind:   "concurrency_context",
				Params: map[string]any{"min_context_window": 32768, "min_concurrency": 8},
			},
		).
		WithEvalGates(
			enginekit.ParityGate{MinGreedyParity: 1.0},
			enginekit.ConcurrencyContextGate{MinContextWindow: 32768, MinConcurrency: 8},
		).
		WithReceiptSink(sink).
		Build()
	if err != nil {
		t.Fatalf("Build() failed: %v", err)
	}

	if got := len(eng.Spec().Invariants); got != 2 {
		t.Fatalf("got %d invariants, want 2", got)
	}
	if got := len(eng.EvalGates()); got != 2 {
		t.Fatalf("got %d eval gates, want 2", got)
	}
	if eng.ReceiptSink() == nil {
		t.Fatal("expected non-nil ReceiptSink")
	}

	ctx := context.Background()
	passingSnap := enginekit.EvalSnapshot{
		GreedyParity:    1.0,
		ContextWindow:   32768,
		Concurrency:     8,
		VRAMGB:          24.0,
		TTFTMs:          35.0,
		TPOTMs:          12.0,
		DecodeTokPerSec: 83.3,
	}
	ok, results := enginekit.EvaluateGates(ctx, passingSnap, eng.EvalGates())
	if !ok {
		t.Fatalf("expected passing snapshot to pass all gates, got %+v", results)
	}
	for _, r := range results {
		if !r.Passed {
			t.Fatalf("expected gate %q to pass, got %+v", r.Gate, r)
		}
	}
	if err := eng.ReceiptSink().Record(ctx, results); err != nil {
		t.Fatalf("Record() failed: %v", err)
	}
	if got := len(sink.Receipts()); got != 1 {
		t.Fatalf("got %d receipts, want 1", got)
	}

	t.Run("rejects_low_parity", func(t *testing.T) {
		snap := passingSnap
		snap.GreedyParity = 0.92
		ok, results := enginekit.EvaluateGates(ctx, snap, eng.EvalGates())
		if ok {
			t.Fatal("expected parity 0.92 to fail")
		}
		if results[0].Passed || results[0].Gate != "parity" {
			t.Fatalf("unexpected parity result: %+v", results[0])
		}
		if results[0].Measured != 0.92 || results[0].Threshold != 1.0 || results[0].Reason == "" {
			t.Fatalf("incomplete parity EvalResult: %+v", results[0])
		}
		if !results[1].Passed {
			t.Fatalf("expected concurrency_context gate to pass, got %+v", results[1])
		}
	})

	t.Run("rejects_low_concurrency", func(t *testing.T) {
		snap := passingSnap
		snap.Concurrency = 4
		ok, results := enginekit.EvaluateGates(ctx, snap, eng.EvalGates())
		if ok {
			t.Fatal("expected concurrency 4 to fail")
		}
		if results[1].Passed || results[1].Gate != "concurrency_context" {
			t.Fatalf("unexpected concurrency result: %+v", results[1])
		}
		if results[1].Measured != 4 || results[1].Threshold != 8 || results[1].Reason == "" {
			t.Fatalf("incomplete concurrency EvalResult: %+v", results[1])
		}
	})
}

func TestBuiltinGatesAndReceiptSinks(t *testing.T) {
	ctx := context.Background()
	gates := []enginekit.EvalGate{
		enginekit.MemoryEnvelopeGate{MaxVRAMGB: 24.0},
		enginekit.LatencySLOGate{MaxTTFTMs: 50.0, MaxTPOTMs: 15.0},
		enginekit.CustomEvalGate{
			GateName: "decode_floor",
			Fn: func(_ context.Context, snap enginekit.EvalSnapshot) enginekit.EvalResult {
				return enginekit.EvalResult{
					Passed:    snap.DecodeTokPerSec >= 60.0,
					Measured:  snap.DecodeTokPerSec,
					Threshold: 60.0,
				}
			},
		},
	}

	ok, results := enginekit.EvaluateGates(ctx, enginekit.EvalSnapshot{
		VRAMGB:          26.5,
		TTFTMs:          60.0,
		TPOTMs:          10.0,
		DecodeTokPerSec: 45.0,
	}, gates)
	if ok {
		t.Fatal("expected gates to fail")
	}
	if len(results) != 3 {
		t.Fatalf("got %d results, want 3", len(results))
	}
	if results[0].Passed || results[0].Gate != "memory_envelope" {
		t.Fatalf("unexpected memory result: %+v", results[0])
	}
	if results[1].Passed || results[1].Gate != "latency_slo" {
		t.Fatalf("unexpected latency result: %+v", results[1])
	}
	if results[2].Passed || results[2].Gate != "decode_floor" {
		t.Fatalf("unexpected custom result: %+v", results[2])
	}

	nilCustom := enginekit.CustomEvalGate{}
	res := nilCustom.Evaluate(ctx, enginekit.EvalSnapshot{})
	if res.Passed || res.Gate != "custom" {
		t.Fatalf("unexpected nil custom result: %+v", res)
	}

	var noop enginekit.NoopReceiptSink
	if err := noop.Record(ctx, "ignored"); err != nil {
		t.Fatalf("NoopReceiptSink.Record() failed: %v", err)
	}

	mem := &enginekit.MemoryReceiptSink{}
	var wg sync.WaitGroup
	for i := range 16 {
		wg.Add(1)
		go func(n int) {
			defer wg.Done()
			_ = mem.Record(ctx, n)
		}(i)
	}
	wg.Wait()
	if got := len(mem.Receipts()); got != 16 {
		t.Fatalf("got %d concurrent receipts, want 16", got)
	}
}

func TestSpecInvariantsJSONRoundTrip(t *testing.T) {
	eng, err := validBaseBuilder().
		WithInvariants(enginekit.Invariant{
			Name:   "vram-cap",
			Kind:   "memory_envelope",
			Params: map[string]any{"max_vram_gb": 24.0},
		}).
		Build()
	if err != nil {
		t.Fatalf("Build() failed: %v", err)
	}

	raw, err := json.Marshal(eng.Spec())
	if err != nil {
		t.Fatalf("Marshal() failed: %v", err)
	}
	var decoded enginekit.EngineSpec
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("Unmarshal() failed: %v", err)
	}
	if len(decoded.Invariants) != 1 || decoded.Invariants[0].Name != "vram-cap" {
		t.Fatalf("unexpected decoded invariants: %+v", decoded.Invariants)
	}
}

func TestParityKLAndTopKOverlapGatesFailClosedAndAssess(t *testing.T) {
	ctx := context.Background()
	klPass := 8e-5
	klFail := 2e-3
	ovPass := 0.99
	ovFail := 0.92
	cos := 0.999995

	parityRes := (enginekit.ParityGate{MinGreedyParity: 0.99}).Evaluate(ctx, enginekit.EvalSnapshot{GreedyParity: 0.92})
	if parityRes.Passed || parityRes.Assessment == nil || parityRes.Assessment.Band != enginekit.BandPoor {
		t.Fatalf("expected ParityGate fail with poor assessment, got %+v", parityRes)
	}

	klGate := enginekit.KLDivergenceGate{MaxKLNats: 1e-4}
	if klGate.Name() != "kl_divergence" {
		t.Fatalf("KLDivergenceGate.Name() = %q, want kl_divergence", klGate.Name())
	}
	klNilRes := klGate.Evaluate(ctx, enginekit.EvalSnapshot{})
	if klNilRes.Passed || klNilRes.Assessment == nil || klNilRes.Assessment.Band != enginekit.BandFail {
		t.Fatalf("expected nil KLDivergenceNats to fail closed, got %+v", klNilRes)
	}
	klNaN := math.NaN()
	klNaNRes := klGate.Evaluate(ctx, enginekit.EvalSnapshot{KLDivergenceNats: &klNaN})
	if klNaNRes.Passed || klNaNRes.Assessment == nil || klNaNRes.Assessment.Band != enginekit.BandFail {
		t.Fatalf("expected NaN KLDivergenceNats to fail closed, got %+v", klNaNRes)
	}
	klHighRes := klGate.Evaluate(ctx, enginekit.EvalSnapshot{KLDivergenceNats: &klFail})
	if klHighRes.Passed || klHighRes.Assessment == nil || klHighRes.Assessment.Band != enginekit.BandCaution {
		t.Fatalf("expected high KLDivergenceNats to fail, got %+v", klHighRes)
	}
	klPassRes := klGate.Evaluate(ctx, enginekit.EvalSnapshot{KLDivergenceNats: &klPass, CosineMin: &cos})
	if !klPassRes.Passed || klPassRes.Assessment == nil || klPassRes.Assessment.Band != enginekit.BandPass {
		t.Fatalf("expected passing KLDivergenceNats, got %+v", klPassRes)
	}

	ovGate := enginekit.TopKOverlapGate{MinTopKOverlap: 0.97, TopK: 0}
	if ovGate.Name() != "topk_overlap" {
		t.Fatalf("TopKOverlapGate.Name() = %q, want topk_overlap", ovGate.Name())
	}
	ovNilRes := ovGate.Evaluate(ctx, enginekit.EvalSnapshot{})
	if ovNilRes.Passed || ovNilRes.Assessment == nil || ovNilRes.Assessment.Band != enginekit.BandFail {
		t.Fatalf("expected nil TopKOverlap to fail closed, got %+v", ovNilRes)
	}
	ovNeg := -0.1
	ovNegRes := ovGate.Evaluate(ctx, enginekit.EvalSnapshot{TopKOverlap: &ovNeg})
	if ovNegRes.Passed || ovNegRes.Assessment == nil || ovNegRes.Assessment.Band != enginekit.BandFail {
		t.Fatalf("expected negative TopKOverlap to fail closed, got %+v", ovNegRes)
	}
	ovLowRes := ovGate.Evaluate(ctx, enginekit.EvalSnapshot{TopKOverlap: &ovFail})
	if ovLowRes.Passed || ovLowRes.Assessment == nil || ovLowRes.Assessment.Band != enginekit.BandPoor {
		t.Fatalf("expected 0.92 TopKOverlap to fail with poor band, got %+v", ovLowRes)
	}
	ovPassRes := ovGate.Evaluate(ctx, enginekit.EvalSnapshot{TopKOverlap: &ovPass})
	if !ovPassRes.Passed || ovPassRes.Assessment == nil || ovPassRes.Assessment.Band != enginekit.BandPass {
		t.Fatalf("expected 0.99 TopKOverlap to pass, got %+v", ovPassRes)
	}
}
