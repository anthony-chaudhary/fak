package climb

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

type stubPriorScorer struct {
	scores map[string]PriorScore
}

func (s *stubPriorScorer) Score(_ context.Context, cand PriorCandidate) (PriorScore, error) {
	if ps, ok := s.scores[cand.ID]; ok {
		return ps, nil
	}
	return PriorScore{ExpectedGain: 1, Cost: 1}, nil
}

type stubStaticGate struct {
	reject map[string]StaticGateResult
}

func (g *stubStaticGate) Check(_ context.Context, in StaticCheckInput) (StaticGateResult, error) {
	if res, ok := g.reject[in.CandidateName]; ok {
		return res, nil
	}
	return StaticGateResult{Passed: true}, nil
}

func TestRunnerPriorScorerReordersByExpectedGainOverCost(t *testing.T) {
	scorer := &stubPriorScorer{
		scores: map[string]PriorScore{
			"low-ratio":  {ExpectedGain: 4.0, Cost: 4.0, RootCausePipe: "lsu"},
			"tie-first":  {ExpectedGain: 6.0, Cost: 2.0, RootCausePipe: "fma"},
			"tie-second": {ExpectedGain: 9.0, Cost: 3.0, RootCausePipe: "fma"},
			"high-ratio": {ExpectedGain: 10.0, Cost: 2.0, RootCausePipe: "alu"},
		},
	}

	var execOrder []string
	makeRung := func(id string, val float64) Rung {
		return Rung{
			ID:         id,
			KernelName: "kern_" + id,
			OpFamily:   "gemv",
			Arch:       "sm_89",
			Apply: func(context.Context) error {
				execOrder = append(execOrder, id)
				return nil
			},
			Measure: func(context.Context) (Measurement, error) {
				return Measurement{
					Value: val,
					EvalSnapshot: enginekit.EvalSnapshot{
						GreedyParity:    1.0,
						DecodeTokPerSec: val,
					},
				}, nil
			},
		}
	}

	runner := NewRunner(Config{
		Objective:   Objective{Metric: MetricDecodeTokPerSec, HigherIsBetter: true},
		MeasureRuns: 1,
		MinDeltaPct: 1.0,
		PriorScorer: scorer,
	})

	receipt, err := runner.Run(
		context.Background(),
		func(context.Context) (Measurement, error) {
			return Measurement{Value: 100, EvalSnapshot: enginekit.EvalSnapshot{GreedyParity: 1.0}}, nil
		},
		[]Rung{
			makeRung("low-ratio", 101),
			makeRung("tie-first", 105),
			makeRung("tie-second", 106),
			makeRung("high-ratio", 110),
		},
	)
	if err != nil {
		t.Fatalf("Run: %v", err)
	}

	wantOrder := []string{"high-ratio", "tie-first", "tie-second", "low-ratio"}
	if len(execOrder) != len(wantOrder) {
		t.Fatalf("execOrder = %v, want %v", execOrder, wantOrder)
	}
	for i := range wantOrder {
		if execOrder[i] != wantOrder[i] {
			t.Fatalf("execOrder[%d] = %q, want %q (full=%v)", i, execOrder[i], wantOrder[i], execOrder)
		}
		if receipt.Rungs[i].PriorScore == nil {
			t.Fatalf("receipt.Rungs[%d].PriorScore is nil", i)
		}
	}
}

func TestRunnerStaticGateRejectsWithoutApplyOrMeasure(t *testing.T) {
	gate := &stubStaticGate{
		reject: map[string]StaticGateResult{
			"bad-spill": {
				Passed:   false,
				Reason:   "local memory spill exceeds floor",
				Findings: []string{"STL.E detected", "reg_count=168"},
			},
		},
	}

	var badApply, badMeasure, badRevert int32
	var goodApply, goodMeasure int32

	runner := NewRunner(Config{
		Objective:   Objective{Metric: MetricDecodeTokPerSec, HigherIsBetter: true},
		MeasureRuns: 1,
		MinDeltaPct: 5.0,
		StaticGate:  gate,
	})

	receipt, err := runner.Run(
		context.Background(),
		func(context.Context) (Measurement, error) {
			return Measurement{Value: 100, EvalSnapshot: enginekit.EvalSnapshot{GreedyParity: 1.0}}, nil
		},
		[]Rung{
			{
				ID:             "bad-spill",
				KernelName:     "kern_bad",
				RegCount:       168,
				LocalSizeBytes: 512,
				Apply: func(context.Context) error {
					atomic.AddInt32(&badApply, 1)
					return nil
				},
				Measure: func(context.Context) (Measurement, error) {
					atomic.AddInt32(&badMeasure, 1)
					return Measurement{Value: 200}, nil
				},
				Revert: func(context.Context) error {
					atomic.AddInt32(&badRevert, 1)
					return nil
				},
			},
			{
				ID:         "good-clean",
				KernelName: "kern_good",
				Apply: func(context.Context) error {
					atomic.AddInt32(&goodApply, 1)
					return nil
				},
				Measure: func(context.Context) (Measurement, error) {
					atomic.AddInt32(&goodMeasure, 1)
					return Measurement{Value: 120, EvalSnapshot: enginekit.EvalSnapshot{GreedyParity: 1.0}}, nil
				},
			},
		},
	)
	if err != nil {
		t.Fatalf("Run: %v", err)
	}

	if badApply != 0 || badMeasure != 0 || badRevert != 0 {
		t.Fatalf("statically rejected rung invoked hooks: apply=%d measure=%d revert=%d", badApply, badMeasure, badRevert)
	}
	if goodApply != 1 || goodMeasure != 1 {
		t.Fatalf("good rung expected 1 apply & 1 measure, got apply=%d measure=%d", goodApply, goodMeasure)
	}
	if len(receipt.Rungs) != 2 {
		t.Fatalf("len(Rungs) = %d, want 2", len(receipt.Rungs))
	}
	if !receipt.Rungs[0].StaticRejected || receipt.Rungs[0].Kept {
		t.Fatalf("rung 0 expected StaticRejected=true Kept=false, got %+v", receipt.Rungs[0])
	}
	if len(receipt.Rungs[0].StaticFindings) != 2 {
		t.Fatalf("rung 0 StaticFindings = %v, want 2 findings", receipt.Rungs[0].StaticFindings)
	}
	if !receipt.Rungs[1].Kept || receipt.WinnerRungID != "good-clean" {
		t.Fatalf("rung 1 expected Kept=true WinnerRungID=good-clean, got kept=%v winner=%q", receipt.Rungs[1].Kept, receipt.WinnerRungID)
	}
}

func TestRunnerWinnerPairSinkReceivesValidRecordsOnKeptOnly(t *testing.T) {
	var buf bytes.Buffer
	writerSink := NewJSONLWinnerPairSink(&buf)

	gate := &stubStaticGate{
		reject: map[string]StaticGateResult{
			"static-bad": {Passed: false, Reason: "bank conflict"},
		},
	}
	scorer := &stubPriorScorer{
		scores: map[string]PriorScore{
			"static-bad": {ExpectedGain: 5, Cost: 1, RootCausePipe: "lsu"},
			"regress":    {ExpectedGain: 3, Cost: 1, RootCausePipe: "alu"},
			"winner":     {ExpectedGain: 10, Cost: 1, RootCausePipe: "fma"},
		},
	}

	runner := NewRunner(Config{
		Objective:      Objective{Metric: MetricDecodeTokPerSec, HigherIsBetter: true},
		MeasureRuns:    1,
		MinDeltaPct:    5.0,
		PriorScorer:    scorer,
		StaticGate:     gate,
		WinnerPairSink: writerSink,
	})

	_, err := runner.Run(
		context.Background(),
		func(context.Context) (Measurement, error) {
			return Measurement{Value: 100, EvalSnapshot: enginekit.EvalSnapshot{GreedyParity: 1.0}}, nil
		},
		[]Rung{
			{
				ID:          "winner",
				Description: "fused warp reduce",
				KernelName:  "gemv_fused_v2",
				OpFamily:    "gemv",
				Arch:        "sm_89",
				SourcePath:  "kernels/gemv.cu",
				Disasm:      "FFMA R4, R2, R3, R4\nSHFL.DOWN R5, R4, 0x10",
				Measure: func(context.Context) (Measurement, error) {
					return Measurement{Value: 125, EvalSnapshot: enginekit.EvalSnapshot{GreedyParity: 1.0}}, nil
				},
			},
			{
				ID:         "static-bad",
				KernelName: "gemv_bad",
				Measure: func(context.Context) (Measurement, error) {
					return Measurement{Value: 200}, nil
				},
			},
			{
				ID:         "regress",
				KernelName: "gemv_slow",
				Measure: func(context.Context) (Measurement, error) {
					return Measurement{Value: 90, EvalSnapshot: enginekit.EvalSnapshot{GreedyParity: 1.0}}, nil
				},
			},
		},
	)
	if err != nil {
		t.Fatalf("Run: %v", err)
	}

	lines := strings.Split(strings.TrimSpace(buf.String()), "\n")
	if len(lines) != 1 {
		t.Fatalf("expected 1 winner pair record, got %d: %s", len(lines), buf.String())
	}

	var pair WinnerClimbPair
	if err := json.Unmarshal([]byte(lines[0]), &pair); err != nil {
		t.Fatalf("unmarshal WinnerClimbPair: %v", err)
	}
	if pair.Schema != WinnerClimbPairSchema {
		t.Fatalf("Schema = %q, want %q", pair.Schema, WinnerClimbPairSchema)
	}
	if pair.KernelBefore != "baseline" || pair.KernelAfter != "gemv_fused_v2" {
		t.Fatalf("kernels = %q -> %q", pair.KernelBefore, pair.KernelAfter)
	}
	if pair.RootCausePipe != "fma" || pair.OpFamily != "gemv" || pair.TargetArch != "sm_89" {
		t.Fatalf("unexpected pair metadata: %+v", pair)
	}
	if len(pair.AfterSASSOrIR) != 2 {
		t.Fatalf("AfterSASSOrIR = %v, want 2 lines", pair.AfterSASSOrIR)
	}

	filePath := filepath.Join(t.TempDir(), "pairs", "winners.jsonl")
	fileSink := NewFileWinnerPairSink(filePath)
	if err := fileSink.RecordWinnerPair(context.Background(), pair); err != nil {
		t.Fatalf("RecordWinnerPair file: %v", err)
	}
	raw, err := os.ReadFile(filePath)
	if err != nil {
		t.Fatalf("read file sink: %v", err)
	}
	if !strings.Contains(string(raw), WinnerClimbPairSchema) {
		t.Fatalf("file sink output missing schema: %s", string(raw))
	}
}

type countingReloader struct {
	calls atomic.Int32
	order []string
}

func (c *countingReloader) Load(_ context.Context, req enginekit.HotReloadRequest, _ enginekit.EngineSpec) (enginekit.LoadedComponent, error) {
	c.calls.Add(1)
	variant := req.Config["variant"]
	c.order = append(c.order, variant)
	tau := 10.0
	if variant == "fast" {
		tau = 5.0
	} else if variant == "faster" {
		tau = 4.0
	} else if variant == "slow" {
		tau = 14.0
	}
	hooks := &enginekit.Hooks{
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, turn enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
			return enginekit.DecodeResult{
				Text:        "ok:" + turn.Prompt,
				Tokens:      4,
				TauMsPerTok: tau,
				TTFTMs:      10.0,
				KVPressure:  0.1,
			}, nil
		},
	}
	return enginekit.LoadedComponent{
		Component: enginekit.Component{
			ID:         req.ComponentID,
			Plane:      req.Plane,
			Provenance: enginekit.Provenance{Source: "test", Version: variant},
		},
		Hooks:          hooks,
		ArtifactDigest: "digest-" + variant,
	}, nil
}

func TestHotReloadClimbPriorScorerStaticGateAndWinnerSink(t *testing.T) {
	eng, err := enginekit.New("prior-hotreload-engine", "0.1.0").
		WithHardware(enginekit.HardwareTarget{Backend: "cuda", Device: "rtx4090", VRAMGB: 24, Count: 1}).
		WithModel(enginekit.ModelTarget{ID: "qwen3.8-8b", Family: "qwen3.8", Format: "gguf", ContextWindow: 32768}).
		WithUseCase(enginekit.UseCaseProfile{Audience: "local-dev", UseCase: "hotreload-climb"}).
		WithComponent(enginekit.Component{
			ID:         "decode-k",
			Plane:      enginekit.PlaneDecoding,
			Provenance: enginekit.Provenance{Source: "builtin", Version: "1.0.0"},
		}).
		WithCyber(enginekit.CyberPolicy{Posture: enginekit.CyberDefaultOpen, SignedReceipts: true}).
		Build()
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	runner := enginekit.NewRunner(eng, enginekit.Hooks{
		DecodeStep: func(_ context.Context, _ enginekit.EngineSpec, turn enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
			return enginekit.DecodeResult{Text: "ok:" + turn.Prompt, Tokens: 4, TauMsPerTok: 10.0, TTFTMs: 10.0, KVPressure: 0.1}, nil
		},
	})
	loader := &countingReloader{}
	runner.RegisterLoader(enginekit.PlaneDecoding, loader)

	scorer := &stubPriorScorer{
		scores: map[string]PriorScore{
			"slow-cand":   {ExpectedGain: 1, Cost: 2, RootCausePipe: "lsu"},
			"static-bad":  {ExpectedGain: 20, Cost: 1, RootCausePipe: "lsu"},
			"fast-cand":   {ExpectedGain: 8, Cost: 1, RootCausePipe: "fma"},
			"faster-cand": {ExpectedGain: 12, Cost: 1, RootCausePipe: "fma"},
		},
	}
	gate := &stubStaticGate{
		reject: map[string]StaticGateResult{
			"static-bad": {Passed: false, Reason: "uncoalesced global load", Findings: []string{"LDG.E.32"}},
		},
	}
	var sinkBuf bytes.Buffer
	sink := NewJSONLWinnerPairSink(&sinkBuf)

	report, err := RunHotReloadClimb(context.Background(), runner, HotReloadClimbConfig{
		ComponentID:    "decode-k",
		Plane:          enginekit.PlaneDecoding,
		ProbePrompts:   []string{"hello"},
		PriorScorer:    scorer,
		StaticGate:     gate,
		WinnerPairSink: sink,
		Candidates: []HotReloadCandidate{
			{Name: "slow-cand", KernelName: "k_slow", OpFamily: "gemv", Arch: "sm_89", Config: map[string]string{"variant": "slow"}},
			{Name: "static-bad", KernelName: "k_bad", OpFamily: "gemv", Arch: "sm_89", Config: map[string]string{"variant": "bad"}},
			{Name: "fast-cand", KernelName: "k_fast", OpFamily: "gemv", Arch: "sm_89", Config: map[string]string{"variant": "fast"}},
			{Name: "faster-cand", KernelName: "k_faster", OpFamily: "gemv", Arch: "sm_89", Disasm: "HMMA.16816.F32", Config: map[string]string{"variant": "faster"}},
		},
	})
	if err != nil {
		t.Fatalf("RunHotReloadClimb: %v", err)
	}

	if loader.calls.Load() != 3 {
		t.Fatalf("loader calls = %d, want 3 (static-bad must skip HotReload)", loader.calls.Load())
	}
	wantLoadOrder := []string{"faster", "fast", "slow"}
	if strings.Join(loader.order, ",") != strings.Join(wantLoadOrder, ",") {
		t.Fatalf("load order = %v, want %v", loader.order, wantLoadOrder)
	}
	if report.StaticRejectedRungs != 1 {
		t.Fatalf("StaticRejectedRungs = %d, want 1", report.StaticRejectedRungs)
	}
	if !report.Rungs[0].StaticRejected || report.Rungs[0].Name != "static-bad" {
		t.Fatalf("expected first rung to be static-bad StaticRejected=true, got %+v", report.Rungs[0])
	}
	if report.KeptRungs != 1 {
		t.Fatalf("KeptRungs = %d, want 1", report.KeptRungs)
	}

	lines := strings.Split(strings.TrimSpace(sinkBuf.String()), "\n")
	if len(lines) != 1 {
		t.Fatalf("expected 1 winner pair, got %d: %s", len(lines), sinkBuf.String())
	}
	var pair WinnerClimbPair
	if err := json.Unmarshal([]byte(lines[0]), &pair); err != nil {
		t.Fatalf("unmarshal pair: %v", err)
	}
	if pair.Schema != WinnerClimbPairSchema || pair.KernelAfter != "k_faster" || pair.Backend != "cuda" {
		t.Fatalf("unexpected winner pair: %+v", pair)
	}
}
