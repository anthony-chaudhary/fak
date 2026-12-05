package climb

import (
	"bytes"
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

func TestRunnerThreeRungClimb(t *testing.T) {
	sink := &enginekit.MemoryReceiptSink{}
	cfg := Config{
		Objective: Objective{
			Metric:         MetricDecodeTokPerSec,
			HigherIsBetter: true,
		},
		WarmupRuns:  1,
		MeasureRuns: 2,
		MinDeltaPct: 5.0,
		EvalGates: []enginekit.EvalGate{
			enginekit.ParityGate{MinGreedyParity: 0.99},
		},
		ReceiptSink: sink,
	}

	baselineCalls := 0
	measureBaseline := func(context.Context) (Measurement, error) {
		baselineCalls++
		return Measurement{
			Value: 100.0,
			EvalSnapshot: enginekit.EvalSnapshot{
				GreedyParity:    1.0,
				DecodeTokPerSec: 100.0,
			},
		}, nil
	}

	reverted := make(map[string]int)
	applied := make(map[string]int)
	rungMeasureCalls := make(map[string]int)

	rungs := []Rung{
		{
			ID:          "rung-1-regress",
			Description: "regresses throughput by 5%",
			Apply: func(context.Context) error {
				applied["rung-1-regress"]++
				return nil
			},
			Measure: func(context.Context) (Measurement, error) {
				rungMeasureCalls["rung-1-regress"]++
				if rungMeasureCalls["rung-1-regress"] == 1 {
					return Measurement{
						Value: 50.0,
						EvalSnapshot: enginekit.EvalSnapshot{
							GreedyParity: 1.0,
						},
					}, nil
				}
				return Measurement{
					Value: 95.0,
					EvalSnapshot: enginekit.EvalSnapshot{
						GreedyParity:    1.0,
						DecodeTokPerSec: 95.0,
					},
				}, nil
			},
			Revert: func(context.Context) error {
				reverted["rung-1-regress"]++
				return nil
			},
		},
		{
			ID:          "rung-2-gate-fail",
			Description: "improves throughput but breaks parity gate",
			Apply: func(context.Context) error {
				applied["rung-2-gate-fail"]++
				return nil
			},
			Measure: func(context.Context) (Measurement, error) {
				rungMeasureCalls["rung-2-gate-fail"]++
				return Measurement{
					Value: 130.0,
					EvalSnapshot: enginekit.EvalSnapshot{
						GreedyParity:    0.90,
						DecodeTokPerSec: 130.0,
					},
				}, nil
			},
			Revert: func(context.Context) error {
				reverted["rung-2-gate-fail"]++
				return nil
			},
		},
		{
			ID:          "rung-3-win",
			Description: "improves throughput by 20% with parity intact",
			Apply: func(context.Context) error {
				applied["rung-3-win"]++
				return nil
			},
			Measure: func(context.Context) (Measurement, error) {
				rungMeasureCalls["rung-3-win"]++
				return Measurement{
					Value: 120.0,
					EvalSnapshot: enginekit.EvalSnapshot{
						GreedyParity:    1.0,
						DecodeTokPerSec: 120.0,
					},
				}, nil
			},
			Revert: func(context.Context) error {
				reverted["rung-3-win"]++
				return nil
			},
		},
	}

	runner := NewRunner(cfg)
	receipt, err := runner.Run(context.Background(), measureBaseline, rungs)
	if err != nil {
		t.Fatalf("Run() error = %v", err)
	}

	if baselineCalls != 3 {
		t.Fatalf("baselineCalls = %d, want 3 (1 warmup + 2 measure)", baselineCalls)
	}
	for _, id := range []string{"rung-1-regress", "rung-2-gate-fail", "rung-3-win"} {
		if applied[id] != 1 {
			t.Fatalf("applied[%q] = %d, want 1", id, applied[id])
		}
		if rungMeasureCalls[id] != 3 {
			t.Fatalf("rungMeasureCalls[%q] = %d, want 3 (1 warmup + 2 measure)", id, rungMeasureCalls[id])
		}
	}

	if receipt.BaselineValue != 100.0 {
		t.Fatalf("BaselineValue = %.2f, want 100.00", receipt.BaselineValue)
	}
	if receipt.FinalValue != 120.0 {
		t.Fatalf("FinalValue = %.2f, want 120.00", receipt.FinalValue)
	}
	if receipt.WinnerRungID != "rung-3-win" {
		t.Fatalf("WinnerRungID = %q, want %q", receipt.WinnerRungID, "rung-3-win")
	}
	if len(receipt.Rungs) != 3 {
		t.Fatalf("len(Rungs) = %d, want 3", len(receipt.Rungs))
	}

	r1 := receipt.Rungs[0]
	if r1.Kept || !r1.Reverted || reverted["rung-1-regress"] != 1 {
		t.Fatalf("rung 1 = %+v, reverted=%d, want kept=false reverted=true", r1, reverted["rung-1-regress"])
	}
	if r1.DeltaPct != -5.0 {
		t.Fatalf("rung 1 DeltaPct = %.2f, want -5.00 (warmup must be discarded)", r1.DeltaPct)
	}

	r2 := receipt.Rungs[1]
	if r2.Kept || !r2.Reverted || r2.GatesPassed || reverted["rung-2-gate-fail"] != 1 {
		t.Fatalf("rung 2 = %+v, reverted=%d, want kept=false gatesPassed=false reverted=true", r2, reverted["rung-2-gate-fail"])
	}

	r3 := receipt.Rungs[2]
	if !r3.Kept || r3.Reverted || !r3.GatesPassed || reverted["rung-3-win"] != 0 {
		t.Fatalf("rung 3 = %+v, reverted=%d, want kept=true gatesPassed=true reverted=false", r3, reverted["rung-3-win"])
	}
	if r3.DeltaPct != 20.0 {
		t.Fatalf("rung 3 DeltaPct = %.2f, want 20.00", r3.DeltaPct)
	}

	recorded := sink.Receipts()
	if len(recorded) != 1 {
		t.Fatalf("ReceiptSink count = %d, want 1", len(recorded))
	}
	gotReceipt, ok := recorded[0].(ClimbReceipt)
	if !ok {
		t.Fatalf("recorded receipt type = %T, want ClimbReceipt", recorded[0])
	}
	if gotReceipt.WinnerRungID != "rung-3-win" || gotReceipt.FinalValue != 120.0 {
		t.Fatalf("recorded receipt = %+v, want winner=rung-3-win final=120.0", gotReceipt)
	}
}

func TestRunCLI(t *testing.T) {
	t.Run("dry-run json", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		code := RunCLI(&stdout, &stderr, []string{
			"--objective", "ttft_ms",
			"--warmup", "2",
			"--runs", "5",
			"--min-delta", "2.5",
			"--dry-run",
			"--json",
		})
		if code != 0 {
			t.Fatalf("RunCLI() = %d, stderr=%q", code, stderr.String())
		}
		var out struct {
			DryRun bool   `json:"dry_run"`
			Config Config `json:"config"`
		}
		if err := json.Unmarshal(stdout.Bytes(), &out); err != nil {
			t.Fatalf("json.Unmarshal() error = %v", err)
		}
		if !out.DryRun || out.Config.Objective.Metric != MetricTTFTMs || out.Config.Objective.HigherIsBetter {
			t.Fatalf("unexpected dry-run output: %+v", out)
		}
		if out.Config.WarmupRuns != 2 || out.Config.MeasureRuns != 5 || out.Config.MinDeltaPct != 2.5 {
			t.Fatalf("unexpected config: %+v", out.Config)
		}
	})

	t.Run("invalid objective", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		code := RunCLI(&stdout, &stderr, []string{"--objective", "bogus"})
		if code != 2 {
			t.Fatalf("RunCLI() = %d, want 2", code)
		}
		if !strings.Contains(stderr.String(), "unknown objective") {
			t.Fatalf("stderr = %q, want unknown objective", stderr.String())
		}
	})
}
