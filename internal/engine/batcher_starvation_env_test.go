package engine

import (
	"context"
	"fmt"
	"testing"
)

func TestBatcherStarvationEnvDefaultOnAndOptOut(t *testing.T) {
	t.Setenv(envBatcherWaitingServedRatio, "")
	t.Setenv(envBatcherMaxWaitingDecodeSteps, "")

	def := DefaultBatchingEngineConfig().Batcher
	if def.WaitingServedRatio != defaultBatcherWaitingServedRatio || def.MaxWaitingDecodeSteps != defaultBatcherMaxWaitingDecodeSteps {
		t.Fatalf("default starvation config = (%v, %d), want (%v, %d)",
			def.WaitingServedRatio, def.MaxWaitingDecodeSteps,
			defaultBatcherWaitingServedRatio, defaultBatcherMaxWaitingDecodeSteps)
	}

	t.Setenv(envBatcherWaitingServedRatio, "2.5")
	t.Setenv(envBatcherMaxWaitingDecodeSteps, "4")
	ov := DefaultBatchingEngineConfig().Batcher
	if ov.WaitingServedRatio != 2.5 || ov.MaxWaitingDecodeSteps != 4 {
		t.Fatalf("override starvation config = (%v, %d), want (2.5, 4)", ov.WaitingServedRatio, ov.MaxWaitingDecodeSteps)
	}

	for _, disable := range []string{"0", "false", "no", "off"} {
		t.Setenv(envBatcherWaitingServedRatio, disable)
		t.Setenv(envBatcherMaxWaitingDecodeSteps, disable)
		off := DefaultBatchingEngineConfig().Batcher
		if off.WaitingServedRatio != 0 || off.MaxWaitingDecodeSteps != 0 {
			t.Fatalf("disable=%q starvation config = (%v, %d), want (0, 0)", disable, off.WaitingServedRatio, off.MaxWaitingDecodeSteps)
		}
	}
}

func TestBatcherStarvationEnvReachesBatcher(t *testing.T) {
	runFirstPhase := func(t *testing.T, disableEnv string) BatchPhase {
		t.Helper()
		t.Setenv(envBatcherWaitingServedRatio, disableEnv)
		t.Setenv(envBatcherMaxWaitingDecodeSteps, disableEnv)
		cfg := DefaultBatchingEngineConfig().Batcher
		cfg.MaxSlots = 8
		cfg.PrefillBudget = 2
		cfg.Model = testBatcherModel()
		cb, err := NewContinuousBatcher(cfg)
		if err != nil {
			t.Fatalf("NewContinuousBatcher: %v", err)
		}
		t.Cleanup(func() { _ = cb.Close() })
		for i := 0; i < 4; i++ {
			if _, err := cb.Submit(&SubagentRequest{SessionID: fmt.Sprintf("dec-%d", i), PromptTokens: []int{i + 1}, TargetTokens: 100}); err != nil {
				t.Fatalf("Submit decoder %d: %v", i, err)
			}
		}
		if _, err := cb.Submit(&SubagentRequest{SessionID: "waiting", PromptTokens: []int{1, 2, 3, 4, 5, 6}, TargetTokens: 1, ChunkedPrefill: true}); err != nil {
			t.Fatalf("Submit waiting: %v", err)
		}
		res, err := cb.StepPhase(context.Background())
		if err != nil {
			t.Fatalf("StepPhase: %v", err)
		}
		return res.Phase
	}

	if got := runFirstPhase(t, ""); got != PhaseDecode {
		t.Fatalf("default-on first phase = %v, want %v", got, PhaseDecode)
	}
	if got := runFirstPhase(t, "0"); got != PhasePrefill {
		t.Fatalf("opt-out=0 first phase = %v, want %v", got, PhasePrefill)
	}
	if got := runFirstPhase(t, "false"); got != PhasePrefill {
		t.Fatalf("opt-out=false first phase = %v, want %v", got, PhasePrefill)
	}
}
