// SPDX-License-Identifier: Apache-2.0

package modelloadplan

import (
	"errors"
	"slices"
	"testing"
)

func TestHFAccelExtraCanaryAndParallelismGuard(t *testing.T) {
	err := RunCanaryPreflight(CanaryPreflightSpec{
		WorkerCount:   4,
		BannedModules: []string{"cuda_fork_unsafe"},
		LoadedModules: []string{"cuda_fork_unsafe"},
		Probe:         func() error { return nil },
	})
	if !errors.Is(err, ErrCanaryPreflight) {
		t.Fatalf("expected ErrCanaryPreflight for banned module, got %v", err)
	}

	probed := false
	err = RunCanaryPreflight(CanaryPreflightSpec{
		WorkerCount:   4,
		BannedModules: []string{"cuda_fork_unsafe"},
		LoadedModules: []string{"safe_mod"},
		Probe: func() error {
			probed = true
			return nil
		},
	})
	if err != nil || !probed {
		t.Fatalf("expected canary probe to pass, err=%v probed=%v", err, probed)
	}

	if err := ValidateParallelismConfig(ParallelismGuardConfig{
		SequenceParallel: true,
		HasRecurrent:     true,
	}); !errors.Is(err, ErrSilentlyWrongConfig) {
		t.Fatalf("expected ErrSilentlyWrongConfig for SP+recurrent, got %v", err)
	}
	if err := ValidateParallelismConfig(ParallelismGuardConfig{
		ContextParallel: true,
		DropsCausalMask: true,
	}); !errors.Is(err, ErrSilentlyWrongConfig) {
		t.Fatalf("expected ErrSilentlyWrongConfig for CP+drop mask, got %v", err)
	}
}

func TestHFAccelExtraLayerwiseCastAndPipelineStageChain(t *testing.T) {
	if err := ValidateLayerwiseCast(LayerwiseCastSpec{
		StorageDType: "fp8",
		ComputeDType: "bf16",
		NonBlocking:  true,
	}); err != nil {
		t.Fatalf("ValidateLayerwiseCast: %v", err)
	}

	chain, err := NewPipelineStageChain("gpu0", map[int]string{
		0: "gpu0",
		1: "cpu",
		2: "cpu",
	})
	if err != nil {
		t.Fatalf("NewPipelineStageChain: %v", err)
	}
	// Stage 0 already on gpu0 -> no transfer; no prev stage.
	if err := chain.AdvanceStage(0, -1, "cpu"); err != nil {
		t.Fatalf("AdvanceStage(0): %v", err)
	}
	// Stage 1 on cpu -> transfer; stage 0 on gpu0 -> evict to cpu.
	if err := chain.AdvanceStage(1, 0, "cpu"); err != nil {
		t.Fatalf("AdvanceStage(1): %v", err)
	}
	evicted, transferred := chain.Stats()
	if !slices.Equal(evicted, []int{0}) || !slices.Equal(transferred, []int{1}) {
		t.Fatalf("unexpected stats evicted=%v transferred=%v", evicted, transferred)
	}
	if tier, _ := chain.StageTier(0); tier != "cpu" {
		t.Fatalf("expected stage 0 evicted to cpu, got %q", tier)
	}
	if tier, _ := chain.StageTier(1); tier != "gpu0" {
		t.Fatalf("expected stage 1 on gpu0, got %q", tier)
	}
}

func TestHFAccelExtraCheckpointOverridesAndMetaTensor(t *testing.T) {
	ov, err := LoadCheckpointOverrides(CheckpointBundle{
		Step:  42,
		Epoch: 3,
		RNGStates: []RNGStateSnapshot{
			{Rank: 0, Seed: 100, Offset: 7},
			{Rank: 1, Seed: 200, Offset: 9},
		},
	})
	if err != nil {
		t.Fatalf("LoadCheckpointOverrides: %v", err)
	}
	if ov.ResumeStep != 42 || ov.ResumeEpoch != 3 || ov.RNGByRank[1].Seed != 200 {
		t.Fatalf("unexpected overrides: %+v", ov)
	}

	bytes, err := (MetaTensorDescriptor{
		Name:      "model.layers.0.mlp.gate_proj.weight",
		Shape:     []int{4096, 128},
		DType:     "bf16",
		ElemBytes: 2,
	}).PlannedBytes()
	if err != nil || bytes != 1048576 {
		t.Fatalf("PlannedBytes got (%d, %v), want 1048576", bytes, err)
	}
}
