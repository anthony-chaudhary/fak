package ggufload

import (
	"reflect"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
)

type testGQABatchPricer struct {
	kvBytesPerToken int64
	headroom        int64
}

func (p testGQABatchPricer) CohortStateBytes(shape CohortMemoryShape) (int64, error) {
	return int64(shape.Rows)*int64(shape.ContextTokens)*int64(shape.Layers)*p.kvBytesPerToken + p.headroom, nil
}

func (p testGQABatchPricer) PrefillArenaBytes(shape CohortMemoryShape) (int64, error) {
	return 4 * int64(shape.ChunkTokens*shape.Hidden), nil
}

func TestPrefillChunkPlannerMultiModelFamilies(t *testing.T) {
	planners := []struct {
		name    string
		planner PrefillChunkPlanner
		lens    []int
		wantLen int
	}{
		{
			name:    "inkling2-hybrid-cohort",
			planner: PrefillChunkPlanner{ChunkTokens: 512, MixedPromptCap: 64, BaseChunkTokens: 512},
			lens:    []int{600, 128, 12},
			wantLen: 2,
		},
		{
			name:    "qwen38-gqa-cohort",
			planner: PrefillChunkPlanner{ChunkTokens: 256, MixedPromptCap: 64, BaseChunkTokens: 512},
			lens:    []int{300, 100, 50},
			wantLen: 2,
		},
	}

	for _, tc := range planners {
		t.Run(tc.name, func(t *testing.T) {
			chunks := tc.planner.PlanAll(tc.lens)
			if len(chunks) != tc.wantLen {
				t.Fatalf("PlanAll len = %d, want %d", len(chunks), tc.wantLen)
			}
			covered := make([]int, len(tc.lens))
			for _, segs := range chunks {
				for _, sg := range segs {
					covered[sg.Row] += sg.N
				}
			}
			if !reflect.DeepEqual(covered, tc.lens) {
				t.Fatalf("covered = %v, want %v", covered, tc.lens)
			}
			mixed := tc.planner.PlanMixed([]int{400, 10}, []int{0, 10}, []int{1})
			if len(mixed) != 2 || !mixed[1].Last || mixed[1].N != 1 {
				t.Fatalf("PlanMixed = %+v", mixed)
			}
			ladder := tc.planner.ChunkLadder(2048)
			wantLadder := []int{2048, 1024, 512, 256, 128}
			if !reflect.DeepEqual(ladder, wantLadder) {
				t.Fatalf("ChunkLadder(2048) = %v, want %v", ladder, wantLadder)
			}
		})
	}
}

func TestPrefillChunkBoundsAndBatchMemoryPricer(t *testing.T) {
	if err := DefaultPrefillChunkBounds.Validate(512); err != nil {
		t.Fatalf("Validate(512): %v", err)
	}
	if err := DefaultPrefillChunkBounds.Validate(64); err == nil {
		t.Fatalf("Validate(64) = nil, want bounds error")
	}

	pricers := []struct {
		name   string
		pricer BatchMemoryPricer
		shape  CohortMemoryShape
	}{
		{
			name: "inkling2-resident",
			pricer: inkling2CohortPricer{
				hp: model.Inkling2LoopHParams{
					Layers:        4,
					Hidden:        128,
					Heads:         4,
					KVHeads:       2,
					HeadDim:       32,
					ExpertWidth:   256,
					SlidingWindow: 64,
					LocalLayer:    []bool{false, true, false, true},
					CoreStart:     1,
					CoreEnd:       3,
					Passes:        2,
					ConvKernel:    4,
					Experts:       4,
					ExpertsUsed:   2,
				},
			},
			shape: CohortMemoryShape{
				ModelFamily:   "inkling2",
				Vocab:         1024,
				Rows:          2,
				ContextTokens: 64,
				ChunkTokens:   128,
			},
		},
		{
			name:   "qwen38-gqa",
			pricer: testGQABatchPricer{kvBytesPerToken: 256, headroom: 4096},
			shape: CohortMemoryShape{
				ModelFamily:   "qwen38",
				Layers:        4,
				Hidden:        128,
				Vocab:         1024,
				Rows:          2,
				ContextTokens: 64,
				ChunkTokens:   128,
			},
		},
	}

	for _, tc := range pricers {
		t.Run(tc.name, func(t *testing.T) {
			stateBytes, err := tc.pricer.CohortStateBytes(tc.shape)
			if err != nil || stateBytes <= 0 {
				t.Fatalf("CohortStateBytes = (%d, %v), want > 0, nil", stateBytes, err)
			}
			arenaBytes, err := tc.pricer.PrefillArenaBytes(tc.shape)
			if err != nil || arenaBytes <= 0 {
				t.Fatalf("PrefillArenaBytes = (%d, %v), want > 0, nil", arenaBytes, err)
			}
		})
	}
}
