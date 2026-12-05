package engine

import (
	"context"
	"encoding/json"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

func TestReproDepthExceedsTargetTokensDeadlock(t *testing.T) {
	t.Run("BatchingEngine", func(t *testing.T) {
		cfg := DefaultBatchingEngineConfig()
		cfg.Batcher.Model = testBatcherModel()
		eng, err := NewBatchingEngine(cfg)
		if err != nil {
			t.Fatalf("NewBatchingEngine: %v", err)
		}
		defer func() { _ = eng.Close() }()

		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()

		args, err := json.Marshal(batcherAdmitArgs{
			SessionID:    "depth-deadlock-batcher",
			PromptTokens: []int{1, 2, 3},
			TargetTokens: 1,
			Depth:        32,
		})
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		req, err := eng.Admit(ctx, &abi.ToolCall{
			Tool: "generate",
			Args: abi.Ref{Kind: abi.RefInline, Inline: args},
		})
		if err != nil {
			t.Fatalf("Admit: %v", err)
		}

		type resOut struct {
			res *abi.Result
			err error
		}
		ch := make(chan resOut, 1)
		go func() {
			r, e := req.Result()
			ch <- resOut{res: r, err: e}
		}()

		select {
		case out := <-ch:
			if out.err != nil {
				t.Fatalf("Result: %v", out.err)
			}
			if out.res == nil {
				t.Fatal("Result returned nil")
			}
		case <-time.After(1500 * time.Millisecond):
			cancel()
			t.Fatal("BatchingEngine.Admit/Result deadlocked when Depth (32) > TargetTokens+16 (17) without draining Tokens()")
		}
	})

	t.Run("SingleNodeServingEngine", func(t *testing.T) {
		plan := test14B4ReplicaPlan(t, 8, 4096)
		for i := range plan.Replicas {
			plan.Replicas[i].MaxKVCacheBytes = 1_000_000
		}
		eng, err := NewSingleNodeServingEngine(plan, MultiReplicaConfig{
			BaseBatcherConfig: ContinuousBatcherConfig{Model: testBatcherModel()},
		})
		if err != nil {
			t.Fatalf("NewSingleNodeServingEngine: %v", err)
		}
		defer func() { _ = eng.Close() }()

		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()

		args, err := json.Marshal(clusterAdmitArgs{
			batcherAdmitArgs: batcherAdmitArgs{
				SessionID:    "depth-deadlock-cluster",
				PromptTokens: []int{1, 2, 3},
				TargetTokens: 1,
				Depth:        32,
			},
			KVBytesPerToken: 100,
		})
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		req, err := eng.Admit(ctx, &abi.ToolCall{
			Tool: "generate",
			Args: abi.Ref{Kind: abi.RefInline, Inline: args},
		})
		if err != nil {
			t.Fatalf("Admit: %v", err)
		}

		type resOut struct {
			res *abi.Result
			err error
		}
		ch := make(chan resOut, 1)
		go func() {
			r, e := req.Result()
			ch <- resOut{res: r, err: e}
		}()

		select {
		case out := <-ch:
			if out.err != nil {
				t.Fatalf("Result: %v", out.err)
			}
			if out.res == nil {
				t.Fatal("Result returned nil")
			}
		case <-time.After(1500 * time.Millisecond):
			cancel()
			t.Fatal("SingleNodeServingEngine.Admit/Result deadlocked when Depth (32) > TargetTokens+16 (17) without draining Tokens()")
		}
	})
}
