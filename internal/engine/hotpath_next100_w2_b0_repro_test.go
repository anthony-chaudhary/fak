package engine

import (
	"context"
	"encoding/json"
	"errors"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

func TestHotPathNext100Bug11_SingleNodeServingEngineNilModel(t *testing.T) {
	newNilModelEngine := func(t *testing.T) *SingleNodeServingEngine {
		t.Helper()
		plan := PlanSingleNodePlacement(SingleNodePlacementRequest{
			Box: SingleNodeBoxSpec{
				GPUCount:        1,
				PerGPUVRAMBytes: 24 * bytesPerGiB,
				Interconnect:    InterconnectPCIe,
			},
			Model: SingleNodeModelSpec{
				ModelID:              "Qwen3.8-4B-Q4",
				TotalWeightBytes:     4 * bytesPerGiB,
				AttnLayers:           32,
				NumAttentionHeads:    32,
				NumKVHeads:           8,
				KVBytesPerToken:      32 * 1024,
				RuntimeOverheadBytes: 512 * bytesPerMiB,
			},
			Workload: SingleNodeWorkloadSpec{
				ConcurrentSlots:    2,
				MinSlotsPerReplica: 2,
				ContextTokens:      2048,
			},
		})
		if !plan.Admitted || plan.DP != 1 || plan.TP != 1 {
			t.Fatalf("expected admitted 1-GPU plan, got %+v", plan)
		}
		eng, err := NewSingleNodeServingEngine(plan, MultiReplicaConfig{
			BaseBatcherConfig: ContinuousBatcherConfig{},
		})
		if err != nil {
			t.Fatalf("NewSingleNodeServingEngine: %v", err)
		}
		t.Cleanup(func() { _ = eng.Close() })
		return eng
	}

	t.Run("Admit_and_Result", func(t *testing.T) {
		eng := newNilModelEngine(t)
		ctx, cancel := context.WithTimeout(t.Context(), time.Second)
		defer cancel()

		args, err := json.Marshal(clusterAdmitArgs{
			batcherAdmitArgs: batcherAdmitArgs{
				SessionID:    "nil-model-admit",
				PromptTokens: []int{1, 2, 3},
				TargetTokens: 2,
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
			if !errors.Is(err, ErrNoModelLoaded) {
				t.Fatalf("Admit err = %v, want ErrNoModelLoaded", err)
			}
			return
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
			if !errors.Is(out.err, ErrNoModelLoaded) {
				t.Fatalf("Result err = %v, want ErrNoModelLoaded", out.err)
			}
		case <-ctx.Done():
			t.Fatal("SingleNodeServingEngine.Admit/Result hung until timeout instead of returning ErrNoModelLoaded")
		}
	})

	t.Run("run_terminates_on_ErrNoModelLoaded", func(t *testing.T) {
		eng := newNilModelEngine(t)
		ctx, cancel := context.WithTimeout(t.Context(), time.Second)
		defer cancel()

		rctx, rcancel := context.WithCancel(ctx)
		defer rcancel()
		br := &batcherRequest{
			sessionID: "nil-model-run",
			tool:      "generate",
			engine:    EngineIDSingleNodeCluster,
			tokens:    make(chan abi.EngineToken, 16),
			done:      make(chan struct{}),
			ctx:       rctx,
			cancel:    rcancel,
			putCtx:    ctx,
		}
		sr := &singleNodeEngineRequest{
			batcherRequest: br,
			route:          &ReplicaRouteReceipt{ReplicaIndex: 0},
		}

		eng.mu.Lock()
		eng.requests[br.sessionID] = sr
		eng.mu.Unlock()
		eng.signal()

		type resOut struct {
			res *abi.Result
			err error
		}
		ch := make(chan resOut, 1)
		go func() {
			r, e := sr.Result()
			ch <- resOut{res: r, err: e}
		}()

		select {
		case out := <-ch:
			if !errors.Is(out.err, ErrNoModelLoaded) {
				t.Fatalf("Result err = %v, want ErrNoModelLoaded", out.err)
			}
		case <-ctx.Done():
			t.Fatal("SingleNodeServingEngine.run hung until timeout instead of terminating with ErrNoModelLoaded")
		}

		select {
		case <-eng.done:
		case <-ctx.Done():
			t.Fatal("SingleNodeServingEngine.run did not exit after ErrNoModelLoaded")
		}
	})
}
