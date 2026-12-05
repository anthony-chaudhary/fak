package engine

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"runtime"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/enginestep"
)

func TestHotPathNext100Bug77_MultiReplicaRouterLeaksSessionAndAffinityMaps(t *testing.T) {
	t.Parallel()

	t.Run("direct_router_admit_step_and_cancel", func(t *testing.T) {
		plan := SingleNodePlacementPlan{
			Admitted: true,
			Status:   PlacementAdmitted,
			Strategy: PlacementDataParallel,
			DP:       1,
			TP:       1,
			Replicas: []ReplicaPlacement{
				{
					ReplicaIndex:    0,
					ReplicaID:       "replica-0",
					GPUIDs:          []int{0},
					TPDegree:        1,
					KVShards:        1,
					MaxSlots:        32,
					MaxKVCacheBytes: 1 << 30,
				},
			},
		}
		router, err := NewMultiReplicaRouter(plan, MultiReplicaConfig{
			BaseBatcherConfig:    ContinuousBatcherConfig{Model: testBatcherModel()},
			MaxWaitingPerReplica: 1,
		})
		if err != nil {
			t.Fatalf("NewMultiReplicaRouter: %v", err)
		}
		t.Cleanup(func() { _ = router.Close() })

		ctx := t.Context()
		const totalSessions = defaultMaxCompletedSlots + 128
		for base := 0; base < totalSessions; base += 32 {
			end := base + 32
			if end > totalSessions {
				end = totalSessions
			}
			for i := base; i < end; i++ {
				if _, err := router.Admit(&SubagentRequest{
					SessionID:    fmt.Sprintf("sess-%d", i),
					PromptTokens: []int{1, 2},
					TargetTokens: 1,
				}); err != nil {
					t.Fatalf("Admit(%d): %v", i, err)
				}
			}
			if _, err := router.StepAll(ctx); err != nil {
				t.Fatalf("StepAll(%d): %v", base, err)
			}
		}

		router.mu.Lock()
		drainedSessLen := len(router.sessionToReplica)
		drainedAffLen := len(router.affinityToRep)
		router.mu.Unlock()

		if drainedSessLen > defaultMaxCompletedSlots {
			t.Fatalf("len(sessionToReplica) after drain = %d, want <= %d", drainedSessLen, defaultMaxCompletedSlots)
		}
		if drainedAffLen > defaultAffinityLRUCapacity {
			t.Fatalf("len(affinityToRep) after drain = %d, want <= %d", drainedAffLen, defaultAffinityLRUCapacity)
		}

		for i := 0; i < 32; i++ {
			if _, err := router.Admit(&SubagentRequest{
				SessionID:    fmt.Sprintf("fill-%d", i),
				PromptTokens: []int{3},
				TargetTokens: 2,
			}); err != nil {
				t.Fatalf("Admit(fill-%d): %v", i, err)
			}
		}
		if _, err := router.Admit(&SubagentRequest{
			SessionID:    "queued-cancel",
			PromptTokens: []int{4},
			TargetTokens: 2,
		}); err != nil {
			t.Fatalf("Admit(queued-cancel): %v", err)
		}
		if err := router.Cancel("queued-cancel"); err != nil {
			t.Fatalf("Cancel(queued-cancel): %v", err)
		}

		router.mu.Lock()
		sessLen := len(router.sessionToReplica)
		affLen := len(router.affinityToRep)
		_, queuedStillMapped := router.sessionToReplica["queued-cancel"]
		router.mu.Unlock()

		if queuedStillMapped {
			t.Fatal("queued canceled session remained in sessionToReplica")
		}
		if sessLen > defaultMaxCompletedSlots+32 {
			t.Fatalf("len(sessionToReplica) = %d, want <= %d", sessLen, defaultMaxCompletedSlots+32)
		}
		if affLen > defaultAffinityLRUCapacity {
			t.Fatalf("len(affinityToRep) = %d, want <= %d", affLen, defaultAffinityLRUCapacity)
		}
		if _, _, ok := router.GetSlot("sess-0"); ok {
			t.Fatal("evicted session sess-0 remained resolvable via GetSlot")
		}
		if _, _, ok := router.GetSlot(fmt.Sprintf("sess-%d", totalSessions-1)); !ok {
			t.Fatal("most recent retained session was unexpectedly evicted")
		}
		router.mu.Lock()
		_, oldAffKept := router.affinityToRep["sess-0"]
		_, newAffKept := router.affinityToRep[fmt.Sprintf("sess-%d", totalSessions-1)]
		router.mu.Unlock()
		if oldAffKept || !newAffKept {
			t.Fatalf("unexpected affinity LRU eviction state: oldAffKept=%v newAffKept=%v", oldAffKept, newAffKept)
		}
	})

	t.Run("serving_engine_acknowledge_clears_session_map", func(t *testing.T) {
		plan := test14B4ReplicaPlan(t, 16, 4096)
		eng, err := NewSingleNodeServingEngine(plan, MultiReplicaConfig{
			BaseBatcherConfig: ContinuousBatcherConfig{Model: testBatcherModel()},
		})
		if err != nil {
			t.Fatalf("NewSingleNodeServingEngine: %v", err)
		}
		t.Cleanup(func() { _ = eng.Close() })

		ctx := t.Context()
		for i := 0; i < 64; i++ {
			args, err := json.Marshal(clusterAdmitArgs{
				batcherAdmitArgs: batcherAdmitArgs{
					SessionID:    fmt.Sprintf("eng-done-%d", i),
					PromptTokens: []int{10, 11},
					TargetTokens: 1,
				},
			})
			if err != nil {
				t.Fatalf("marshal: %v", err)
			}
			if _, err := eng.Complete(ctx, &abi.ToolCall{
				Tool: "generate",
				Args: abi.Ref{Kind: abi.RefInline, Inline: args},
			}); err != nil {
				t.Fatalf("Complete(%d): %v", i, err)
			}
		}

		for i := 0; i < 16; i++ {
			args, err := json.Marshal(clusterAdmitArgs{
				batcherAdmitArgs: batcherAdmitArgs{
					SessionID:    fmt.Sprintf("eng-cancel-%d", i),
					PromptTokens: []int{12, 13},
					TargetTokens: 32,
				},
			})
			if err != nil {
				t.Fatalf("marshal: %v", err)
			}
			req, err := eng.Admit(ctx, &abi.ToolCall{
				Tool: "generate",
				Args: abi.Ref{Kind: abi.RefInline, Inline: args},
			})
			if err != nil {
				t.Fatalf("Admit(%d): %v", i, err)
			}
			req.Cancel()
			_, _ = req.Result()
		}

		router := eng.Router()
		router.mu.Lock()
		sessLen := len(router.sessionToReplica)
		router.mu.Unlock()
		if sessLen != 0 {
			t.Fatalf("len(sessionToReplica) after serving engine completions and cancels = %d, want 0", sessLen)
		}
	})
}

func TestHotPathNext100Bug78_ReplicaLiveVRAMCountsExistingAndQueuedKV(t *testing.T) {
	t.Parallel()

	newTightVRAMRouter := func(t *testing.T, tp int, maxWaiting int) *MultiReplicaRouter {
		t.Helper()
		gpuIDs := make([]int, tp)
		backends := make(map[int]compute.Backend, tp)
		for i := 0; i < tp; i++ {
			gpuIDs[i] = i
			backends[i] = fakeCapBackend{
				Backend: compute.Default(),
				total:   16 * bytesPerGiB,
				free:    compute.FreeUnknown,
				probe:   true,
			}
		}
		plan := SingleNodePlacementPlan{
			Admitted: true,
			Status:   PlacementAdmitted,
			Strategy: PlacementDataParallel,
			DP:       1,
			TP:       tp,
			Replicas: []ReplicaPlacement{
				{
					ReplicaIndex:         0,
					ReplicaID:            "replica-0",
					GPUIDs:               gpuIDs,
					TPDegree:             tp,
					KVShards:             tp,
					MaxSlots:             4,
					MaxKVCacheBytes:      10 * bytesPerGiB,
					WeightsPerRankBytes:  8 * bytesPerGiB,
					OverheadPerRankBytes: 1 * bytesPerGiB,
				},
			},
		}
		if tp == 1 && maxWaiting > 0 {
			plan.Replicas[0].MaxSlots = 1
		}
		router, err := NewMultiReplicaRouter(plan, MultiReplicaConfig{
			BaseBatcherConfig:    ContinuousBatcherConfig{Model: testBatcherModel()},
			MaxWaitingPerReplica: maxWaiting,
			DeviceBackends:       backends,
			TargetVRAMPressure:   0.80,
		})
		if err != nil {
			t.Fatalf("NewMultiReplicaRouter: %v", err)
		}
		t.Cleanup(func() { _ = router.Close() })
		return router
	}

	t.Run("active_kv_counted", func(t *testing.T) {
		router := newTightVRAMRouter(t, 1, 0)
		if _, err := router.Admit(&SubagentRequest{
			SessionID:       "r1",
			PromptTokens:    []int{1, 2},
			TargetTokens:    2,
			KVBytesPerToken: bytesPerGiB / 2,
		}); err != nil {
			t.Fatalf("Admit(r1): %v", err)
		}
		if _, err := router.Admit(&SubagentRequest{
			SessionID:       "r2",
			PromptTokens:    []int{3, 4},
			TargetTokens:    2,
			KVBytesPerToken: bytesPerGiB / 2,
		}); !errors.Is(err, ErrReplicaVRAMExceeded) {
			t.Fatalf("Admit(r2) err = %v, want ErrReplicaVRAMExceeded", err)
		}
	})

	t.Run("queued_kv_counted", func(t *testing.T) {
		router := newTightVRAMRouter(t, 1, 2)
		if _, err := router.Admit(&SubagentRequest{
			SessionID:       "q1",
			PromptTokens:    []int{1},
			TargetTokens:    1,
			KVBytesPerToken: bytesPerGiB / 2,
		}); err != nil {
			t.Fatalf("Admit(q1): %v", err)
		}
		if _, err := router.Admit(&SubagentRequest{
			SessionID:       "q2",
			PromptTokens:    []int{2, 3},
			TargetTokens:    2,
			KVBytesPerToken: bytesPerGiB / 2,
		}); err != nil {
			t.Fatalf("Admit(q2): %v", err)
		}
		if _, err := router.Admit(&SubagentRequest{
			SessionID:       "q3",
			PromptTokens:    []int{4},
			TargetTokens:    1,
			KVBytesPerToken: bytesPerGiB / 2,
		}); !errors.Is(err, ErrReplicaVRAMExceeded) {
			t.Fatalf("Admit(q3) err = %v, want ErrReplicaVRAMExceeded", err)
		}
	})

	t.Run("tp_sharded_kv_counted", func(t *testing.T) {
		router := newTightVRAMRouter(t, 2, 0)
		if _, err := router.Admit(&SubagentRequest{
			SessionID:       "tp1",
			PromptTokens:    []int{1, 2},
			TargetTokens:    2,
			KVBytesPerToken: bytesPerGiB,
		}); err != nil {
			t.Fatalf("Admit(tp1): %v", err)
		}
		if _, err := router.Admit(&SubagentRequest{
			SessionID:       "tp2",
			PromptTokens:    []int{3, 4},
			TargetTokens:    1,
			KVBytesPerToken: bytesPerGiB,
		}); err != nil {
			t.Fatalf("Admit(tp2): %v", err)
		}
		if _, err := router.Admit(&SubagentRequest{
			SessionID:       "tp3",
			PromptTokens:    []int{5},
			TargetTokens:    1,
			KVBytesPerToken: bytesPerGiB / 2,
		}); !errors.Is(err, ErrReplicaVRAMExceeded) {
			t.Fatalf("Admit(tp3) err = %v, want ErrReplicaVRAMExceeded", err)
		}
	})
}

func TestHotPathNext100Bug79_SingleNodeServingEngineResumeWakesParkedLoop(t *testing.T) {
	t.Parallel()

	for _, viaEngineWrapper := range []bool{false, true} {
		name := "via_router"
		if viaEngineWrapper {
			name = "via_engine_wrapper"
		}
		t.Run(name, func(t *testing.T) {
			plan := SingleNodePlacementPlan{
				Admitted: true,
				Status:   PlacementAdmitted,
				Strategy: PlacementDataParallel,
				DP:       1,
				TP:       1,
				Replicas: []ReplicaPlacement{
					{
						ReplicaIndex:    0,
						ReplicaID:       "replica-0",
						GPUIDs:          []int{0},
						TPDegree:        1,
						KVShards:        1,
						MaxSlots:        1,
						MaxKVCacheBytes: 16384,
					},
				},
			}
			router, err := NewMultiReplicaRouter(plan, MultiReplicaConfig{
				BaseBatcherConfig: ContinuousBatcherConfig{Model: testBatcherModel()},
			})
			if err != nil {
				t.Fatalf("NewMultiReplicaRouter: %v", err)
			}

			loopCtx, loopCancel := context.WithCancel(context.Background())
			e := &SingleNodeServingEngine{
				router:       router,
				stepInterval: 0,
				maxSteps:     1,
				requests:     make(map[string]*singleNodeEngineRequest),
				ctx:          loopCtx,
				cancel:       loopCancel,
				done:         make(chan struct{}),
				wake:         make(chan struct{}, 1),
				recorder:     enginestep.Default,
			}
			t.Cleanup(func() { _ = e.Close() })

			ctx, cancel := context.WithTimeout(t.Context(), 500*time.Millisecond)
			defer cancel()

			args, err := json.Marshal(clusterAdmitArgs{
				batcherAdmitArgs: batcherAdmitArgs{
					SessionID:    "yielded-sess",
					PromptTokens: []int{1, 2},
					TargetTokens: 2,
				},
			})
			if err != nil {
				t.Fatalf("marshal: %v", err)
			}
			req, err := e.Admit(ctx, &abi.ToolCall{
				Tool: "generate",
				Args: abi.Ref{Kind: abi.RefInline, Inline: args},
			})
			if err != nil {
				t.Fatalf("Admit: %v", err)
			}
			if viaEngineWrapper {
				err = e.YieldSlot("yielded-sess")
			} else {
				err = e.Router().YieldSlot("yielded-sess")
			}
			if err != nil {
				t.Fatalf("YieldSlot: %v", err)
			}
			select {
			case <-e.wake:
			default:
			}

			go e.run()

			for e.Router().Batcher(0).Iteration() == 0 {
				if ctx.Err() != nil {
					t.Fatal("engine did not run initial idle step before deadline")
				}
				runtime.Gosched()
			}

			type resultOut struct {
				res *abi.Result
				err error
			}
			resCh := make(chan resultOut, 1)
			go func() {
				r, err := req.Result()
				resCh <- resultOut{res: r, err: err}
			}()

			if viaEngineWrapper {
				err = e.ResumeSlot("yielded-sess")
			} else {
				err = e.Router().ResumeSlot("yielded-sess")
			}
			if err != nil {
				t.Fatalf("ResumeSlot: %v", err)
			}

			select {
			case out := <-resCh:
				if out.err != nil || out.res == nil || out.res.Status != abi.StatusOK {
					t.Fatalf("Result = (%+v, %v), want StatusOK", out.res, out.err)
				}
			case <-ctx.Done():
				t.Fatal("SingleNodeServingEngine.run remained parked after ResumeSlot")
			}
		})
	}
}
