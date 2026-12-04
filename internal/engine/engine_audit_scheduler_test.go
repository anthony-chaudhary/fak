package engine

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

// fak-test:runtime fast est=20ms lane=default
func TestEngineAuditRejectsImpossibleWaiter(t *testing.T) {
	cfg := DefaultBatchingEngineConfig()
	cfg.Batcher.MaxSlots = 1
	cfg.Batcher.MaxKVCacheBytes = 4
	cfg.Batcher.KVBytesPerToken = 1
	cfg.Batcher.Model = testBatcherModel()
	e, err := NewBatchingEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = e.Close() })

	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	if req, err := e.Admit(ctx, engineAuditCall(`{"prompt_tokens":[2,3],"target_tokens":3}`)); req != nil || !errors.Is(err, ErrBatcherKVOverBudget) {
		t.Fatalf("over-budget Admit() = %v, %v", req, err)
	}
	if res, err := e.Complete(ctx, engineAuditCall(`{"prompt_tokens":[2,3],"target_tokens":1}`)); err != nil || res == nil || res.Status != abi.StatusOK {
		t.Fatalf("fitting Complete() = %v, %v", res, err)
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestEngineAuditEmptyPromptChunkFlag(t *testing.T) {
	cfg := DefaultContinuousBatcherConfig()
	cfg.MaxSlots = 1
	cfg.PrefillBudget = 2
	cfg.Model = testBatcherModel()
	cb, err := NewContinuousBatcher(cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = cb.Close() })

	session := cfg.Model.NewSession()
	defer session.Close()
	want := argmax(session.Step(1))
	id, err := cb.Submit(&SubagentRequest{TargetTokens: 1, ChunkedPrefill: true})
	if err != nil {
		t.Fatal(err)
	}
	step, err := cb.StepPhase(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if token, ok := step.GeneratedTokens[id]; step.Phase != PhaseDecode || !ok || token != want {
		t.Fatalf("empty chunked request = phase %s, tokens %v, want decode token %d", step.Phase, step.GeneratedTokens, want)
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestEngineAuditRetiresEOS(t *testing.T) {
	cfg := DefaultContinuousBatcherConfig()
	cfg.MaxSlots = 1
	cfg.Model = testBatcherModel()
	prompt := []int{1, 2}
	session := cfg.Model.NewSession()
	eos := argmax(session.Prefill(prompt))
	session.Close()
	cfg.Model.Cfg.EOSTokenIDs = []int{eos}
	cb, err := NewContinuousBatcher(cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = cb.Close() })

	id, err := cb.Submit(&SubagentRequest{PromptTokens: prompt, TargetTokens: 3})
	if err != nil {
		t.Fatal(err)
	}
	slot, ok := cb.GetSlot(id)
	if !ok {
		t.Fatal("slot missing after admission")
	}
	step, err := cb.Step(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(step.RetiredSessionIDs) != 1 || step.RetiredSessionIDs[0] != id {
		t.Fatalf("step retirement = %v, want EOS slot %q", step.RetiredSessionIDs, id)
	}
	if token, open := <-slot.Tokens(); !open || token != eos {
		t.Fatalf("stream EOS = %d, %t, want %d, true", token, open, eos)
	}
	if token, open := <-slot.Tokens(); open {
		t.Fatalf("stream emitted token %d after EOS", token)
	}
	step, err = cb.Step(context.Background())
	if err != nil || step.TokensGenerated != 0 {
		t.Fatalf("step after EOS = %v, %v", step, err)
	}
}

// fak-test:runtime fast est=20ms lane=default
func TestEngineAuditDeadlineReason(t *testing.T) {
	batcherCfg := DefaultBatchingEngineConfig()
	batcherCfg.Batcher.Model = testBatcherModel()
	batcher, err := NewBatchingEngine(batcherCfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = batcher.Close() })
	cluster, err := NewSingleNodeServingEngine(engineAuditReplicaPlan(), MultiReplicaConfig{BaseBatcherConfig: batcherCfg.Batcher})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = cluster.Close() })

	for _, e := range []abi.LifecycleEngine{batcher, cluster} {
		ctx, cancel := context.WithDeadline(context.Background(), time.Unix(1, 0))
		req, err := e.Admit(ctx, engineAuditCall(`{"target_tokens":2}`))
		cancel()
		if err != nil {
			if !errors.Is(err, context.DeadlineExceeded) {
				t.Fatalf("%T Admit() error = %v, want deadline exceeded", e, err)
			}
			continue
		}
		select {
		case <-req.Tokens():
		case <-time.After(time.Second):
			t.Fatalf("%T did not terminate expired request", e)
		}
		if res, err := req.Result(); res != nil || !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("%T Result() = %v, %v, want deadline exceeded", e, res, err)
		}
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestEngineAuditQueuedDuplicate(t *testing.T) {
	router, err := NewMultiReplicaRouter(engineAuditReplicaPlan(), MultiReplicaConfig{MaxWaitingPerReplica: 1})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = router.Close() })

	for _, id := range []string{"occupier-a", "occupier-b"} {
		if _, err := router.Admit(&SubagentRequest{SessionID: id, TargetTokens: 1}); err != nil {
			t.Fatal(err)
		}
	}
	first, err := router.Admit(&SubagentRequest{SessionID: "queued", TargetTokens: 1})
	if err != nil {
		t.Fatal(err)
	}
	if first.ReplicaIndex != 0 || router.Batcher(first.ReplicaIndex).WaitingQueueLength() != 1 {
		t.Fatalf("first queued receipt = %+v", first)
	}
	if err := router.Cancel("occupier-b"); err != nil {
		t.Fatal(err)
	}
	if second, err := router.Admit(&SubagentRequest{SessionID: first.SessionID, TargetTokens: 1}); second != nil || !errors.Is(err, ErrSessionAlreadyExists) {
		t.Fatalf("duplicate Admit() = %v, %v, want duplicate session error", second, err)
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestEngineAuditReservesUndrainedRoutedHandle(t *testing.T) {
	router, err := NewMultiReplicaRouter(engineAuditReplicaPlan(), MultiReplicaConfig{
		BaseBatcherConfig: ContinuousBatcherConfig{Model: testBatcherModel()},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = router.Close() })
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	e := &SingleNodeServingEngine{
		router: router, ctx: ctx, wake: make(chan struct{}, 1),
		requests: make(map[string]*singleNodeEngineRequest),
	}
	call := engineAuditCall(`{"session_id":"turn","prompt_tokens":[3],"target_tokens":1}`)
	first, err := e.Admit(ctx, call)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := router.StepPhaseAll(ctx); err != nil {
		t.Fatal(err)
	}
	if second, err := e.Admit(ctx, call); second != nil || !errors.Is(err, ErrSessionAlreadyExists) {
		t.Fatalf("reused ID before delivery = %v, %v", second, err)
	}
	e.pumpAll()
	select {
	case <-first.(*singleNodeEngineRequest).done:
	default:
		t.Fatal("original handle was not completed")
	}
	if result, err := first.Result(); err != nil || result == nil {
		t.Fatalf("original handle Result() = %v, %v", result, err)
	}
	if later, err := e.Admit(ctx, call); later == nil || err != nil {
		t.Fatalf("reused ID after delivery = %v, %v", later, err)
	}
}

func engineAuditCall(args string) *abi.ToolCall {
	return &abi.ToolCall{Tool: "generate", Args: abi.Ref{Kind: abi.RefInline, Inline: []byte(args)}}
}

func engineAuditReplicaPlan() SingleNodePlacementPlan {
	return SingleNodePlacementPlan{
		Admitted: true,
		Status:   PlacementAdmitted,
		Strategy: PlacementDataParallel,
		Replicas: []ReplicaPlacement{
			{ReplicaIndex: 0, ReplicaID: "replica-0", MaxSlots: 1, MaxKVCacheBytes: 16384, TPDegree: 1},
			{ReplicaIndex: 1, ReplicaID: "replica-1", MaxSlots: 1, MaxKVCacheBytes: 16384, TPDegree: 1},
		},
	}
}
