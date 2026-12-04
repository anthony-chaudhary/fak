package engine

import (
	"context"
	"testing"
)

func TestReproExecutionDepthTokenDropAndKVUnderReserve(t *testing.T) {
	cb, err := NewContinuousBatcher(ContinuousBatcherConfig{
		MaxSlots:        1,
		KVBytesPerToken: 100,
		Model:           testBatcherModel(),
	})
	if err != nil {
		t.Fatalf("NewContinuousBatcher: %v", err)
	}
	defer cb.Close()

	req := &SubagentRequest{
		PromptTokens:   []int{1, 2},
		TargetTokens:   1,
		ExecutionDepth: 32,
	}
	wantKV := int64(2+32) * 100 * 32
	if gotKV := cb.RequiredKVCacheBytes(req); gotKV < wantKV {
		t.Errorf("RequiredKVCacheBytes = %d, want >= %d", gotKV, wantKV)
	}

	id, err := cb.Submit(req)
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	for i := 0; i < 32; i++ {
		if _, err := cb.Step(context.Background()); err != nil {
			t.Fatalf("Step %d: %v", i, err)
		}
	}
	slot, ok := cb.GetSlot(id)
	if !ok {
		t.Fatalf("GetSlot(%s) missing", id)
	}
	var received []int
	for tok := range slot.Tokens() {
		received = append(received, tok)
	}
	if len(slot.GeneratedTokens) != 32 {
		t.Fatalf("len(GeneratedTokens) = %d, want 32", len(slot.GeneratedTokens))
	}
	if len(received) != len(slot.GeneratedTokens) {
		t.Fatalf("received %d tokens from Tokens(), want %d (dropped %d)", len(received), len(slot.GeneratedTokens), len(slot.GeneratedTokens)-len(received))
	}
}

func TestReproOverlapRunnerAutoIDCollision(t *testing.T) {
	r := NewOverlapRunner[int](4)
	defer r.Close()

	const n = 16
	var gotCount int
	for i := 0; i < n; i++ {
		val := i
		res, err := r.Submit(context.Background(), InFlightTask[int]{
			Execute: func(ctx context.Context) (int, error) {
				return val, nil
			},
		})
		if err != nil {
			t.Fatalf("Submit %d: %v", i, err)
		}
		if res != nil {
			gotCount++
		}
	}
	drained, err := r.Drain(context.Background())
	if err != nil {
		t.Fatalf("Drain: %v", err)
	}
	gotCount += len(drained)
	if gotCount != n {
		t.Fatalf("got %d total results (yielded+drained), want %d", gotCount, n)
	}
}
