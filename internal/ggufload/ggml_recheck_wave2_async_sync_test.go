package ggufload

import (
	"errors"
	"testing"
)

func TestGGMLRecheckWave2AsyncSync(t *testing.T) {
	t.Parallel()
	var batch AsyncGraphBatch
	var latch StickyErrorLatch

	// Empty batch succeeds without touching latch.
	if err := batch.Synchronize(&latch); err != nil {
		t.Fatalf("empty batch failed: %v", err)
	}

	batch.Enqueue(CmdBufferCompleted)
	batch.Enqueue(CmdBufferError)
	batch.Enqueue(CmdBufferCompleted)

	if err := batch.Synchronize(&latch); !errors.Is(err, ErrCmdBufferFailed) {
		t.Fatalf("expected ErrCmdBufferFailed, got %v", err)
	}
	if !errors.Is(latch.Err(), ErrCmdBufferFailed) {
		t.Fatalf("expected latch to record ErrCmdBufferFailed, got %v", latch.Err())
	}
}
