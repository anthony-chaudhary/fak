package gateway

import (
	"testing"
	"time"
)

func TestKVTransferHandleWitness(t *testing.T) {

	mgr := NewKVTransferManager()

	touchedBlocks := []int{101, 102, 103}
	untouchedBlock := 999

	handle, err := mgr.StartTransfer(KVTransferOffload, touchedBlocks)
	if err != nil {
		t.Fatalf("StartTransfer failed: %v", err)
	}

	if handle.Direction != KVTransferOffload {
		t.Fatalf("expected direction %s, got %s", KVTransferOffload, handle.Direction)
	}
	if len(handle.DeviceBlocks) != 3 {
		t.Fatalf("expected 3 touched blocks, got %d", len(handle.DeviceBlocks))
	}

	for _, b := range touchedBlocks {
		canReclaim, reason := mgr.CanReclaimBlock(b)
		if canReclaim {
			t.Fatalf("expected block %d reclamation to be refused while in-flight", b)
		}
		if reason == "" {
			t.Fatalf("expected refusal reason for in-flight block %d", b)
		}
	}

	if canReclaim, _ := mgr.CanReclaimBlock(untouchedBlock); !canReclaim {
		t.Fatalf("expected untouched block %d to be reclaimable", untouchedBlock)
	}

	go func() {
		time.Sleep(10 * time.Millisecond)
		_ = mgr.FinishTransfer(handle, nil)
	}()

	<-handle.Done()

	if !handle.Completed {
		t.Fatal("expected handle to be completed")
	}

	for _, b := range touchedBlocks {
		canReclaim, reason := mgr.CanReclaimBlock(b)
		if !canReclaim {
			t.Fatalf("expected block %d to be reclaimable after completion, refused: %s", b, reason)
		}
	}
}
