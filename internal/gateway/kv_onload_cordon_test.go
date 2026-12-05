package gateway

import (
	"errors"
	"testing"
	"time"
)

func TestKVCordonDecodeWitness(t *testing.T) {

	cordonMgr := NewKVCordonManager()
	transferMgr := NewKVTransferManager()

	reqID := "session-delayed-onload"
	cordonedBlocks := []int{201, 202}

	handle, err := transferMgr.StartTransfer(KVTransferOnload, cordonedBlocks)
	if err != nil {
		t.Fatalf("StartTransfer failed: %v", err)
	}

	_, err = cordonMgr.CordonOnload(reqID, cordonedBlocks, handle)
	if err != nil {
		t.Fatalf("CordonOnload failed: %v", err)
	}

	canDecode, err := cordonMgr.CanDecode(reqID)
	if canDecode || !errors.Is(err, ErrDecodeCordoned) {
		t.Fatalf("expected decode to be refused while onload in-flight, got canDecode=%t, err=%v", canDecode, err)
	}

	if err := cordonMgr.CancelRequest(reqID); err != nil {
		t.Fatalf("CancelRequest failed: %v", err)
	}

	canDecodeAfterCancel, _ := cordonMgr.CanDecode(reqID)
	if canDecodeAfterCancel {
		t.Fatal("expected decode refused after cancellation")
	}

	for _, b := range cordonedBlocks {
		canRecycle, err := cordonMgr.CanRecycleBlock(b)
		if canRecycle || !errors.Is(err, ErrRecycleCordoned) {
			t.Fatalf("block %d prematurely recycled while transfer in-flight: canRecycle=%t, err=%v", b, canRecycle, err)
		}
	}

	time.Sleep(10 * time.Millisecond)
	_ = transferMgr.FinishTransfer(handle, nil)

	for _, b := range cordonedBlocks {
		canRecycle, err := cordonMgr.CanRecycleBlock(b)
		if !canRecycle || err != nil {
			t.Fatalf("block %d should be safe to recycle after transfer complete: %v", b, err)
		}
	}

	if err := cordonMgr.ReleaseOnload(reqID); err != nil {
		t.Fatalf("ReleaseOnload failed: %v", err)
	}
}
