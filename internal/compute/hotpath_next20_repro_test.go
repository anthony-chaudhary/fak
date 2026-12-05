package compute

import (
	"errors"
	"sync"
	"testing"
	"time"
)

func TestHotpathNext20_BaMKVPagingPinAndReadBlockConcurrency(t *testing.T) {
	hal := NewAMDGPUDirectHAL(AMDGPUDirectConfig{})
	coord, err := NewBaMKVPagingCoordinator(hal, BaMKVPagingConfig{
		NodeID:            0,
		TotalModelLayers:  4,
		TokensPerBlock:    16,
		BytesPerBlock:     4096,
		MaxResidentFrames: 4,
		TotalNVMeLBAs:     1024,
		SectorSizeBytes:   4096,
		QueueDepth:        32,
		PrefetchDistance:  1,
	})
	if err != nil {
		t.Fatalf("NewBaMKVPagingCoordinator failed: %v", err)
	}

	t.Run("ReadBlockRaceWithOffloadRestore", func(t *testing.T) {
		payload := make([]byte, 4096)
		payload[0] = 0x5A
		bid, err := coord.AllocateBlock(0, 16, payload)
		if err != nil {
			t.Fatalf("AllocateBlock failed: %v", err)
		}
		defer func() { _ = coord.FreeBlock(bid) }()

		var wg sync.WaitGroup
		wg.Add(2)
		go func() {
			defer wg.Done()
			for i := 0; i < 200; i++ {
				_, _ = coord.ReadBlock(bid)
			}
		}()
		go func() {
			defer wg.Done()
			for i := 0; i < 200; i++ {
				_ = coord.OffloadBlock(bid)
				_ = coord.RestoreBlock(bid)
			}
		}()
		wg.Wait()
	})

	t.Run("PinRaceWithFreeBlock", func(t *testing.T) {
		payload := make([]byte, 4096)
		payload[0] = 0x5A

		for iter := 0; iter < 500; iter++ {
			bid, err := coord.AllocateBlock(iter%4, 16, payload)
			if err != nil {
				t.Fatalf("AllocateBlock failed: %v", err)
			}
			if err := coord.OffloadBlock(bid); err != nil {
				t.Fatalf("OffloadBlock failed: %v", err)
			}

			start := make(chan struct{})
			var wg sync.WaitGroup
			wg.Add(2)
			go func() {
				defer wg.Done()
				<-start
				if err := coord.Pin(bid); err == nil {
					_ = coord.Unpin(bid)
				}
			}()
			go func() {
				defer wg.Done()
				<-start
				_ = coord.FreeBlock(bid)
			}()
			close(start)
			wg.Wait()

			_ = coord.FreeBlock(bid)
		}
	})
}

func TestHotpathNext20_PollCQWithDeadlinePreservesOtherWRIDs(t *testing.T) {
	hal := NewAMDGPUDirectHAL(AMDGPUDirectConfig{})
	watchdog := NewLinkHealthWatchdog(WatchdogConfig{}, hal)
	sendCQ := NewCompletionQueue(201, 16)
	recvCQ := NewCompletionQueue(202, 16)

	qp, err := hal.CreateQueuePair(QPInitAttr{
		QPType:    QPTypeRC,
		SendCQ:    sendCQ,
		RecvCQ:    recvCQ,
		MaxSendWR: 16,
		MaxRecvWR: 16,
		NodeID:    0,
	})
	if err != nil {
		t.Fatalf("CreateQueuePair failed: %v", err)
	}
	_ = qp.Modify(QPAttr{State: QPStateInit})
	_ = qp.Modify(QPAttr{State: QPStateRTR, DestQPN: 1234})
	_ = qp.Modify(QPAttr{State: QPStateRTS})

	t.Run("OutOfOrderWRIDPollingDoesNotDiscard", func(t *testing.T) {
		if !sendCQ.Enqueue(WorkCompletion{WRID: 1, Status: WCSuccess}) {
			t.Fatalf("enqueue WRID 1 failed")
		}
		if !sendCQ.Enqueue(WorkCompletion{WRID: 2, Status: WCSuccess}) {
			t.Fatalf("enqueue WRID 2 failed")
		}

		wc2, err := watchdog.PollCQWithDeadline(sendCQ, 2, 20*time.Millisecond, qp)
		if err != nil {
			t.Fatalf("PollCQWithDeadline(2) failed: %v", err)
		}
		if wc2.WRID != 2 {
			t.Fatalf("expected WRID 2, got %d", wc2.WRID)
		}

		wc1, err := watchdog.PollCQWithDeadline(sendCQ, 1, 20*time.Millisecond, qp)
		if err != nil {
			t.Fatalf("PollCQWithDeadline(1) failed: %v (errIsStalled=%v)", err, errors.Is(err, ErrTransferStalled))
		}
		if wc1.WRID != 1 {
			t.Fatalf("expected WRID 1, got %d", wc1.WRID)
		}
	})
}
