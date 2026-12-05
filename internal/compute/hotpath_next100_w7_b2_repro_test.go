package compute

import (
	"math"
	"sync"
	"testing"
)

func TestHotPathNext100Bug65_PollCQNegativeMaxEntries(t *testing.T) {
	cq := NewCompletionQueue(1, 8)
	if !cq.Enqueue(WorkCompletion{WRID: 1, Status: WCSuccess}) {
		t.Fatalf("Enqueue failed")
	}

	if got := cq.PollCQ(-1); len(got) != 0 {
		t.Fatalf("PollCQ(-1) = %+v, want empty", got)
	}
	if got := cq.PollCQ(0); len(got) != 0 {
		t.Fatalf("PollCQ(0) = %+v, want empty", got)
	}

	got := cq.PollCQ(1)
	if len(got) != 1 || got[0].WRID != 1 {
		t.Fatalf("PollCQ(1) = %+v, want WRID 1", got)
	}
}

func TestHotPathNext100Bug66_ProcessSendQueueOverflowAndUndersizedRecv(t *testing.T) {
	t.Run("WriteAndReadSGEOverflowAndRemoteAddrWrapRejected", func(t *testing.T) {
		hal := NewAMDGPUDirectHAL(AMDGPUDirectConfig{})
		mr := &RDMARegisteredRegion{
			RKey:   0x100,
			LKey:   0x101,
			IOVA:   0x50000000,
			Length: 16,
			Active: true,
		}
		if err := hal.RegisterRDMARegion(mr); err != nil {
			t.Fatalf("RegisterRDMARegion failed: %v", err)
		}

		sendCQ := NewCompletionQueue(1, 16)
		recvCQ := NewCompletionQueue(2, 16)
		qp, err := hal.CreateQueuePair(QPInitAttr{
			QPType:     QPTypeRC,
			SendCQ:     sendCQ,
			RecvCQ:     recvCQ,
			MaxSendWR:  16,
			MaxRecvWR:  16,
			MaxSendSGE: 16,
			MaxRecvSGE: 16,
		})
		if err != nil {
			t.Fatalf("CreateQueuePair failed: %v", err)
		}
		if err := qp.Modify(QPAttr{State: QPStateInit}); err != nil {
			t.Fatalf("Modify INIT failed: %v", err)
		}
		if err := qp.Modify(QPAttr{State: QPStateRTR, DestQPN: 200}); err != nil {
			t.Fatalf("Modify RTR failed: %v", err)
		}
		if err := qp.Modify(QPAttr{State: QPStateRTS}); err != nil {
			t.Fatalf("Modify RTS failed: %v", err)
		}

		cases := []struct {
			name string
			wr   *WorkRequest
		}{
			{
				name: "WriteSGEUint32Wrap",
				wr: &WorkRequest{
					WRID:   11,
					OpCode: RDMAOpWrite,
					SGEs: []ScatterGatherElement{
						{Address: 0x1000, Length: 0x80000001, LKey: 1},
						{Address: 0x2000, Length: 0x80000001, LKey: 1},
					},
					RemoteAddr: mr.IOVA,
					RKey:       mr.RKey,
				},
			},
			{
				name: "ReadSGEUint32Wrap",
				wr: &WorkRequest{
					WRID:   12,
					OpCode: RDMAOpRead,
					SGEs: []ScatterGatherElement{
						{Address: 0x1000, Length: 0x80000001, LKey: 1},
						{Address: 0x2000, Length: 0x80000001, LKey: 1},
					},
					RemoteAddr: mr.IOVA,
					RKey:       mr.RKey,
				},
			},
			{
				name: "WriteRemoteAddrUint64Wrap",
				wr: &WorkRequest{
					WRID:   13,
					OpCode: RDMAOpWrite,
					SGEs: []ScatterGatherElement{
						{Address: 0x1000, Length: 32, LKey: 1},
					},
					RemoteAddr: math.MaxUint64 - 8,
					RKey:       mr.RKey,
				},
			},
		}

		for _, tc := range cases {
			if err := qp.PostSend(tc.wr); err != nil {
				t.Fatalf("%s PostSend failed: %v", tc.name, err)
			}
			if _, err := qp.ProcessSendQueue(hal); err != nil {
				t.Fatalf("%s ProcessSendQueue failed: %v", tc.name, err)
			}
			wcs := sendCQ.PollCQ(1)
			if len(wcs) != 1 {
				t.Fatalf("%s expected 1 completion, got %d", tc.name, len(wcs))
			}
			if wcs[0].Status != WCRemAccErr {
				t.Fatalf("%s status = %s, want %s", tc.name, wcs[0].Status, WCRemAccErr)
			}
		}
	})

	t.Run("UndersizedSendPostsRecvWCLocLenErr", func(t *testing.T) {
		hal := NewAMDGPUDirectHAL(AMDGPUDirectConfig{})

		cq0Send := NewCompletionQueue(10, 16)
		cq0Recv := NewCompletionQueue(11, 16)
		qp0, err := hal.CreateQueuePair(QPInitAttr{
			QPType: QPTypeRC,
			SendCQ: cq0Send,
			RecvCQ: cq0Recv,
			NodeID: 0,
		})
		if err != nil {
			t.Fatalf("CreateQueuePair qp0 failed: %v", err)
		}

		cq1Send := NewCompletionQueue(12, 16)
		cq1Recv := NewCompletionQueue(13, 16)
		qp1, err := hal.CreateQueuePair(QPInitAttr{
			QPType: QPTypeRC,
			SendCQ: cq1Send,
			RecvCQ: cq1Recv,
			NodeID: 1,
		})
		if err != nil {
			t.Fatalf("CreateQueuePair qp1 failed: %v", err)
		}

		if err := qp0.Modify(QPAttr{State: QPStateInit}); err != nil {
			t.Fatalf("qp0 INIT failed: %v", err)
		}
		if err := qp0.Modify(QPAttr{State: QPStateRTR, DestQPN: qp1.QPNum}); err != nil {
			t.Fatalf("qp0 RTR failed: %v", err)
		}
		if err := qp0.Modify(QPAttr{State: QPStateRTS}); err != nil {
			t.Fatalf("qp0 RTS failed: %v", err)
		}

		if err := qp1.Modify(QPAttr{State: QPStateInit}); err != nil {
			t.Fatalf("qp1 INIT failed: %v", err)
		}
		if err := qp1.Modify(QPAttr{State: QPStateRTR, DestQPN: qp0.QPNum}); err != nil {
			t.Fatalf("qp1 RTR failed: %v", err)
		}
		if err := qp1.Modify(QPAttr{State: QPStateRTS}); err != nil {
			t.Fatalf("qp1 RTS failed: %v", err)
		}

		if err := qp1.PostRecv(&WorkRequest{
			WRID: 201,
			SGEs: []ScatterGatherElement{
				{Address: 0x6000, Length: 1, LKey: 2},
			},
		}); err != nil {
			t.Fatalf("PostRecv failed: %v", err)
		}

		if err := qp0.PostSend(&WorkRequest{
			WRID:   101,
			OpCode: RDMAOpSend,
			SGEs: []ScatterGatherElement{
				{Address: 0x1000, Length: 64, LKey: 1},
			},
		}); err != nil {
			t.Fatalf("PostSend failed: %v", err)
		}

		processed, err := qp0.ProcessSendQueue(hal)
		if err != nil {
			t.Fatalf("ProcessSendQueue failed: %v", err)
		}
		if processed != 1 {
			t.Fatalf("processed = %d, want 1", processed)
		}

		sendWCs := cq0Send.PollCQ(4)
		if len(sendWCs) != 1 || sendWCs[0].Status != WCLocLenErr {
			t.Fatalf("send completions = %+v, want 1 WCLocLenErr", sendWCs)
		}

		recvWCs := cq1Recv.PollCQ(4)
		if len(recvWCs) != 1 {
			t.Fatalf("recv completions count = %d, want 1", len(recvWCs))
		}
		if recvWCs[0].WRID != 201 || recvWCs[0].Status != WCLocLenErr {
			t.Fatalf("recv completion = %+v, want WRID 201 with WCLocLenErr", recvWCs[0])
		}
	})
}

func TestHotPathNext100Bug67_ExecuteStripedTransferConcurrencyAndOverflow(t *testing.T) {
	t.Run("NegativeRoundRobinIdxWraparound", func(t *testing.T) {
		hal := NewAMDGPUDirectHAL(AMDGPUDirectConfig{})
		if err := hal.RegisterNode(AMDDeviceNode{
			NodeID:         1,
			TotalVRAMBytes: 16 * 1024 * 1024 * 1024,
			BAR1SizeBytes:  16 * 1024 * 1024 * 1024,
			IsLargeBAR:     true,
			DMABUFCapable:  true,
		}); err != nil {
			t.Fatalf("RegisterNode failed: %v", err)
		}

		dmabuf, err := hal.ExportVRAMToDMABUF(1, 0x50000000, 64*1024)
		if err != nil {
			t.Fatalf("ExportVRAMToDMABUF failed: %v", err)
		}
		mr, err := hal.RegisterDMABUFForRDMA(dmabuf.FD, 64*1024)
		if err != nil {
			t.Fatalf("RegisterDMABUFForRDMA failed: %v", err)
		}

		pool, err := NewRDMAQueuePairPool(RDMAQueuePairPoolConfig{
			DefaultMTU: 4096,
		}, hal)
		if err != nil {
			t.Fatalf("NewRDMAQueuePairPool failed: %v", err)
		}

		pool.roundRobinIdx.Store(math.MaxInt64 - 1)
		comp, err := pool.ExecuteStripedTransfer(&StripedWorkRequest{
			RequestID:     1,
			OpCode:        RDMAOpWrite,
			LocalVRAMAddr: 0x10000000,
			RemoteAddr:    mr.IOVA,
			Length:        64 * 1024,
			RKey:          mr.RKey,
			LKey:          mr.LKey,
		}, hal)
		if err != nil {
			t.Fatalf("ExecuteStripedTransfer near MaxInt64 failed: %v", err)
		}
		if comp.Status != WCSuccess {
			t.Fatalf("Status = %s, want WCSuccess", comp.Status)
		}

		pool.roundRobinIdx.Store(math.MaxUint64 - 1)
		comp2, err := pool.ExecuteStripedTransfer(&StripedWorkRequest{
			RequestID:     2,
			OpCode:        RDMAOpWrite,
			LocalVRAMAddr: 0x10000000,
			RemoteAddr:    mr.IOVA,
			Length:        64 * 1024,
			RKey:          mr.RKey,
			LKey:          mr.LKey,
		}, hal)
		if err != nil {
			t.Fatalf("ExecuteStripedTransfer near MaxUint64 failed: %v", err)
		}
		if comp2.Status != WCSuccess {
			t.Fatalf("Status = %s, want WCSuccess", comp2.Status)
		}
	})

	t.Run("ConcurrentExecuteStripedTransferNoCQEStealing", func(t *testing.T) {
		hal := NewAMDGPUDirectHAL(AMDGPUDirectConfig{})
		if err := hal.RegisterNode(AMDDeviceNode{
			NodeID:         1,
			TotalVRAMBytes: 16 * 1024 * 1024 * 1024,
			BAR1SizeBytes:  16 * 1024 * 1024 * 1024,
			IsLargeBAR:     true,
			DMABUFCapable:  true,
		}); err != nil {
			t.Fatalf("RegisterNode failed: %v", err)
		}

		dmabuf, err := hal.ExportVRAMToDMABUF(1, 0x60000000, 64*1024)
		if err != nil {
			t.Fatalf("ExportVRAMToDMABUF failed: %v", err)
		}
		mr, err := hal.RegisterDMABUFForRDMA(dmabuf.FD, 64*1024)
		if err != nil {
			t.Fatalf("RegisterDMABUFForRDMA failed: %v", err)
		}

		pool, err := NewRDMAQueuePairPool(RDMAQueuePairPoolConfig{
			HCADevices: DiscoverHCADevices()[:1],
			DefaultMTU: 4096,
		}, hal)
		if err != nil {
			t.Fatalf("NewRDMAQueuePairPool failed: %v", err)
		}

		const workers = 6
		const iters = 30
		start := make(chan struct{})
		errCh := make(chan error, workers*iters)
		var wg sync.WaitGroup

		for w := 0; w < workers; w++ {
			valid := w%2 == 0
			wg.Add(1)
			go func(workerID int, isValid bool) {
				defer wg.Done()
				<-start
				rkey := mr.RKey
				if !isValid {
					rkey = 0xDEADBEEF
				}
				for i := 0; i < iters; i++ {
					req := &StripedWorkRequest{
						RequestID:     uint64(workerID%2 + 1),
						OpCode:        RDMAOpWrite,
						LocalVRAMAddr: 0x10000000,
						RemoteAddr:    mr.IOVA,
						Length:        16 * 4096,
						RKey:          rkey,
						LKey:          mr.LKey,
					}
					comp, err := pool.ExecuteStripedTransfer(req, hal)
					if isValid {
						if err != nil || comp == nil || comp.Status != WCSuccess {
							errCh <- err
							if err == nil {
								errCh <- ErrTransferStalled
							}
							return
						}
					} else if err == nil {
						errCh <- ErrTransferStalled
						return
					}
				}
			}(w, valid)
		}

		close(start)
		wg.Wait()
		close(errCh)

		for err := range errCh {
			if err != nil {
				t.Fatalf("concurrent ExecuteStripedTransfer observed CQE mismatch/steal: %v", err)
			}
		}
	})
}
