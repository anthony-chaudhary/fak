package compute

import (
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// fak-test:runtime fast est=1s
func TestAllReduceTP2Timeout(t *testing.T) {
	conn, err := NewDualStrixHaloInterconnect(DualStrixHaloConfig{
		DirectSlabBytes: int64(TBV2_NSLOTS*4)*int64(TBV2MaxPayloadBytes) + 4096,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	bindTestDirectSlabRegistration(t, conn.Slab())

	engine, err := NewUSB4DualAPUAllReduceEngine(conn, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer engine.Close()

	const timeout = 20 * time.Millisecond
	engine.arrivalTimeout = timeout
	engine.peerArrivalPost = func(uint32) {} // the peer never posts its arrival

	src := []float32{1, 2, 3, 4}
	peer := []float32{5, 6, 7, 8}
	dst0 := make([]float32, len(src))
	dst1 := make([]float32, len(src))

	start := time.Now()
	err = engine.AllReduceTP2(src, peer, dst0, dst1)
	elapsed := time.Since(start)
	if err == nil {
		t.Fatal("AllReduceTP2 returned nil with a silent peer")
	}
	if !strings.Contains(err.Error(), "timeout") {
		t.Fatalf("error %q does not report a timeout", err)
	}
	if elapsed < timeout || elapsed > time.Second {
		t.Fatalf("AllReduceTP2 waited %v, want within [%v, 1s]", elapsed, timeout)
	}

	engine.peerArrivalPost = nil
	if err := engine.AllReduceTP2(src, peer, dst0, dst1); err != nil {
		t.Fatalf("engine did not recover after timeout: %v", err)
	}
	if dst0[0] != 6 || dst1[3] != 12 {
		t.Fatalf("recovered sum = %v / %v, want element-wise src+peer", dst0, dst1)
	}
}

// fak-test:runtime fast est=1s
func TestDoorbellWaitArrivalTimeout(t *testing.T) {
	buf := &SharedDoorbellBuffer{ID: "timeout-test", Rank: 0, PeerRank: 1}

	const timeout = 20 * time.Millisecond
	start := time.Now()
	err := buf.WaitArrival(1, timeout)
	elapsed := time.Since(start)
	if err == nil {
		t.Fatal("WaitArrival returned nil with no arrival")
	}
	if !strings.Contains(err.Error(), "timeout after") {
		t.Fatalf("error %q does not report the time waited", err)
	}
	if elapsed < timeout || elapsed > time.Second {
		t.Fatalf("WaitArrival waited %v, want within [%v, 1s]", elapsed, timeout)
	}

	buf.SignalArrival(1)
	if err := buf.WaitArrival(1, timeout); err != nil {
		t.Fatalf("WaitArrival after signal: %v", err)
	}
}

// fak-test:runtime fast est=1s
func TestArrivalWaitObservesLatePeer(t *testing.T) {
	var flag uint32
	go func() {
		time.Sleep(5 * time.Millisecond)
		atomic.StoreUint32(&flag, 3)
	}()
	if !awaitFlagAtLeast(&flag, 3, time.Now().Add(time.Second)) {
		t.Fatal("awaitFlagAtLeast missed a flag posted during backoff")
	}
}
