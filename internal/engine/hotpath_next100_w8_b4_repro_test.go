package engine

import (
	"strconv"
	"sync"
	"sync/atomic"
	"testing"
)

func TestHotPathNext100Bug80_RecordSGLangRadixSnapshotAtomicReplace(t *testing.T) {
	idx := NewPrefixResidencyIndex()
	idx.Store("sglang-1", PrefixResidency{WorkerID: "sglang-1", Digest: "stale", Tokens: 16})
	idx.Store("other-worker", PrefixResidency{WorkerID: "other-worker", Digest: "keep", Tokens: 16})
	warmResident := make([]SGLangResidentPrefix, 0, 34)
	warmResident = append(warmResident,
		SGLangResidentPrefix{Digest: "b1", Tokens: 16, Medium: "GPU", BlockSize: 16},
		SGLangResidentPrefix{Digest: "b2", Tokens: 16, Medium: "GPU", BlockSize: 16},
	)
	for i := 0; i < 32; i++ {
		warmResident = append(warmResident, SGLangResidentPrefix{
			Digest:    "extra-" + strconv.Itoa(i),
			Tokens:    16,
			Medium:    "GPU",
			BlockSize: 16,
		})
	}
	snap := SGLangRadixSnapshot{
		WorkerID:    "sglang-1",
		ModelID:     "qwen",
		TokenizerID: "tok",
		TS:          1.5,
		Resident:    warmResident,
	}
	RecordSGLangRadixSnapshot("sglang-1", "qwen", idx, snap)

	workers := []PrefixWorkerCandidate{
		{
			WorkerID:     "sglang-1",
			ReplicaIndex: 0,
			TPDegree:     1,
			GPUIDs:       []int{0},
			ActiveSlots:  1,
			MaxSlots:     8,
			KVBytesUsed:  1 << 30,
			MaxKVBytes:   16 << 30,
			Healthy:      true,
		},
		{
			WorkerID:     "sglang-2",
			ReplicaIndex: 1,
			TPDegree:     1,
			GPUIDs:       []int{1},
			ActiveSlots:  0,
			MaxSlots:     8,
			KVBytesUsed:  1 << 30,
			MaxKVBytes:   16 << 30,
			Healthy:      true,
		},
	}
	blocks := []string{"b1", "b2"}
	skew := SkewPolicy{AbsLoad: 4, RelLoad: 1.5}

	var stop atomic.Bool
	var routeCalls atomic.Int64
	var missCount atomic.Int64
	var misrouteDecision atomic.Value
	var routeErr atomic.Value
	var readersReady sync.WaitGroup
	var readersDone sync.WaitGroup

	const readerCount = 4
	const writerIters = 20000
	readersReady.Add(readerCount)
	for r := 0; r < readerCount; r++ {
		readersDone.Add(1)
		go func() {
			defer readersDone.Done()
			readersReady.Done()
			for !stop.Load() {
				routeCalls.Add(1)
				dec, err := RouteWorkersByPrefix(idx, workers, blocks, 1<<30, skew)
				if err != nil {
					routeErr.CompareAndSwap(nil, err)
					stop.Store(true)
					return
				}
				if dec.WorkerID != "sglang-1" || dec.MatchedBlocks != 2 || dec.Reason != ReplicaRoutePrefixHit {
					missCount.Add(1)
					misrouteDecision.CompareAndSwap(nil, dec)
					stop.Store(true)
					return
				}
			}
		}()
	}

	readersReady.Wait()
	for i := 0; i < writerIters && !stop.Load(); i++ {
		RecordSGLangRadixSnapshot("sglang-1", "qwen", idx, snap)
	}
	stop.Store(true)
	readersDone.Wait()

	if errVal := routeErr.Load(); errVal != nil {
		t.Fatalf("RouteWorkersByPrefix returned unexpected error: %v", errVal)
	}
	if routeCalls.Load() == 0 {
		t.Fatal("reader goroutines did not execute RouteWorkersByPrefix")
	}
	if misses := missCount.Load(); misses > 0 {
		dec, _ := misrouteDecision.Load().(PrefixWorkerRouteDecision)
		t.Fatalf("observed %d transient cache-miss misroutes during snapshot refresh; sample decision=%+v", misses, dec)
	}
	if idx.Has("sglang-1", "stale") {
		t.Fatal("stale digest remained after RecordSGLangRadixSnapshot")
	}
	if !idx.Has("other-worker", "keep") {
		t.Fatal("other worker residency was disturbed by Replace")
	}

	RecordSGLangRadixSnapshot("sglang-1", "qwen", idx, SGLangRadixSnapshot{WorkerID: "sglang-1"})
	if rows := idx.Snapshot("sglang-1"); len(rows) != 0 {
		t.Fatalf("expected empty snapshot after empty radix update, got %+v", rows)
	}
	if !idx.Has("other-worker", "keep") {
		t.Fatal("other worker residency was disturbed by empty Replace")
	}
	var nilIdx *PrefixResidencyIndex
	nilIdx.Replace("sglang-1", PrefixResidency{Digest: "b1"})
}
