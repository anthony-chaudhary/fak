package engine

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/cachemeta"
	"github.com/anthony-chaudhary/fak/internal/compute"
)

func TestHotPathNext100Bug73_CapacityPressureSweepFreeKnown(t *testing.T) {
	const (
		total = 1000
		free  = 100
	)
	mkCandidates := func() []CapacityPressureCandidate {
		cands := make([]CapacityPressureCandidate, 4)
		for i := range cands {
			req := expensivePrefixRequest()
			req.SizeBytes = 250
			cands[i] = CapacityPressureCandidate{
				Request:      req,
				ReclaimBytes: 250,
				Move: PlacementMove{
					SpanDigest:   fmt.Sprintf("span-free-known-%d", i),
					From:         i * 100,
					N:            100,
					ModelID:      "sweep-model",
					TokenizerID:  "tok",
					PositionMode: cachemeta.PositionPrefixAligned,
					Owner:        "capacity-sweep",
				},
			}
		}
		return cands
	}

	for _, tc := range []struct {
		name          string
		residentBytes int64
	}{
		{name: "ResidentBytesMatched", residentBytes: 900},
		{name: "ResidentBytesOmitted", residentBytes: 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			kv := &sweepFakeKV{len: 4096, stageOut: abi.KVResidencyOK}
			res, err := RunCapacityPressureSweep(context.Background(), CapacityPressureSweep{
				Backend:        fakeCapBackend{Backend: compute.Default(), total: total, free: free, probe: true},
				Adapter:        &CapacityAdapter{KV: kv, Recorder: NewCacheEventRecorder()},
				ResidentBytes:  tc.residentBytes,
				TargetPressure: 0.50,
				Candidates:     mkCandidates(),
			})
			if err != nil {
				t.Fatalf("RunCapacityPressureSweep: %v", err)
			}
			if res.AppliedMoves != 2 {
				t.Fatalf("AppliedMoves = %d, want 2 (reclaim 500 bytes to drop below 0.50)", res.AppliedMoves)
			}
			if res.ReclaimedBytes != 500 {
				t.Fatalf("ReclaimedBytes = %d, want 500", res.ReclaimedBytes)
			}
			if math.Abs(res.FinalPressure-0.40) > 1e-9 || res.FinalPressure >= 0.50 {
				t.Fatalf("FinalPressure = %v, want 0.40 (< 0.50)", res.FinalPressure)
			}
			if len(kv.evicts) != 2 {
				t.Fatalf("len(kv.evicts) = %d, want 2", len(kv.evicts))
			}
		})
	}

	t.Run("BackendMutatesFreeMoreThanReclaim", func(t *testing.T) {
		mutBackend := &mutatingCapBackend{Backend: compute.Default(), total: total, free: free}
		kv := &mutatingSweepFakeKV{
			sweepFakeKV: sweepFakeKV{len: 4096, stageOut: abi.KVResidencyOK},
			onEvict: func() {
				mutBackend.free += 600
			},
		}
		res, err := RunCapacityPressureSweep(context.Background(), CapacityPressureSweep{
			Backend:        mutBackend,
			Adapter:        &CapacityAdapter{KV: kv, Recorder: NewCacheEventRecorder()},
			ResidentBytes:  900,
			TargetPressure: 0.50,
			Candidates:     mkCandidates(),
		})
		if err != nil {
			t.Fatalf("RunCapacityPressureSweep: %v", err)
		}
		if res.AppliedMoves != 1 {
			t.Fatalf("AppliedMoves = %d, want 1", res.AppliedMoves)
		}
		if math.Abs(res.FinalPressure-0.30) > 1e-9 {
			t.Fatalf("FinalPressure = %v, want 0.30", res.FinalPressure)
		}
	})
}

type mutatingCapBackend struct {
	compute.Backend
	total, free int64
}

func (m *mutatingCapBackend) Caps() compute.Caps {
	return compute.Caps{Async: true, DeviceMemory: true, CapacityProbe: true}
}

func (m *mutatingCapBackend) DeviceMemory() (int64, int64, bool) {
	return m.total, m.free, true
}

type mutatingSweepFakeKV struct {
	sweepFakeKV
	onEvict func()
}

func (m *mutatingSweepFakeKV) Evict(from, n int) int {
	out := m.sweepFakeKV.Evict(from, n)
	if m.onEvict != nil {
		m.onEvict()
	}
	return out
}

func TestHotPathNext100Bug74_RequiredKVCacheBytesOverflow(t *testing.T) {
	t.Run("UnloopedOverflow", func(t *testing.T) {
		cb, err := NewContinuousBatcher(ContinuousBatcherConfig{
			MaxSlots:        2,
			MaxKVCacheBytes: 1 << 30,
		})
		if err != nil {
			t.Fatalf("NewContinuousBatcher: %v", err)
		}
		t.Cleanup(func() { _ = cb.Close() })

		req := &SubagentRequest{
			SessionID:       "overflow-req",
			PromptTokens:    []int{1},
			TargetTokens:    1,
			KVBytesPerToken: 1 << 40,
			ExecutionDepth:  1 << 25,
		}
		if got := cb.RequiredKVCacheBytes(req); got != math.MaxInt64 {
			t.Fatalf("RequiredKVCacheBytes = %d, want %d", got, int64(math.MaxInt64))
		}
		if _, err := cb.TryAdmit(req); !errors.Is(err, ErrBatcherKVOverBudget) {
			t.Fatalf("TryAdmit err = %v, want %v", err, ErrBatcherKVOverBudget)
		}
	})

	t.Run("LoopedOverflow", func(t *testing.T) {
		cb, err := NewContinuousBatcher(ContinuousBatcherConfig{
			MaxSlots:        2,
			MaxKVCacheBytes: 1 << 30,
			LoopedBlock:     LoopedBlockShape{PreludeLayers: 2, LoopLayers: 4, CodaLayers: 2},
		})
		if err != nil {
			t.Fatalf("NewContinuousBatcher: %v", err)
		}
		t.Cleanup(func() { _ = cb.Close() })

		req := &SubagentRequest{
			SessionID:       "overflow-looped",
			PromptTokens:    []int{1},
			TargetTokens:    1,
			KVBytesPerToken: 1 << 30,
			ExecutionDepth:  1 << 25,
		}
		if got := cb.RequiredKVCacheBytes(req); got != math.MaxInt64 {
			t.Fatalf("RequiredKVCacheBytes = %d, want %d", got, int64(math.MaxInt64))
		}
		if _, err := cb.TryAdmit(req); !errors.Is(err, ErrBatcherKVOverBudget) {
			t.Fatalf("TryAdmit err = %v, want %v", err, ErrBatcherKVOverBudget)
		}
	})
}

func TestHotPathNext100Bug75_MockCompleteRace(t *testing.T) {
	m := &Mock{}
	const (
		workers   = 4
		perWorker = 32
	)
	start := make(chan struct{})
	var wg sync.WaitGroup
	errs := make(chan error, workers*perWorker)
	for g := 0; g < workers; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			for i := 0; i < perWorker; i++ {
				res, err := m.Complete(t.Context(), &abi.ToolCall{
					Tool: "echo",
					Args: abi.Ref{Kind: abi.RefInline, Inline: []byte(`{"x":1}`)},
				})
				if err != nil {
					errs <- err
					return
				}
				if res == nil || res.Status != abi.StatusOK {
					errs <- fmt.Errorf("unexpected result: %+v", res)
					return
				}
			}
		}()
	}
	close(start)
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
}
