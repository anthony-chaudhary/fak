package l3kv

import (
	"bytes"
	"context"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

type memPrefetchStore struct {
	mu   sync.Mutex
	data map[string][]byte
	gate chan struct{}
}

func (s *memPrefetchStore) Put(_ context.Context, key string, payload []byte) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.data == nil {
		s.data = make(map[string][]byte)
	}
	s.data[key] = append([]byte(nil), payload...)
	return nil
}

func (s *memPrefetchStore) Get(ctx context.Context, key string) ([]byte, bool, error) {
	if s.gate != nil {
		select {
		case <-s.gate:
		case <-ctx.Done():
			return nil, false, ctx.Err()
		}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	b, ok := s.data[key]
	if !ok {
		return nil, false, nil
	}
	return append([]byte(nil), b...), true, nil
}

// fak-test:runtime fast est=5ms
func TestBackendRestorePrefetchE2E(t *testing.T) {
	t.Parallel()

	inner := &stagerKV{
		spans: map[[2]int][]byte{
			{0, 4}: []byte("prefetched-span-payload"),
		},
		restorePositions: 4,
	}
	store := &memPrefetchStore{}
	bk := New(inner, store).(*backend)
	defer bk.stopPrefetch()

	ctx := context.Background()
	res, err := bk.StageSpan(ctx, "digest-1", 0, 4)
	if err != nil || res.Outcome != abi.KVResidencyOK {
		t.Fatalf("StageSpan = (%+v, %v), want OK", res, err)
	}

	if err := bk.prefetchSpan("digest-1"); err != nil {
		t.Fatalf("prefetchSpan = %v, want nil", err)
	}

	// Wait briefly for worker to stage the read-ahead hit, then restore via RestoreSpan.
	deadline := time.Now().Add(2 * time.Second)
	for bk.async.PrefetchStats().StagedEntries == 0 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}

	restored, err := bk.RestoreSpan(ctx, "digest-1")
	if err != nil || restored.Outcome != abi.KVResidencyOK || restored.Positions != 4 {
		t.Fatalf("RestoreSpan = (%+v, %v), want OK with 4 positions", restored, err)
	}
	if !bytes.Equal(inner.installed, []byte("prefetched-span-payload")) {
		t.Fatalf("installed = %q, want %q", inner.installed, "prefetched-span-payload")
	}

	// After stopPrefetch, RestoreSpan still falls back cleanly to direct store.Get.
	bk.stopPrefetch()
	inner.installed = nil
	restoredAfterStop, err := bk.RestoreSpan(ctx, "digest-1")
	if err != nil || restoredAfterStop.Outcome != abi.KVResidencyOK {
		t.Fatalf("RestoreSpan after StopPrefetch = (%+v, %v), want OK fallback", restoredAfterStop, err)
	}
	if !bytes.Equal(inner.installed, []byte("prefetched-span-payload")) {
		t.Fatalf("installed after stop = %q, want %q", inner.installed, "prefetched-span-payload")
	}
}
