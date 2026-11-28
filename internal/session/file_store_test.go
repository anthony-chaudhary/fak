package session

import (
	"fmt"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// TestFileStoreBatchSweepSingleTransaction verifies that Registry.List batches
// the TTL-GC sweep of multiple stale descriptors into exactly one save transaction,
// and that a subsequent sweep with no stale rows executes zero writes (#14275).
func TestFileStoreBatchSweepSingleTransaction(t *testing.T) {
	dir := t.TempDir()
	storePath := filepath.Join(dir, "session-registry.json")
	store := NewFileStore(storePath)
	reg := NewRegistry(store)

	now := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
	ttl := 10 * time.Minute

	// Seed K stale descriptors and L fresh descriptors.
	kStale := 10
	lFresh := 5

	for i := 0; i < kStale; i++ {
		id := fmt.Sprintf("stale-%d", i)
		st := State{}
		// Last seen 20 minutes ago (> 10m TTL).
		created := now.Add(-30 * time.Minute)
		lastSeen := now.Add(-20 * time.Minute)
		d := Descriptor{
			ID:        id,
			Run:       Running,
			TTL:       ttl,
			CreatedAt: created,
			UpdatedAt: lastSeen,
			LastSeen:  lastSeen,
		}
		if err := store.Put(d); err != nil {
			t.Fatalf("Put stale descriptor %s: %v", id, err)
		}
		_ = st
	}

	for j := 0; j < lFresh; j++ {
		id := fmt.Sprintf("fresh-%d", j)
		created := now.Add(-5 * time.Minute)
		lastSeen := now.Add(-1 * time.Minute)
		d := Descriptor{
			ID:        id,
			Run:       Running,
			TTL:       ttl,
			CreatedAt: created,
			UpdatedAt: lastSeen,
			LastSeen:  lastSeen,
		}
		if err := store.Put(d); err != nil {
			t.Fatalf("Put fresh descriptor %s: %v", id, err)
		}
	}

	// Install save hook to observe write transactions.
	var writeCount int32
	fileStoreSaveHook = func() {
		atomic.AddInt32(&writeCount, 1)
	}
	defer func() {
		fileStoreSaveHook = nil
	}()

	// Execute first sweep via List.
	atomic.StoreInt32(&writeCount, 0)
	live, err := reg.List(now)
	if err != nil {
		t.Fatalf("List error: %v", err)
	}

	if len(live) != lFresh {
		t.Fatalf("expected %d live descriptors, got %d", lFresh, len(live))
	}
	for i, d := range live {
		expectedID := fmt.Sprintf("fresh-%d", i)
		if d.ID != expectedID {
			t.Fatalf("expected live descriptor %s, got %s", expectedID, d.ID)
		}
	}

	if got := atomic.LoadInt32(&writeCount); got != 1 {
		t.Fatalf("expected exactly 1 save transaction for sweeping %d stale rows, got %d", kStale, got)
	}

	// Second sweep with nothing stale should perform ZERO writes (pure-read fast path).
	atomic.StoreInt32(&writeCount, 0)
	live2, err := reg.List(now)
	if err != nil {
		t.Fatalf("second List error: %v", err)
	}
	if len(live2) != lFresh {
		t.Fatalf("expected %d live descriptors on second list, got %d", lFresh, len(live2))
	}
	if got := atomic.LoadInt32(&writeCount); got != 0 {
		t.Fatalf("expected 0 writes on clean registry fast path, got %d", got)
	}
}

// TestFileStoreConcurrentPutAndSweep verifies that concurrent Put operations
// during a sweep do not lose updates (#14275).
func TestFileStoreConcurrentPutAndSweep(t *testing.T) {
	dir := t.TempDir()
	storePath := filepath.Join(dir, "session-registry.json")
	store := NewFileStore(storePath)
	reg := NewRegistry(store)

	now := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
	ttl := 10 * time.Minute

	// Seed some stale descriptors.
	for i := 0; i < 20; i++ {
		id := fmt.Sprintf("stale-%d", i)
		lastSeen := now.Add(-20 * time.Minute)
		d := Descriptor{
			ID:        id,
			Run:       Running,
			TTL:       ttl,
			CreatedAt: now.Add(-30 * time.Minute),
			UpdatedAt: lastSeen,
			LastSeen:  lastSeen,
		}
		if err := store.Put(d); err != nil {
			t.Fatalf("Put %s: %v", id, err)
		}
	}

	const concurrentPuts = 15
	var wg sync.WaitGroup
	wg.Add(concurrentPuts + 1)

	// Concurrently run List sweep.
	var sweepErr error
	go func() {
		defer wg.Done()
		_, sweepErr = reg.List(now)
	}()

	// Concurrently run Puts for new fresh sessions.
	putErrors := make([]error, concurrentPuts)
	for i := 0; i < concurrentPuts; i++ {
		idx := i
		go func() {
			defer wg.Done()
			id := fmt.Sprintf("concurrent-fresh-%d", idx)
			d := Descriptor{
				ID:        id,
				Run:       Running,
				TTL:       ttl,
				CreatedAt: now,
				UpdatedAt: now,
				LastSeen:  now,
			}
			putErrors[idx] = store.Put(d)
		}()
	}

	wg.Wait()

	if sweepErr != nil {
		t.Fatalf("sweep error during concurrent run: %v", sweepErr)
	}
	for i, err := range putErrors {
		if err != nil {
			t.Fatalf("put %d error: %v", i, err)
		}
	}

	// Verify all concurrent fresh descriptors exist and are readable.
	finalLive, err := store.List()
	if err != nil {
		t.Fatalf("store.List error: %v", err)
	}
	liveMap := make(map[string]bool)
	for _, d := range finalLive {
		liveMap[d.ID] = true
	}

	for i := 0; i < concurrentPuts; i++ {
		id := fmt.Sprintf("concurrent-fresh-%d", i)
		if !liveMap[id] {
			t.Fatalf("lost update: descriptor %s missing from store after concurrent sweep", id)
		}
	}
}
