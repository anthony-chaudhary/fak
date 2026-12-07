package idempotency

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// fak-test:runtime fast est=100ms lane=default
func TestStoreCompactsExpiredAppliedAndPreservesAmbiguous(t *testing.T) {
	if defaultCompactMaxBytes != 4<<20 {
		t.Fatalf("defaultCompactMaxBytes = %d, want %d", defaultCompactMaxBytes, 4<<20)
	}

	ledger := filepath.Join(t.TempDir(), "idem.jsonl")
	clk := &fixedClock{t: time.Unix(1_700_000_000, 0)}
	window := time.Hour

	store, err := OpenClock(ledger, window, clk.now)
	if err != nil {
		t.Fatalf("OpenClock: %v", err)
	}
	store.compactMinExpired = 4

	for i := 0; i < 5; i++ {
		k := Key("op", fmt.Sprintf("old-%d", i))
		if _, _, err := store.Do(k, "op", func() (string, error) {
			return fmt.Sprintf("res-%d", i), nil
		}); err != nil {
			t.Fatalf("Do old-%d: %v", i, err)
		}
	}

	unknownKey := Key("op", "ambiguous-unknown")
	if _, _, err := store.Do(unknownKey, "op", func() (string, error) {
		return "", errors.New("network lost")
	}); !errors.Is(err, ErrUnknownApplied) {
		t.Fatalf("expected ErrUnknownApplied, got %v", err)
	}

	pendingKey := Key("op", "ambiguous-pending")
	store.mu.Lock()
	if err := store.appendAndRememberLocked(Record{
		Key:       pendingKey,
		Op:        "op",
		State:     StatePending,
		UpdatedAt: clk.now().UnixNano(),
	}); err != nil {
		store.mu.Unlock()
		t.Fatalf("append pending: %v", err)
	}
	store.mu.Unlock()

	beforeInfo, err := os.Stat(ledger)
	if err != nil {
		t.Fatalf("stat ledger before compaction: %v", err)
	}

	clk.add(2 * window)

	freshKey := Key("op", "fresh-after-expiry")
	if _, _, err := store.Do(freshKey, "op", func() (string, error) {
		return "fresh-res", nil
	}); err != nil {
		t.Fatalf("Do fresh: %v", err)
	}

	store.mu.Lock()
	recCount := len(store.recs)
	_, hasFresh := store.recs[freshKey]
	_, hasUnknown := store.recs[unknownKey]
	_, hasPending := store.recs[pendingKey]
	store.mu.Unlock()

	if recCount != 3 || !hasFresh || !hasUnknown || !hasPending {
		t.Fatalf("unexpected recs after compaction: count=%d fresh=%v unknown=%v pending=%v",
			recCount, hasFresh, hasUnknown, hasPending)
	}

	afterInfo, err := os.Stat(ledger)
	if err != nil {
		t.Fatalf("stat ledger after compaction: %v", err)
	}
	if afterInfo.Size() >= beforeInfo.Size() {
		t.Fatalf("expected compacted ledger size (%d) < pre-compaction size (%d)", afterInfo.Size(), beforeInfo.Size())
	}

	reopened, err := OpenClock(ledger, window, clk.now)
	if err != nil {
		t.Fatalf("reopen: %v", err)
	}
	if _, ok := reopened.Lookup(freshKey); !ok {
		t.Fatalf("expected fresh key to survive compaction on disk")
	}
	if rec, ok, err := reopened.Status(unknownKey); err != nil || !ok || rec.State != StateUnknownApplied {
		t.Fatalf("expected UNKNOWN_APPLIED to survive compaction, got (%+v, %v, %v)", rec, ok, err)
	}
	if rec, ok, err := reopened.Status(pendingKey); err != nil || !ok || rec.State != StatePending {
		t.Fatalf("expected PENDING to survive compaction, got (%+v, %v, %v)", rec, ok, err)
	}
	for i := 0; i < 5; i++ {
		k := Key("op", fmt.Sprintf("old-%d", i))
		if _, ok, err := reopened.Status(k); err != nil || ok {
			t.Fatalf("expected expired APPLIED key old-%d to be pruned from disk, got ok=%v err=%v", i, ok, err)
		}
	}
}
