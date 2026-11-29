package cohortbatch

import (
	"sync"
	"time"
)

// LedgerKind classifies an entry tracked by ByteLedger.
type LedgerKind string

const (
	KindSlot        LedgerKind = "slot"
	KindLazyPrefill LedgerKind = "lazy_prefill"
	KindCohortArena LedgerKind = "cohort_arena"
	KindPrefixStore LedgerKind = "prefix_store"
)

type ledgerEntry struct {
	kind  LedgerKind
	bytes int64
}

// LedgerSnapshot is a point-in-time breakdown of a ByteLedger.
type LedgerSnapshot struct {
	Total            int64
	Cap              int64
	SlotBytes        int64
	LazyPrefillBytes int64
	CohortArenaBytes int64
	PrefixStoreBytes int64
	Entries          int
}

// SlotMemoryStatus is the unified memory-decider status payload reported for
// serving engines: resident slot counts, ledger-backed held bytes, sheddable
// idle bytes, pinned slot count, and last prefix hit time.
type SlotMemoryStatus struct {
	Slots       int       `json:"slots"`
	HeldBytes   int64     `json:"held_bytes"`
	IdleBytes   int64     `json:"idle_bytes"`
	PinnedCount int       `json:"pinned_count"`
	LastHitTime time.Time `json:"last_hit_time,omitempty"`
}

// ByteLedger is a single in-process memory watermark for serving engines:
// scalar slots, lazy prefill arenas, cohort arenas, and cross-request prefix
// stores all register their held bytes here under one cap.
type ByteLedger struct {
	mu       sync.Mutex
	capBytes int64
	entries  map[string]ledgerEntry
	total    int64
}

// NewByteLedger creates a ByteLedger with the given byte watermark.
func NewByteLedger(capBytes int64) *ByteLedger {
	return &ByteLedger{
		capBytes: capBytes,
		entries:  make(map[string]ledgerEntry),
	}
}

// Set registers or updates key with kind and bytes. A non-positive byte count
// deletes the entry so zero-sized entries never linger.
func (l *ByteLedger) Set(key string, kind LedgerKind, bytes int64) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if prev, ok := l.entries[key]; ok {
		l.total -= prev.bytes
		delete(l.entries, key)
	}
	if bytes <= 0 {
		return
	}
	if l.entries == nil {
		l.entries = make(map[string]ledgerEntry)
	}
	l.entries[key] = ledgerEntry{kind: kind, bytes: bytes}
	l.total += bytes
}

// Delete removes key from the ledger if present.
func (l *ByteLedger) Delete(key string) {
	l.Set(key, "", 0)
}

// Total returns the exact sum of all registered entries.
func (l *ByteLedger) Total() int64 {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.total
}

// Cap returns the configured watermark in bytes.
func (l *ByteLedger) Cap() int64 {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.capBytes
}

// SetCap updates the watermark in bytes.
func (l *ByteLedger) SetCap(capBytes int64) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.capBytes = capBytes
}

// Fits reports whether adding delta bytes stays within the ledger watermark.
func (l *ByteLedger) Fits(delta int64) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.total+delta <= l.capBytes
}

// BytesByKind returns the sum of registered bytes for kind.
func (l *ByteLedger) BytesByKind(kind LedgerKind) int64 {
	l.mu.Lock()
	defer l.mu.Unlock()
	var sum int64
	for _, e := range l.entries {
		if e.kind == kind {
			sum += e.bytes
		}
	}
	return sum
}

// Snapshot returns a consistent breakdown of all registered entries.
func (l *ByteLedger) Snapshot() LedgerSnapshot {
	l.mu.Lock()
	defer l.mu.Unlock()
	snap := LedgerSnapshot{
		Total:   l.total,
		Cap:     l.capBytes,
		Entries: len(l.entries),
	}
	for _, e := range l.entries {
		switch e.kind {
		case KindSlot:
			snap.SlotBytes += e.bytes
		case KindLazyPrefill:
			snap.LazyPrefillBytes += e.bytes
		case KindCohortArena:
			snap.CohortArenaBytes += e.bytes
		case KindPrefixStore:
			snap.PrefixStoreBytes += e.bytes
		}
	}
	return snap
}

// AdmitCohortMemory enforces the unified admission order on cohort arrival:
// 1) shed/evict unpinned scalar slots in LRU order, 2) release cached cohort
// arenas if the watermark is still tight, 3) let the cohort allocate and run.
func AdmitCohortMemory(
	ledger *ByteLedger,
	needBytes int64,
	arenasCached *bool,
	shedIdleSlots func(int64) int64,
	evictIdleSlots func(int64) int,
	releaseArenas func(),
) {
	if shedIdleSlots != nil {
		shedNeed := needBytes
		if ledger != nil {
			snap := ledger.Snapshot()
			if snap.Cap > 0 {
				shedNeed = max(snap.Total+needBytes-snap.Cap, 0)
			}
		}
		if shedNeed > 0 {
			shedIdleSlots(shedNeed)
		}
	} else if evictIdleSlots != nil {
		evictIdleSlots(needBytes)
	}
	if arenasCached != nil && *arenasCached && releaseArenas != nil && ledger != nil && !ledger.Fits(needBytes) {
		releaseArenas()
		*arenasCached = false
		ledger.Delete("cohort_arena")
	}
}

// SyncCohortLedger updates ledger with the current cohort arena and
// cross-request prefix store footprints, recording the last positive arena
// footprint in lastArenaBytes for proactive admission after release.
func SyncCohortLedger(
	ledger *ByteLedger,
	cohortArenaBytes func() int64,
	prefixStoreBytes func() int64,
	lastArenaBytes *int64,
) {
	if ledger == nil {
		return
	}
	if cohortArenaBytes != nil {
		b := cohortArenaBytes()
		ledger.Set("cohort_arena", KindCohortArena, b)
		if b > 0 && lastArenaBytes != nil {
			*lastArenaBytes = b
		}
	}
	if prefixStoreBytes != nil {
		ledger.Set("prefix_store", KindPrefixStore, prefixStoreBytes())
	}
}
