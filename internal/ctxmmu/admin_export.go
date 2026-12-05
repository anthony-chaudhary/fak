package ctxmmu

import "sync/atomic"

type AdminPagingSnapshot struct {
	// Quarantine ledger (bounded by maxHeld; oldest entries evicted FIFO).
	HeldLen  int   // quarantined results currently held (== len(held))
	Evicted  int64 // held entries dropped by the maxHeld bound over the lifetime
	Cleared  int   // held ids that have passed a witness Clear()
	Screened int64 // results additively quarantined by a registered SemanticScreen
	Digested int64 // oversize results paged out to a digest-bearing stub

	// Result-admission counters.
	Total       int64 // results admitted through the gate
	Quarantined int64 // results held out of context
	Paged       int64 // results paged out to pointer stubs

	// Read-through staging store (paged_store.go Stats()).
	StagedHits    int64 // staging hits
	StagedMisses  int64 // staging misses
	StagedEntries int64 // bodies currently resident in staging
	StagedStaged  int64 // bodies staged over the lifetime
	StagedEvicted int64 // bodies evicted from staging (byte/entry bound)
	StagingBytes  int64 // resident staged bytes
}

func SnapshotPaging(m *MMU) AdminPagingSnapshot {
	if m == nil {
		return AdminPagingSnapshot{}
	}
	q, total, _ := m.PollutionRate()
	out := AdminPagingSnapshot{
		HeldLen:     m.HeldLen(),
		Evicted:     m.Evicted(),
		Cleared:     len(m.Cleared()),
		Screened:    m.Screened(),
		Digested:    m.Digested(),
		Total:       total,
		Quarantined: q,
		Paged:       atomic.LoadInt64(&m.paged),
	}
	out.StagingBytes, out.StagedHits, out.StagedMisses, out.StagedEntries,
		out.StagedStaged, out.StagedEvicted = snapshotBackingStore(m.stagingStore())
	return out
}

func SnapshotPagingStore(ps *PagedStore) AdminPagingSnapshot {
	if ps == nil {
		return AdminPagingSnapshot{}
	}
	var out AdminPagingSnapshot
	out.StagingBytes, out.StagedHits, out.StagedMisses, out.StagedEntries,
		out.StagedStaged, out.StagedEvicted = snapshotBackingStore(ps)
	return out
}

func snapshotBackingStore(ps *PagedStore) (bytes, hits, misses, entries, staged, evicted int64) {
	if ps == nil {
		return
	}
	h, m, s, e := ps.Stats()
	return ps.Bytes(), h, m, int64(ps.Len()), s, e
}
