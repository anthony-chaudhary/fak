package vdso

import (
	"container/list"
	"sync"
)

// DefaultWitnessTrackerLimit bounds WitnessTracker's resource->witness map so
// long-running daemons cannot leak memory across unbounded distinct file paths.
const DefaultWitnessTrackerLimit = 8192

type witnessTrackerEntry struct {
	resource string
	witness  string
}

// witness_tracker.go — the §A4 (GLM52-HOSTED-CACHE-COHERENCE) revocation SOURCE:
// re-check-on-observation world-change detection.
//
// The vdso revocation set is PUBLISHED — someone calls Revoke(witness) to mark that the
// external world a cached span depended on has moved. WitnessTracker is one such
// publisher, implementing the standard read-consistency model: it remembers the witness
// last observed for each external resource, and when the resource is RE-observed under a
// DIFFERENT witness (a repo read returns a new git SHA, a file's content hash changed),
// it Revoke()s the stale witness — so the next GLM turn breaks the now-stale
// provider-prefix span (cachemeta.ShapeGLMTurnSegmentWitnessed sees Revoked(stale)==true).
//
// Honest scope: this catches every change the agent RE-OBSERVES. A change to a resource
// that is never re-read is not detected here — that needs an out-of-band watcher, which
// is simply another publisher of the same Revoke. This component is the in-band half, and
// it is correct (it never invents a revocation; it only refutes a witness the world
// genuinely contradicted on re-read).
type WitnessTracker struct {
	mu   sync.Mutex
	v    *VDSO
	cap  int
	seen map[string]*list.Element // resource id -> *list.Element of *witnessTrackerEntry
	lru  *list.List
}

// NewWitnessTracker tracks resource->witness changes against v's revocation set,
// bounded by DefaultWitnessTrackerLimit.
func NewWitnessTracker(v *VDSO) *WitnessTracker {
	return NewWitnessTrackerWithCap(v, DefaultWitnessTrackerLimit)
}

// NewWitnessTrackerWithCap tracks resource->witness changes against v's revocation set
// with a bounded LRU capacity (<=0 falls back to DefaultWitnessTrackerLimit).
func NewWitnessTrackerWithCap(v *VDSO, capacity int) *WitnessTracker {
	if capacity <= 0 {
		capacity = DefaultWitnessTrackerLimit
	}
	return &WitnessTracker{
		v:    v,
		cap:  capacity,
		seen: make(map[string]*list.Element),
		lru:  list.New(),
	}
}

func (t *WitnessTracker) ensureInitLocked() {
	if t.cap <= 0 {
		t.cap = DefaultWitnessTrackerLimit
	}
	if t.seen == nil {
		t.seen = make(map[string]*list.Element)
	}
	if t.lru == nil {
		t.lru = list.New()
	}
}

// Observe records the witness currently seen for resource. If resource was previously
// observed under a DIFFERENT witness, the PRIOR witness is revoked (the world moved) and
// Observe returns true. A first observation, or a re-observation under the SAME witness,
// revokes nothing and returns false. An empty witness clears tracking for the resource
// without revoking (the resource is no longer witnessed); an empty resource is a no-op.
func (t *WitnessTracker) Observe(resource, witness string) (changed bool) {
	if resource == "" {
		return false
	}
	t.mu.Lock()
	t.ensureInitLocked()
	el, had := t.seen[resource]
	if witness == "" {
		if had {
			t.lru.Remove(el)
			delete(t.seen, resource)
		}
		t.mu.Unlock()
		return false
	}
	var prev string
	if had {
		ent := el.Value.(*witnessTrackerEntry)
		prev = ent.witness
		ent.witness = witness
		t.lru.MoveToFront(el)
	} else {
		el = t.lru.PushFront(&witnessTrackerEntry{resource: resource, witness: witness})
		t.seen[resource] = el
		for t.lru.Len() > t.cap {
			back := t.lru.Back()
			if back == nil {
				break
			}
			t.lru.Remove(back)
			delete(t.seen, back.Value.(*witnessTrackerEntry).resource)
		}
	}
	t.mu.Unlock()
	if had && prev != witness {
		t.v.Revoke(prev) // the world moved: refute the stale witness on the coherence bus
		return true
	}
	return false
}

// Witness returns the witness currently tracked for resource (empty if untracked).
func (t *WitnessTracker) Witness(resource string) string {
	t.mu.Lock()
	defer t.mu.Unlock()
	if el, ok := t.seen[resource]; ok {
		return el.Value.(*witnessTrackerEntry).witness
	}
	return ""
}

// Len returns the number of resources currently tracked.
func (t *WitnessTracker) Len() int {
	t.mu.Lock()
	defer t.mu.Unlock()
	return len(t.seen)
}

// Reset clears all tracked resource->witness entries.
func (t *WitnessTracker) Reset() {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.seen = make(map[string]*list.Element)
	t.lru = list.New()
}

// Revoked reports whether a witness has been refuted on this tracker's revocation bus —
// the predicate a coherence shaper passes to cachemeta.ShapeGLMTurnSegmentWitnessed, so it
// reads the SAME vdso this tracker publishes to.
func (t *WitnessTracker) Revoked(witness string) bool { return t.v.Revoked(witness) }
