package ctxmmu

import (
	"math"

	"github.com/anthony-chaudhary/fak/internal/eviction"
)

type expertScanEntry struct {
	id   uint64
	desc ExpertDescriptor
}

type expertScanRing struct {
	budget  int64
	used    int64
	policy  *eviction.S3FIFOPolicy
	entries map[expertResidencyKey]expertScanEntry
	keys    map[uint64]expertResidencyKey
}

func newExpertScanRing(budget int64) *expertScanRing {
	policy, _ := eviction.NewDeterministicS3FIFOPolicy(uint64(max(budget, 1)), true)
	return &expertScanRing{
		budget:  budget,
		policy:  policy,
		entries: map[expertResidencyKey]expertScanEntry{},
		keys:    map[uint64]expertResidencyKey{},
	}
}

func expertScanID(key expertResidencyKey) uint64 {
	return uint64(uint32(int32(key.layer)))<<32 | uint64(uint32(int32(key.expert)))
}

func (r *expertScanRing) len() int { return len(r.entries) }

func (r *expertScanRing) has(key expertResidencyKey) bool {
	_, ok := r.entries[key]
	return ok
}

func (r *expertScanRing) usedBytes() int64 { return r.used }

func (r *expertScanRing) budgetBytes() int64 { return r.budget }

func (r *expertScanRing) evictsOnInsert(int64) (expertResidencyKey, bool) {
	return expertResidencyKey{}, false
}

func (r *expertScanRing) get(key expertResidencyKey) (ExpertDescriptor, bool) {
	e, ok := r.entries[key]
	if !ok {
		return ExpertDescriptor{}, false
	}
	return e.desc, true
}

func (r *expertScanRing) touch(key expertResidencyKey) (ExpertDescriptor, bool) {
	e, ok := r.entries[key]
	if !ok {
		return ExpertDescriptor{}, false
	}
	r.policy.Access(e.id)
	return e.desc, true
}

func (r *expertScanRing) remove(key expertResidencyKey) (ExpertDescriptor, bool) {
	e, ok := r.entries[key]
	if !ok {
		return ExpertDescriptor{}, false
	}
	r.policy.Remove(e.id)
	r.forget(key, e)
	return e.desc, true
}

func (r *expertScanRing) insert(key expertResidencyKey, d ExpertDescriptor) []expertResidencyKey {
	if r.budget <= 0 || d.Bytes > r.budget || d.Bytes > math.MaxUint32 {
		return nil
	}
	if old, ok := r.entries[key]; ok {
		r.policy.Remove(old.id)
		r.forget(key, old)
	}
	id := expertScanID(key)
	r.entries[key] = expertScanEntry{id: id, desc: d}
	r.keys[id] = key
	r.used += d.Bytes
	return r.evict(r.policy.Add(id, uint32(max(d.Bytes, 1))))
}

func (r *expertScanRing) evict(ids []uint64) []expertResidencyKey {
	var evicted []expertResidencyKey
	for _, id := range ids {
		key, ok := r.keys[id]
		if !ok {
			continue
		}
		r.forget(key, r.entries[key])
		evicted = append(evicted, key)
	}
	return evicted
}

func (r *expertScanRing) forget(key expertResidencyKey, e expertScanEntry) {
	delete(r.entries, key)
	delete(r.keys, e.id)
	r.used -= e.desc.Bytes
}
