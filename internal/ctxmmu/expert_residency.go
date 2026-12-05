package ctxmmu

import (
	"errors"
	"sort"

	"github.com/anthony-chaudhary/fak/internal/expertaccess"
)

// ErrExpertResidencyBudget is returned when a ring's byte budget cannot hold a single entry.
var ErrExpertResidencyBudget = errors.New("ctxmmu: expert residency budget too small for one descriptor")

// ResidencyTier names which slot of the policy an expert currently occupies.
type ResidencyTier string

const (
	// TierCold is an expert held by neither ring — a miss re-reads it from backing.
	TierCold ResidencyTier = "cold"
	// TierTransient is an expert resident only in the transient (prefill) ring.
	TierTransient ResidencyTier = "transient"
	// TierResident is an expert resident in the hot-set (decode) ring.
	TierResident ResidencyTier = "resident"
)

type ExpertDescriptor struct {
	Layer   int
	Expert  int
	Bytes   int64
	Payload any
}

type ExpertResidencyOptions struct {
	// HotBytes is the byte budget of the resident hot-set (decode) ring.
	HotBytes       int64
	TransientBytes int64
}

const (
	DefaultExpertHotBytes       int64 = 6 << 30
	DefaultExpertTransientBytes int64 = 2 << 30
)

type ExpertResidencyStats struct {
	ResidentHits     int64 `json:"resident_hits"`
	TransientHits    int64 `json:"transient_hits"`
	ColdMisses       int64 `json:"cold_misses"`
	Promotions       int64 `json:"promotions"`
	HotEvictions     int64 `json:"hot_evictions"`
	TransientEvicts  int64 `json:"transient_evictions"`
	DecodeBypasses   int64 `json:"decode_bypasses"`
	DemandMisses     int64 `json:"demand_misses"`
	ResidentBytes    int64 `json:"resident_bytes"`
	TransientBytes   int64 `json:"transient_bytes"`
	ResidentEntries  int   `json:"resident_entries"`
	TransientEntries int   `json:"transient_entries"`
}

type ResidencyBacking interface {
	// Load returns the descriptor for (layer, expert). found=false is a cold-miss refusal.
	Load(layer, expert int) (ExpertDescriptor, bool)
}

type ExpertResidencyPolicy struct {
	opts      ExpertResidencyOptions
	resident  *expertLRURing
	transient *expertLRURing
	backing   ResidencyBacking
	advisor   ExpertResidencyAdvisor
	stats     ExpertResidencyStats
}

type expertResidencyKey struct{ layer, expert int }

func NewExpertResidencyPolicy(opts ExpertResidencyOptions, backing ResidencyBacking) (*ExpertResidencyPolicy, error) {
	if opts.HotBytes <= 0 {
		opts.HotBytes = DefaultExpertHotBytes
	}
	if opts.TransientBytes <= 0 {
		opts.TransientBytes = DefaultExpertTransientBytes
	}
	return &ExpertResidencyPolicy{
		opts:      opts,
		resident:  newExpertLRURing(opts.HotBytes),
		transient: newExpertLRURing(opts.TransientBytes),
		backing:   backing,
	}, nil
}

func (p *ExpertResidencyPolicy) Prefill(layer, expert int) (ExpertDescriptor, bool) {
	if p == nil {
		return ExpertDescriptor{}, false
	}
	key := expertResidencyKey{layer, expert}
	if d, ok := p.resident.get(key); ok {
		p.stats.ResidentHits++
		return d, true
	}
	if d, ok := p.transient.touch(key); ok {
		p.stats.TransientHits++
		return d, true
	}
	d, ok := p.load(layer, expert)
	if !ok {
		p.stats.ColdMisses++
		return ExpertDescriptor{}, false
	}
	p.stats.DemandMisses++
	p.stageTransient(key, d)
	return d, true
}

func (p *ExpertResidencyPolicy) Decode(layer, expert int) (ExpertDescriptor, bool) {
	if p == nil {
		return ExpertDescriptor{}, false
	}
	key := expertResidencyKey{layer, expert}
	if d, ok := p.resident.touch(key); ok {
		p.stats.ResidentHits++
		return d, true
	}
	if d, ok := p.transient.remove(key); ok {
		p.stats.TransientHits++
		p.promote(key, d)
		p.stats.Promotions++
		return d, true
	}
	d, ok := p.load(layer, expert)
	if !ok {
		p.stats.ColdMisses++
		return ExpertDescriptor{}, false
	}
	p.stats.DemandMisses++
	if p.advisor != nil {
		if victim, willEvict := p.resident.evictsOnInsert(d.Bytes); willEvict {
			chHeat := p.advisor.Heat(layer, expert)
			vHeat := p.advisor.Heat(victim.layer, victim.expert)
			if !p.advisor.Admit(chHeat, vHeat) {
				p.stats.DecodeBypasses++
				return d, true
			}
		}
	}
	p.promote(key, d)
	return d, true
}

type ExpertAccess = expertaccess.Access

func (p *ExpertResidencyPolicy) WarmStart(accesses []ExpertAccess) int {
	if p == nil {
		return 0
	}
	counts := map[expertResidencyKey]int64{}
	for _, ev := range accesses {
		if ev.Layer < 0 || ev.Expert < 0 {
			continue
		}
		counts[expertResidencyKey{ev.Layer, ev.Expert}]++
	}
	type ranked struct {
		key   expertResidencyKey
		count int64
	}
	order := make([]ranked, 0, len(counts))
	for k, c := range counts {
		order = append(order, ranked{k, c})
	}
	// Deterministic (count desc, layer asc, expert asc): frequency first, identity tie-break.
	sort.Slice(order, func(i, j int) bool {
		if order[i].count != order[j].count {
			return order[i].count > order[j].count
		}
		if order[i].key.layer != order[j].key.layer {
			return order[i].key.layer < order[j].key.layer
		}
		return order[i].key.expert < order[j].key.expert
	})
	seeded := 0
	for _, r := range order {
		if p.resident.has(r.key) {
			continue
		}
		d, ok := p.load(r.key.layer, r.key.expert)
		if !ok {
			continue
		}
		if p.resident.used+d.Bytes > p.resident.budget {
			break
		}
		p.promote(r.key, d)
		seeded++
	}
	return seeded
}

// Stats returns a snapshot of the policy accounting.
func (p *ExpertResidencyPolicy) Stats() ExpertResidencyStats {
	if p == nil {
		return ExpertResidencyStats{}
	}
	s := p.stats
	s.ResidentEntries = p.resident.len()
	s.TransientEntries = p.transient.len()
	s.ResidentBytes = p.resident.used
	s.TransientBytes = p.transient.used
	return s
}

// Tier reports where an expert currently sits, without changing recency or stats.
func (p *ExpertResidencyPolicy) Tier(layer, expert int) ResidencyTier {
	if p == nil {
		return TierCold
	}
	key := expertResidencyKey{layer, expert}
	if p.resident.has(key) {
		return TierResident
	}
	if p.transient.has(key) {
		return TierTransient
	}
	return TierCold
}

func (p *ExpertResidencyPolicy) load(layer, expert int) (ExpertDescriptor, bool) {
	if p.backing == nil {
		return ExpertDescriptor{}, false
	}
	d, ok := p.backing.Load(layer, expert)
	if !ok {
		return ExpertDescriptor{}, false
	}
	if d.Layer != layer || d.Expert != expert {
		return ExpertDescriptor{}, false
	}
	return d, true
}

func (p *ExpertResidencyPolicy) promote(key expertResidencyKey, d ExpertDescriptor) {
	evicted := p.resident.insert(key, d)
	for _, v := range evicted {
		p.stats.HotEvictions++
		if p.advisor != nil {
			p.advisor.ClearResident(v.layer, v.expert)
		}
	}
	if p.advisor != nil {
		p.advisor.MarkResident(key.layer, key.expert)
	}
}

func (p *ExpertResidencyPolicy) stageTransient(key expertResidencyKey, d ExpertDescriptor) {
	evicted := p.transient.insert(key, d)
	for range evicted {
		p.stats.TransientEvicts++
	}
}

type expertLRURing struct {
	budget int64
	used   int64
	items  map[expertResidencyKey]ExpertDescriptor
	order  []expertResidencyKey
}

func newExpertLRURing(budget int64) *expertLRURing {
	return &expertLRURing{budget: budget, items: map[expertResidencyKey]ExpertDescriptor{}}
}

func (r *expertLRURing) len() int { return len(r.items) }

func (r *expertLRURing) has(key expertResidencyKey) bool {
	_, ok := r.items[key]
	return ok
}

func (r *expertLRURing) evictsOnInsert(bytes int64) (victim expertResidencyKey, ok bool) {
	if bytes > r.budget || len(r.order) == 0 {
		return expertResidencyKey{}, false
	}
	if r.used+bytes <= r.budget {
		return expertResidencyKey{}, false
	}
	return r.order[0], true
}

// get returns a copy without changing recency.
func (r *expertLRURing) get(key expertResidencyKey) (ExpertDescriptor, bool) {
	d, ok := r.items[key]
	return d, ok
}

// touch returns a copy and marks the entry most-recently-used.
func (r *expertLRURing) touch(key expertResidencyKey) (ExpertDescriptor, bool) {
	d, ok := r.items[key]
	if !ok {
		return ExpertDescriptor{}, false
	}
	r.bump(key)
	return d, true
}

// remove returns and drops an entry (used by promotion to move it between rings).
func (r *expertLRURing) remove(key expertResidencyKey) (ExpertDescriptor, bool) {
	d, ok := r.items[key]
	if !ok {
		return ExpertDescriptor{}, false
	}
	delete(r.items, key)
	r.used -= d.Bytes
	for i, k := range r.order {
		if k == key {
			r.order = append(r.order[:i], r.order[i+1:]...)
			break
		}
	}
	return d, true
}

func (r *expertLRURing) insert(key expertResidencyKey, d ExpertDescriptor) []expertResidencyKey {
	if d.Bytes > r.budget || r.budget <= 0 {
		// Too big to ever fit: never store, never evict a resident for it.
		return nil
	}
	var evicted []expertResidencyKey
	if prior, ok := r.items[key]; ok {
		r.used -= prior.Bytes
		delete(r.items, key)
	}
	for r.used+d.Bytes > r.budget && len(r.order) > 0 {
		victim := r.order[0]
		v := r.items[victim]
		r.order = r.order[1:]
		delete(r.items, victim)
		r.used -= v.Bytes
		evicted = append(evicted, victim)
	}
	r.items[key] = d
	r.used += d.Bytes
	r.order = append(r.order, key)
	return evicted
}

// bump moves key to most-recently-used.
func (r *expertLRURing) bump(key expertResidencyKey) {
	for i, k := range r.order {
		if k == key {
			r.order = append(r.order[:i], r.order[i+1:]...)
			break
		}
	}
	r.order = append(r.order, key)
}
