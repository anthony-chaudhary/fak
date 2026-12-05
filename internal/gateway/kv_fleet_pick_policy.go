package gateway

import (
	"context"
	"errors"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/mathx"
)

type FleetCachePickStats struct {
	Requests    int     `json:"requests"`
	Hits        int     `json:"hits"`
	PartialHits int     `json:"partial_hits"`
	ColdMisses  int     `json:"cold_misses"`
	Sheds       int     `json:"sheds"`
	HitRate     float64 `json:"hit_rate"`
}

type FleetCachePickPolicy struct {
	mu          sync.Mutex
	router      *FleetCacheRouter
	nameToSlot  map[string]int
	slotToName  []string
	affinityTTL time.Duration
	affinityMax int
	affinities  map[string]affinityTarget
	now         func() time.Time
	stats       FleetCachePickStats
}

var (
	_ PickPolicy     = (*FleetCachePickPolicy)(nil)
	_ AffinityPicker = (*FleetCachePickPolicy)(nil)
)

func NewFleetCachePickPolicy(router *FleetCacheRouter) *FleetCachePickPolicy {
	if router == nil {
		router = NewSlackTolerantFleetCacheRouter(4, 64, 1.5)
	}
	return &FleetCachePickPolicy{
		router:      router,
		nameToSlot:  make(map[string]int, len(router.instances)),
		affinityTTL: 5 * time.Minute,
		affinityMax: defaultAffinityMax,
		affinities:  make(map[string]affinityTarget),
	}
}

func NewSlackTolerantFleetPickPolicy(instances, capPerInstance int, tolerance float64) *FleetCachePickPolicy {
	return NewFleetCachePickPolicy(NewSlackTolerantFleetCacheRouter(instances, capPerInstance, tolerance))
}

func (r *FleetCacheRouter) AsPickPolicy() *FleetCachePickPolicy {
	return NewFleetCachePickPolicy(r)
}

func (p *FleetCachePickPolicy) Router() *FleetCacheRouter {
	if p == nil {
		return nil
	}
	return p.router
}

func (p *FleetCachePickPolicy) WithClock(now func() time.Time) *FleetCachePickPolicy {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.now = now
	return p
}

func (p *FleetCachePickPolicy) WithAffinityTTL(ttl time.Duration) *FleetCachePickPolicy {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.affinityTTL = ttl
	return p
}

func (p *FleetCachePickPolicy) WithAffinityMax(max int) *FleetCachePickPolicy {
	p.mu.Lock()
	defer p.mu.Unlock()
	if max <= 0 {
		max = defaultAffinityMax
	}
	p.affinityMax = max
	return p
}

func (p *FleetCachePickPolicy) Stats() FleetCachePickStats {
	if p == nil {
		return FleetCachePickStats{}
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	st := p.stats
	if st.Requests > 0 {
		st.HitRate = float64(st.Hits) / float64(st.Requests)
	}
	return st
}

func (p *FleetCachePickPolicy) Pick(candidates []PlannerReplica, prefix []string, load func(name string) int) (PlannerReplica, bool) {
	return p.PickWithAffinity(candidates, prefix, "", load)
}

func (p *FleetCachePickPolicy) PickWithAffinity(candidates []PlannerReplica, prefix []string, affinityKey string, load func(name string) int) (PlannerReplica, bool) {
	if p == nil || p.router == nil || len(candidates) == 0 {
		return PlannerReplica{}, false
	}
	p.mu.Lock()
	defer p.mu.Unlock()

	eligible, bySlot := p.bindCandidatesLocked(candidates)
	if len(eligible) == 0 {
		return PlannerReplica{}, false
	}
	if load != nil {
		for _, slot := range eligible {
			l := load(bySlot[slot].Name)
			if l < 0 {
				l = 0
			}
			p.router.load[slot] = l
		}
		if p.router.idx != nil {
			p.router.idx.rebuild(p.router.load)
		}
	}

	effMin := p.effectiveMinLoadLocked(eligible)
	now := p.clockLocked()
	ttl := p.affinityTTL
	if ttl <= 0 {
		ttl = 5 * time.Minute
	}
	trimmed := strings.TrimSpace(affinityKey)

	if trimmed != "" {
		if slot, ok := p.pickStickyAffinityLocked(trimmed, eligible, effMin, now); ok {
			p.recordChoiceLocked(slot, prefix, false, load == nil)
			p.setAffinityLocked(trimmed, bySlot[slot].Name, now.Add(ttl))
			return bySlot[slot], true
		}
	}

	chosenSlot, shed := p.pickPrefixLocked(eligible, prefix, effMin)
	p.recordChoiceLocked(chosenSlot, prefix, shed, load == nil)
	if trimmed != "" {
		p.setAffinityLocked(trimmed, bySlot[chosenSlot].Name, now.Add(ttl))
	}
	return bySlot[chosenSlot], true
}

func (p *FleetCachePickPolicy) clockLocked() time.Time {
	if p.now != nil {
		return p.now()
	}
	return time.Now()
}

func (p *FleetCachePickPolicy) bindCandidatesLocked(candidates []PlannerReplica) ([]int, map[int]PlannerReplica) {
	if p.nameToSlot == nil {
		p.nameToSlot = make(map[string]int, len(candidates))
	}
	eligible := make([]int, 0, len(candidates))
	bySlot := make(map[int]PlannerReplica, len(candidates))
	for _, c := range candidates {
		slot, ok := p.nameToSlot[c.Name]
		if !ok {
			if len(p.slotToName) < len(p.router.instances) {
				slot = len(p.slotToName)
			} else {
				capPer := 64
				if len(p.router.instances) > 0 {
					capPer = p.router.instances[0].capacity
				}
				slot = len(p.router.instances)
				p.router.instances = append(p.router.instances, newResidentSet(capPer))
				p.router.load = append(p.router.load, 0)
				if p.router.idx != nil {
					p.router.idx.rebuild(p.router.load)
				}
			}
			p.nameToSlot[c.Name] = slot
			p.slotToName = append(p.slotToName, c.Name)
		}
		if _, dup := bySlot[slot]; !dup {
			eligible = append(eligible, slot)
			bySlot[slot] = c
		}
	}
	return eligible, bySlot
}

func (p *FleetCachePickPolicy) effectiveMinLoadLocked(eligible []int) int {
	minL := p.router.load[eligible[0]]
	for _, s := range eligible[1:] {
		if p.router.load[s] < minL {
			minL = p.router.load[s]
		}
	}
	return mathx.MaxInt(minL, 1)
}

func (p *FleetCachePickPolicy) pickStickyAffinityLocked(key string, eligible []int, effMin int, now time.Time) (int, bool) {
	entry, ok := p.affinities[key]
	if !ok {
		return -1, false
	}
	if now.After(entry.deadline) {
		delete(p.affinities, key)
		return -1, false
	}
	slot, bound := p.nameToSlot[entry.worker]
	if !bound || !containsSlot(eligible, slot) {
		return -1, false
	}
	if p.router.tolerance > 0 && len(eligible) > 1 && float64(p.router.load[slot]) > p.router.tolerance*float64(effMin) {
		return -1, false
	}
	return slot, true
}

func (p *FleetCachePickPolicy) pickPrefixLocked(eligible []int, prefix []string, effMin int) (chosen int, shed bool) {
	prefixKey := residencyKey(prefix)
	bestLoc, bestOv := p.bestLocalitySlotLocked(eligible, prefix, prefixKey)
	slackArmed := p.router.tolerance > 0 && len(eligible) > 1

	if !slackArmed {
		if bestLoc != -1 {
			return bestLoc, false
		}
		return p.coldEligibleSlotLocked(eligible), false
	}

	if bestLoc != -1 {
		if float64(p.router.load[bestLoc]) <= p.router.tolerance*float64(effMin) {
			return bestLoc, false
		}
		_ = bestOv
		return p.leastLoadedEligibleLocked(eligible, bestLoc, prefix), true
	}
	return p.leastLoadedEligibleLocked(eligible, -1, prefix), false
}

func (p *FleetCachePickPolicy) bestLocalitySlotLocked(eligible []int, prefix []string, prefixKey string) (int, int) {
	if len(prefix) == 0 {
		return -1, 0
	}
	pinnedSlot, hasHome := -1, false
	if p.router.home != nil && prefixKey != "" {
		if h, ok := p.router.home[prefixKey]; ok && p.router.instances[h].holds(prefixKey) {
			pinnedSlot, hasHome = h, true
		}
	}
	bestSlot, bestOv := -1, 0
	for _, slot := range eligible {
		ov := p.router.instances[slot].overlap(prefix)
		if ov == 0 {
			continue
		}
		switch {
		case bestSlot == -1 || ov > bestOv:
			bestSlot, bestOv = slot, ov
		case ov == bestOv:
			loadSlot, loadBest := p.router.load[slot], p.router.load[bestSlot]
			if loadSlot < loadBest || (loadSlot == loadBest && hasHome && slot == pinnedSlot && bestSlot != pinnedSlot) {
				bestSlot = slot
			}
		}
	}
	return bestSlot, bestOv
}

func (p *FleetCachePickPolicy) coldEligibleSlotLocked(eligible []int) int {
	best := eligible[0]
	for _, slot := range eligible[1:] {
		occSlot, occBest := len(p.router.instances[slot].order), len(p.router.instances[best].order)
		if occSlot < occBest || (occSlot == occBest && p.router.load[slot] < p.router.load[best]) {
			best = slot
		}
	}
	return best
}

func (p *FleetCachePickPolicy) leastLoadedEligibleLocked(eligible []int, exclude int, prefix []string) int {
	best := -1
	bestOv := -1
	for _, slot := range eligible {
		if slot == exclude {
			continue
		}
		ov := p.router.instances[slot].overlap(prefix)
		if best == -1 {
			best, bestOv = slot, ov
			continue
		}
		ls, lb := p.router.load[slot], p.router.load[best]
		if ls < lb {
			best, bestOv = slot, ov
			continue
		}
		if ls == lb {
			if ov > bestOv {
				best, bestOv = slot, ov
			} else if ov == bestOv && len(p.router.instances[slot].order) < len(p.router.instances[best].order) {
				best, bestOv = slot, ov
			}
		}
	}
	if best == -1 {
		return eligible[0]
	}
	return best
}

func (p *FleetCachePickPolicy) recordChoiceLocked(slot int, prefix []string, shed, bumpLoad bool) {
	ov := p.router.instances[slot].overlap(prefix)
	p.stats.Requests++
	switch {
	case len(prefix) > 0 && ov == len(prefix):
		p.stats.Hits++
	case len(prefix) > 0 && ov > 0:
		p.stats.PartialHits++
	default:
		p.stats.ColdMisses++
	}
	if shed {
		p.stats.Sheds++
	}
	if len(prefix) > 0 {
		prefixKey := residencyKey(prefix)
		p.router.instances[slot].admitPrefix(prefixKey, prefix)
		if p.router.home != nil {
			p.router.home[prefixKey] = slot
		}
	}
	if bumpLoad {
		p.router.bumpLoad(slot)
	}
}

func (p *FleetCachePickPolicy) setAffinityLocked(key, worker string, deadline time.Time) {
	if p.affinities == nil {
		p.affinities = make(map[string]affinityTarget)
	}
	max := p.affinityMax
	if max <= 0 {
		max = defaultAffinityMax
	}
	evictExpiredOrBounded(p.affinities, p.clockLocked(), max)
	p.affinities[key] = affinityTarget{worker: worker, deadline: deadline}
}

func evictExpiredOrBounded(m map[string]affinityTarget, now time.Time, max int) {
	if len(m) < max {
		return
	}
	budget := max / 64
	if budget < 16 {
		budget = 16
	}
	if budget > 512 {
		budget = 512
	}
	fallback, visited := "", 0
	for k, v := range m {
		if visited >= budget {
			break
		}
		visited++
		if now.After(v.deadline) {
			delete(m, k)
			if len(m) < max {
				return
			}
			continue
		}
		if fallback == "" || k < fallback {
			fallback = k
		}
	}
	if fallback != "" {
		delete(m, fallback)
	}
}

func containsSlot(slots []int, target int) bool {
	for _, s := range slots {
		if s == target {
			return true
		}
	}
	return false
}

func (s *Server) FleetRouter() *ReplicaDispatch {
	if s == nil {
		return nil
	}
	return s.fleetRouter
}

func (s *Server) UseFleetPickPolicy(ctx context.Context, policy PickPolicy) bool {
	if s == nil || s.fleetRouter == nil {
		return false
	}
	s.fleetRouter.WithPickPolicy(policy)
	if s.fleetRouter.liveMembership() == nil && s.fleetRouter.FleetMembership() != nil {
		if ctx == nil {
			ctx = context.Background()
		}
		s.fleetRouter.FleetMembership().ProbeOnce(ctx)
		s.fleetRouter.WithMembership(s.fleetRouter.FleetMembership())
	}
	return true
}

var (
	ErrPerAspectNoRoster            = errors.New("gateway: per-aspect router requires a modelroute roster")
	ErrPerAspectNoCandidates        = errors.New("gateway: per-aspect router requires at least one placement candidate")
	ErrPerAspectEscalationExhausted = errors.New("gateway: per-aspect escalation bounds exhausted")
)

const (
	HeaderFakAspect      = "X-Fak-Aspect"
	HeaderFakWorkItem    = "X-Fak-Work-Item"
	HeaderFakWorkClass   = "X-Fak-Work-Class"
	HeaderFakComplexity  = "X-Fak-Complexity"
	HeaderFakTool        = "X-Fak-Tool"
	HeaderFakSensitivity = "X-Fak-Sensitivity"

	HeaderFakRouteAspect     = "X-Fak-Route-Aspect"
	HeaderFakRouteModel      = "X-Fak-Route-Model"
	HeaderFakRouteZone       = "X-Fak-Route-Zone"
	HeaderFakRouteEscalated  = "X-Fak-Route-Escalated"
	HeaderFakEscalationAct   = "X-Fak-Escalation-Action"
	HeaderFakEscalationWhy   = "X-Fak-Escalation-Reason"
	HeaderFakPriorEscalation = "X-Fak-Prior-Escalations"
)
