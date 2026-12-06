package gateway

import (
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/mathx"

	"github.com/anthony-chaudhary/fak/internal/strmatch"
)

type residencyOp string

const (
	ResidentAdd  residencyOp = "resident"
	ResidentDrop residencyOp = "evicted"
)

type KVCacheEvent struct {
	Worker string
	Op     residencyOp
	Prefix []string
	Tier   OverlapTier
}

type ExternalKVCacheEventBatch struct {
	Worker string
	Events []ExternalKVCacheEvent
}

type ExternalKVCacheEvent struct {
	Type        string
	BlockHashes []string
}

type ResidentPrefixSource interface {
	ResidentPrefixes() [][]string
}

type ResidentWorker struct {
	Worker  string
	Overlap int
}

type ResidencyView interface {
	Overlap(worker string, prefix []string) int
	ResidentWorkers(prefix []string) []ResidentWorker
}

type workerResidency struct {
	capacity int
	order    []string            // LRU join-keys, least- → most-recently-used
	held     map[string][]string // join-key → prefix segments
	tiers    map[string]OverlapTier
}

func newWorkerResidency(capacity int) *workerResidency {
	if capacity < 1 {
		capacity = 1
	}
	return &workerResidency{capacity: capacity, held: make(map[string][]string, capacity), tiers: make(map[string]OverlapTier, capacity)}
}

func residencyKey(prefix []string) string { return strings.Join(prefix, "\x1f") }

func (w *workerResidency) removeFromOrder(k string) {
	for i, kk := range w.order {
		if kk == k {
			w.order = append(w.order[:i], w.order[i+1:]...)
			return
		}
	}
}

func (w *workerResidency) touch(k string) {
	w.removeFromOrder(k)
	w.order = append(w.order, k)
}

func (w *workerResidency) admit(prefix []string) {
	k := residencyKey(prefix)
	if _, ok := w.held[k]; ok {
		w.touch(k)
		return
	}
	if len(w.order) >= w.capacity {
		evict := w.order[0]
		w.order = w.order[1:]
		delete(w.held, evict)
		delete(w.tiers, evict)
	}
	w.order = append(w.order, k)
	w.held[k] = prefix
}

func (w *workerResidency) drop(prefix []string) {
	k := residencyKey(prefix)
	if _, ok := w.held[k]; !ok {
		return
	}
	delete(w.held, k)
	delete(w.tiers, k)
	w.removeFromOrder(k)
}

func (w *workerResidency) dropContaining(segments []string) int {
	if len(segments) == 0 || len(w.held) == 0 {
		return 0
	}
	remove := make(map[string]struct{}, len(segments))
	for _, s := range segments {
		remove[s] = struct{}{}
	}
	dropped := 0
	for k, held := range w.held {
		if prefixContainsAny(held, remove) {
			delete(w.held, k)
			delete(w.tiers, k)
			dropped++
		}
	}
	if dropped == 0 {
		return 0
	}
	kept := w.order[:0]
	for _, k := range w.order {
		if _, ok := w.held[k]; ok {
			kept = append(kept, k)
		}
	}
	w.order = kept
	return dropped
}

func (w *workerResidency) clear() int {
	n := len(w.held)
	w.order = nil
	w.held = make(map[string][]string, w.capacity)
	w.tiers = make(map[string]OverlapTier, w.capacity)
	return n
}

func (w *workerResidency) overlap(prefix []string) int {
	best := 0
	for _, seg := range w.held {
		if l := strmatch.CommonSlicePrefixLen(seg, prefix); l > best {
			best = l
		}
	}
	return best
}

func prefixContainsAny(prefix []string, segments map[string]struct{}) bool {
	for _, s := range prefix {
		if _, ok := segments[s]; ok {
			return true
		}
	}
	return false
}

type PrefixResidencyIndex struct {
	mu       sync.Mutex
	capacity int
	workers  map[string]*workerResidency
}

func NewPrefixResidencyIndex(capacityPerWorker int) *PrefixResidencyIndex {
	if capacityPerWorker < 1 {
		capacityPerWorker = 1
	}
	return &PrefixResidencyIndex{capacity: capacityPerWorker, workers: make(map[string]*workerResidency)}
}

func (x *PrefixResidencyIndex) workerLocked(id string) *workerResidency {
	w := x.workers[id]
	if w == nil {
		w = newWorkerResidency(x.capacity)
		x.workers[id] = w
	}
	return w
}

func (x *PrefixResidencyIndex) Ingest(ev KVCacheEvent) {
	if ev.Worker == "" || len(ev.Prefix) == 0 {
		return
	}
	x.mu.Lock()
	defer x.mu.Unlock()
	w := x.workerLocked(ev.Worker)
	if ev.Op == ResidentDrop {
		w.drop(ev.Prefix)
		for key := range w.tiers {
			if key == residencyKey(ev.Prefix) {
				delete(w.tiers, key)
			}
		}
		return
	}
	w.admit(append([]string(nil), ev.Prefix...))
	key := residencyKey(ev.Prefix)
	if _, ok := DefaultTierWeights().weightFor(ev.Tier); ok {
		w.tiers[key] = ev.Tier
	} else {
		delete(w.tiers, key)
	}
}

func (x *PrefixResidencyIndex) IngestExternalKVCacheEvents(batch ExternalKVCacheEventBatch) int {
	if x == nil || batch.Worker == "" || len(batch.Events) == 0 {
		return 0
	}
	x.mu.Lock()
	defer x.mu.Unlock()

	mutated := 0
	for _, ev := range batch.Events {
		switch externalKVEventKind(ev.Type) {
		case "stored":
			segments := cleanPrefixSegments(ev.BlockHashes)
			if len(segments) == 0 {
				continue
			}
			w := x.workerLocked(batch.Worker)
			for i := range segments {
				w.admit(append([]string(nil), segments[:i+1]...))
				mutated++
			}
		case "removed":
			segments := cleanPrefixSegments(ev.BlockHashes)
			if len(segments) == 0 {
				continue
			}
			if w := x.workers[batch.Worker]; w != nil {
				mutated += w.dropContaining(segments)
			}
		case "cleared":
			if w := x.workers[batch.Worker]; w != nil {
				mutated += w.clear()
			}
		}
	}
	return mutated
}

func externalKVEventKind(typ string) string {
	switch strings.ToLower(strings.TrimSpace(typ)) {
	case "blockstored", "stored", "resident", "inserted":
		return "stored"
	case "blockremoved", "removed", "evicted", "deleted":
		return "removed"
	case "allblockscleared", "cleared", "clear":
		return "cleared"
	default:
		return ""
	}
}

func cleanPrefixSegments(in []string) []string {
	out := make([]string, 0, len(in))
	for _, s := range in {
		s = strings.TrimSpace(s)
		if s != "" {
			out = append(out, s)
		}
	}
	return out
}

func (x *PrefixResidencyIndex) Observe(worker string, prefix []string) {
	x.Ingest(KVCacheEvent{Worker: worker, Op: ResidentAdd, Prefix: prefix})
}

func (x *PrefixResidencyIndex) IngestResidentPrefixes(worker string, src ResidentPrefixSource) int {
	if worker == "" || src == nil {
		return 0
	}
	n := 0
	for _, p := range src.ResidentPrefixes() {
		if len(p) == 0 {
			continue
		}
		x.Observe(worker, p)
		n++
	}
	return n
}

// Overlap implements ResidencyView.
func (x *PrefixResidencyIndex) Overlap(worker string, prefix []string) int {
	if worker == "" || len(prefix) == 0 {
		return 0
	}
	x.mu.Lock()
	defer x.mu.Unlock()
	if w := x.workers[worker]; w != nil {
		return w.overlap(prefix)
	}
	return 0
}

// TierOverlap returns contiguous held runs tagged with verified tier provenance.
func (x *PrefixResidencyIndex) TierOverlap(worker string, prefix []string) []TierHeldOverlap {
	x.mu.Lock()
	defer x.mu.Unlock()
	w := x.workers[worker]
	if w == nil {
		return nil
	}
	ov := w.overlap(prefix)
	if ov == 0 {
		return nil
	}
	var tier OverlapTier
	found := false
	best := -1
	for key, held := range w.held {
		n := strmatch.CommonSlicePrefixLen(held, prefix)
		if n < ov || n <= best {
			continue
		}
		t, ok := w.tiers[key]
		if !ok {
			continue
		}
		best, tier, found = n, t, true
	}
	if !found {
		return nil
	}
	return []TierHeldOverlap{{Tier: tier, Blocks: ov}}
}

// ObserveTier records live residency with explicit cache-tier provenance.
func (x *PrefixResidencyIndex) ObserveTier(worker string, prefix []string, tier OverlapTier) {
	x.Ingest(KVCacheEvent{Worker: worker, Prefix: prefix, Tier: tier, Op: ResidentAdd})
}

func (x *PrefixResidencyIndex) Occupancy(worker string) int {
	x.mu.Lock()
	defer x.mu.Unlock()
	if w := x.workers[worker]; w != nil {
		return len(w.order)
	}
	return 0
}

// ResidentWorkers implements ResidencyView.
func (x *PrefixResidencyIndex) ResidentWorkers(prefix []string) []ResidentWorker {
	if len(prefix) == 0 {
		return nil
	}
	x.mu.Lock()
	defer x.mu.Unlock()
	out := make([]ResidentWorker, 0, len(x.workers))
	for id, w := range x.workers {
		if ov := w.overlap(prefix); ov > 0 {
			out = append(out, ResidentWorker{Worker: id, Overlap: ov})
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Overlap != out[j].Overlap {
			return out[i].Overlap > out[j].Overlap
		}
		return out[i].Worker < out[j].Worker
	})
	return out
}

type SkewThreshold struct {
	AbsLoad int
	RelLoad float64
}

func DefaultSkewThreshold() SkewThreshold {
	return SkewThreshold{AbsLoad: defaultSkewAbsLoad, RelLoad: defaultSkewRelLoad}
}

type affinityTarget struct {
	worker   string
	deadline time.Time
}

const (
	defaultSkewAbsLoad                = 8
	defaultSkewRelLoad                = 1.5
	defaultResidencyCapacityPerWorker = 64
	defaultAffinityTTL                = 5 * time.Minute
	defaultAffinityMax                = 10_000
	affinityEvictBudgetDivisor        = 64
	minAffinityEvictBudget            = 16
	maxAffinityEvictBudget            = 512
)

type CacheAwarePolicy struct {
	mu           sync.Mutex
	index        *PrefixResidencyIndex
	scorer       *PrefixResidencyScorer
	skew         SkewThreshold
	tierEnabled  bool
	tierExplicit bool
	tierWeights  TierWeights
	decode       decodeFootprintRouteState
	affinityTTL  time.Duration
	affinityMax  int
	affinities   map[string]affinityTarget
	now          func() time.Time
}

func NewCacheAwarePolicy(index *PrefixResidencyIndex, skew SkewThreshold) *CacheAwarePolicy {
	if index == nil {
		index = NewPrefixResidencyIndex(defaultResidencyCapacityPerWorker)
	}
	def := DefaultSkewThreshold()
	if skew.AbsLoad < 1 {
		skew.AbsLoad = def.AbsLoad
	}
	if skew.RelLoad < 1 {
		skew.RelLoad = def.RelLoad
	}
	var scorer *PrefixResidencyScorer
	if envEnabled("FAK_GATEWAY_PREFIX_RESIDENCY_SCORER") {
		scorer = NewPrefixResidencyScorer()
	}
	return &CacheAwarePolicy{
		index:       index,
		scorer:      scorer,
		skew:        skew,
		tierEnabled: true,
		tierWeights: DefaultTierWeights(),
		decode:      newDecodeFootprintRouteState(DefaultDecodeFootprintConfig()),
		affinityTTL: defaultAffinityTTL,
		affinityMax: defaultAffinityMax,
		affinities:  make(map[string]affinityTarget),
	}
}

// clock returns the time source, defaulting to time.Now.
func (p *CacheAwarePolicy) clock() time.Time {
	if p.now != nil {
		return p.now()
	}
	return time.Now()
}

// WithClock sets an injectable clock source for testing.
func (p *CacheAwarePolicy) WithClock(now func() time.Time) *CacheAwarePolicy {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.now = now
	return p
}

// WithAffinityTTL sets the affinity TTL window.
func (p *CacheAwarePolicy) WithAffinityTTL(ttl time.Duration) *CacheAwarePolicy {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.affinityTTL = ttl
	return p
}

func (p *CacheAwarePolicy) WithAffinityMax(max int) *CacheAwarePolicy {
	p.mu.Lock()
	defer p.mu.Unlock()
	if max <= 0 {
		max = defaultAffinityMax
	}
	p.affinityMax = max
	return p
}

func (p *CacheAwarePolicy) effectiveAffinityTTL() time.Duration {
	if p.affinityTTL > 0 {
		return p.affinityTTL
	}
	return defaultAffinityTTL
}

func (p *CacheAwarePolicy) affinityEvictBudget(max int) int {
	budget := max / affinityEvictBudgetDivisor
	if budget < minAffinityEvictBudget {
		budget = minAffinityEvictBudget
	}
	if budget > maxAffinityEvictBudget {
		budget = maxAffinityEvictBudget
	}
	return budget
}

func (p *CacheAwarePolicy) evictAffinityLocked() {
	max := p.affinityMax
	if max <= 0 {
		max = defaultAffinityMax
	}
	if len(p.affinities) < max {
		return
	}
	now := p.clock()
	budget := p.affinityEvictBudget(max)
	fallback := ""
	visited := 0
	for k, v := range p.affinities {
		if visited >= budget {
			break
		}
		visited++
		if now.After(v.deadline) {
			delete(p.affinities, k)
			if len(p.affinities) < max {
				return
			}
			continue
		}
		if fallback == "" || k < fallback {
			fallback = k
		}
	}
	if fallback == "" {
		for k := range p.affinities {
			fallback = k
			break
		}
	}
	if fallback != "" {
		delete(p.affinities, fallback)
	}
}

// SetAffinity associates an affinity key with a target worker.
func (p *CacheAwarePolicy) SetAffinity(key, worker string) {
	key = strings.TrimSpace(key)
	worker = strings.TrimSpace(worker)
	if key == "" || worker == "" {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.affinities == nil {
		p.affinities = make(map[string]affinityTarget)
	}
	ttl := p.effectiveAffinityTTL()
	p.evictAffinityLocked()
	p.affinities[key] = affinityTarget{
		worker:   worker,
		deadline: p.clock().Add(ttl),
	}
}

// GetAffinity looks up the unexpired worker affinity for key.
func (p *CacheAwarePolicy) GetAffinity(key string) (string, bool) {
	key = strings.TrimSpace(key)
	if key == "" {
		return "", false
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.affinities == nil {
		return "", false
	}
	entry, ok := p.affinities[key]
	if !ok {
		return "", false
	}
	if p.clock().After(entry.deadline) {
		delete(p.affinities, key)
		return "", false
	}
	return entry.worker, true
}

// ClearAffinity removes any recorded affinity for key.
func (p *CacheAwarePolicy) ClearAffinity(key string) {
	key = strings.TrimSpace(key)
	if key == "" {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.affinities != nil {
		delete(p.affinities, key)
	}
}

func (p *CacheAwarePolicy) WithTierWeightedOverlap(enabled bool, weights TierWeights) *CacheAwarePolicy {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.tierEnabled = enabled
	p.tierExplicit = true
	p.tierWeights = weights
	return p
}

type TierRouteContribution struct {
	Worker     string
	RawOverlap int
	Held       []TierHeldOverlap
	Credit     float64
	Load       int
	Score      float64
	Enabled    bool
	Engine     string
	Model      string
}

func (p *CacheAwarePolicy) TierContribution(worker string, prefix []string, ext func(string) int) TierRouteContribution {
	load := p.effectiveLoad(worker, ext)
	raw := p.index.Overlap(worker, prefix)
	if raw == 0 && p.scorer != nil {
		if d := p.scorer.Depths(prefix)[worker]; d > raw {
			raw = d
		}
	}
	held := p.index.TierOverlap(worker, prefix)
	credit := p.overlapCreditLocked(raw, held)
	return TierRouteContribution{worker, raw, held, credit, load, ScoreWithTierWeightedOverlap(credit, load), p.tierEnabled, "fak_native", "Qwen3.8"}
}

func mixedTierChainFromHeld(held []TierHeldOverlap) []BlockTiers {
	var chain []BlockTiers
	for _, h := range held {
		for i := 0; i < h.Blocks; i++ {
			chain = append(chain, BlockTiers{h.Tier})
		}
	}
	return chain
}

func (p *CacheAwarePolicy) Index() *PrefixResidencyIndex { return p.index }

func (p *CacheAwarePolicy) effectiveLoad(worker string, ext func(string) int) int {
	l := p.index.Occupancy(worker)
	if ext != nil {
		l += ext(worker)
	}
	return l
}

func (p *CacheAwarePolicy) score(worker string, prefix []string, ext func(string) int) float64 {
	return p.TierContribution(worker, prefix, ext).Score
}

func (p *CacheAwarePolicy) pickWorker(workers []string, prefix []string, ext func(string) int) (chosen string, hit bool, ok bool) {
	if len(workers) == 0 {
		return "", false, false
	}
	p.mu.Lock()
	defer p.mu.Unlock()

	pick := p.chooseWorkerLocked(workers, prefix, ext)

	hit = p.index.Overlap(pick, prefix) == len(prefix)
	p.index.Observe(pick, prefix)
	return pick, hit, true
}

func (p *CacheAwarePolicy) chooseWorkerLocked(workers []string, prefix []string, ext func(string) int) string {
	loc := p.localityTarget(workers, prefix, ext)
	bal := p.balanceTarget(workers, ext)

	maxL, minL := p.loadRange(workers, ext)
	skewed := maxL-minL >= p.skew.AbsLoad && float64(maxL) >= p.skew.RelLoad*float64(mathx.MaxInt(minL, 1))
	if skewed {
		return bal
	}
	if p.score(bal, prefix, ext) > p.score(loc, prefix, ext) {
		return bal
	}
	return loc
}

func (p *CacheAwarePolicy) localityTarget(workers []string, prefix []string, ext func(string) int) string {
	best := workers[0]
	bestScore, bestLoad := p.score(best, prefix, ext), p.effectiveLoad(best, ext)
	for _, w := range workers[1:] {
		score, load := p.score(w, prefix, ext), p.effectiveLoad(w, ext)
		switch {
		case score > bestScore:
			best, bestScore, bestLoad = w, score, load
		case score == bestScore && load < bestLoad:
			best, bestLoad = w, load
		case score == bestScore && load == bestLoad && w < best:
			best = w
		}
	}
	return best
}

// balanceTarget is the least-loaded worker; ties break to the lower worker id.
func (p *CacheAwarePolicy) balanceTarget(workers []string, ext func(string) int) string {
	best := workers[0]
	bestLoad := p.effectiveLoad(best, ext)
	for _, w := range workers[1:] {
		if load := p.effectiveLoad(w, ext); load < bestLoad || (load == bestLoad && w < best) {
			best, bestLoad = w, load
		}
	}
	return best
}

func (p *CacheAwarePolicy) loadRange(workers []string, ext func(string) int) (max, min int) {
	max, min = p.effectiveLoad(workers[0], ext), p.effectiveLoad(workers[0], ext)
	for _, w := range workers[1:] {
		l := p.effectiveLoad(w, ext)
		if l > max {
			max = l
		}
		if l < min {
			min = l
		}
	}
	return max, min
}

type AffinityPicker interface {
	PickPolicy
	PickWithAffinity(candidates []PlannerReplica, prefix []string, affinityKey string, load func(name string) int) (PlannerReplica, bool)
}

func (p *CacheAwarePolicy) PickWithAffinity(candidates []PlannerReplica, prefix []string, affinityKey string, load func(name string) int) (PlannerReplica, bool) {
	if len(candidates) == 0 {
		return PlannerReplica{}, false
	}
	names := make([]string, len(candidates))
	byName := make(map[string]PlannerReplica, len(candidates))
	for i, c := range candidates {
		names[i] = c.Name
		byName[c.Name] = c
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	if p.affinities == nil {
		p.affinities = make(map[string]affinityTarget)
	}

	ttl := p.effectiveAffinityTTL()

	trimmed := strings.TrimSpace(affinityKey)
	if trimmed != "" {
		if entry, ok := p.affinities[trimmed]; ok {
			if p.clock().After(entry.deadline) {
				delete(p.affinities, trimmed)
			} else if repl, valid := byName[entry.worker]; valid {
				_, minL := p.loadRange(names, load)
				targetL := p.effectiveLoad(entry.worker, load)
				overloaded := targetL-minL >= p.skew.AbsLoad && float64(targetL) >= p.skew.RelLoad*float64(mathx.MaxInt(minL, 1))
				if !overloaded {
					p.evictAffinityLocked()
					p.affinities[trimmed] = affinityTarget{
						worker:   entry.worker,
						deadline: p.clock().Add(ttl),
					}
					p.index.Observe(entry.worker, prefix)
					return repl, true
				}
			}
		}
	}

	chosenName := p.chooseWorkerLocked(names, prefix, load)
	p.index.Observe(chosenName, prefix)
	if trimmed != "" {
		p.evictAffinityLocked()
		p.affinities[trimmed] = affinityTarget{
			worker:   chosenName,
			deadline: p.clock().Add(ttl),
		}
	}
	return byName[chosenName], true
}

func (p *CacheAwarePolicy) Pick(candidates []PlannerReplica, prefix []string, load func(name string) int) (PlannerReplica, bool) {
	return p.PickWithAffinity(candidates, prefix, "", load)
}

type CacheAwareRoutingResult struct {
	Workers           int                 `json:"workers"`
	Workload          KVFleetWorkloadSpec `json:"workload"`
	Requests          int                 `json:"requests"`
	RoundRobinHitRate float64             `json:"round_robin_hit_rate"`
	CacheAwareHitRate float64             `json:"cache_aware_p2c_hit_rate"`
	HitRateLift       float64             `json:"hit_rate_lift_x"`
}

func MeasureCacheAwareRouting(spec KVFleetWorkloadSpec) CacheAwareRoutingResult {
	stream := spec.buildStream()
	n := spec.Instances
	if n < 1 {
		n = 1
	}
	names := make([]string, n)
	for i := range names {
		names[i] = "w" + strconv.Itoa(i)
	}

	rrIdx := NewPrefixResidencyIndex(spec.CapPerInstance)
	rrHits, cursor := 0, 0
	for _, key := range stream {
		prefix := []string{key}
		chosen := names[cursor%n]
		cursor++
		if rrIdx.Overlap(chosen, prefix) == len(prefix) {
			rrHits++
		}
		rrIdx.Observe(chosen, prefix)
	}

	// Cache-aware power-of-two policy on the same stream and worker set.
	policy := NewCacheAwarePolicy(NewPrefixResidencyIndex(spec.CapPerInstance), DefaultSkewThreshold())
	caHits := 0
	for _, key := range stream {
		if _, hit, ok := policy.pickWorker(names, []string{key}, nil); ok && hit {
			caHits++
		}
	}

	res := CacheAwareRoutingResult{
		Workers:  n,
		Workload: spec,
		Requests: len(stream),
	}
	if len(stream) > 0 {
		res.RoundRobinHitRate = float64(rrHits) / float64(len(stream))
		res.CacheAwareHitRate = float64(caHits) / float64(len(stream))
	}
	if res.RoundRobinHitRate > 0 {
		res.HitRateLift = res.CacheAwareHitRate / res.RoundRobinHitRate
	}
	return res
}

func (p *CacheAwarePolicy) overlapCreditLocked(raw int, held []TierHeldOverlap) float64 {
	if !p.tierEnabled {
		return float64(raw)
	}
	if p.tierExplicit {
		if envEnabled("FAK_GATEWAY_MIXED_TIER_CHAIN_CREDIT") {
			return MixedTierChainCredit(p.tierWeights, mixedTierChainFromHeld(held))
		}
		return TierWeightedOverlapCredit(p.tierWeights, held)
	}
	knownBlocks := 0
	for _, entry := range held {
		if entry.Blocks > 0 && entry.Tier != 0 {
			knownBlocks += entry.Blocks
		}
	}
	if knownBlocks == 0 {
		return float64(raw)
	}
	var weighted float64
	if envEnabled("FAK_GATEWAY_MIXED_TIER_CHAIN_CREDIT") {
		weighted = MixedTierChainCredit(p.tierWeights, mixedTierChainFromHeld(held))
	} else {
		weighted = TierWeightedOverlapCredit(p.tierWeights, held)
	}
	if raw > knownBlocks {
		weighted += float64(raw - knownBlocks)
	}
	return weighted
}
