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

// Cache-aware fleet routing POLICY — the per-worker prefix-residency index + the
// power-of-two-choices scorer that lands on the ReplicaDispatch skeleton's pick()
// seam (issue #41, build-on #45). The skeleton supplies the replica set and the
// dispatch path; this file supplies only the PLACEMENT POLICY: given a request's
// shared prefix and the live worker set, which worker already holds (or should
// home) that prefix's KV so the prefill is reused instead of recomputed cold.
//
// It is the SHARED substrate the issue names: one residency index, two emitters.
//   - Track A (RIDE): an external engine's KV-cache-events (vLLM KV-events / SGLang
//     RadixAttention signal) lower into KVCacheEvent and are folded by Ingest.
//   - Track B (NATIVE): fak's own internal/radixkv per-worker residency is pulled
//     in through the ResidentPrefixSource seam (IngestResidentPrefixes) without the
//     gateway importing the cache implementation.
// Both populate the SAME PrefixResidencyIndex schema; the scorer is emitter-blind.
//
// SOTA posture (not a strawman): SGLang TierPolicy keeps an APPROXIMATE per-worker radix
// tree, scores longest-prefix overlap, and falls back to plain load-balancing once
// the per-worker trees skew past a balancing threshold — so shared-prefix traffic
// does not herd onto one hot replica. This file mirrors that policy class. It is
// control-plane signal only: no KV bytes move here (that is the native KV-transport
// seed, #29), and the prefill/decode role split is its own seed (#28); this index is
// THAT seed's documented prerequisite (see ResidencyView).

// residencyOp tags a KV-cache-event: a span became resident on a worker, or it was
// evicted. The fak-owned fleet index consumes these; it does not reimplement the
// engine's cache (issue non-goal — consume KV-events, do not fork vLLM/SGLang).
type residencyOp string

const (
	// ResidentAdd folds a "worker now holds this prefix KV" signal into the index
	// (a vLLM block-stored event / an SGLang radix-insert / a native radixkv insert).
	ResidentAdd residencyOp = "resident"
	// ResidentDrop folds an eviction (cachemeta.KVOffload / an LRU leaf eviction) so
	// the index stops routing to a worker that no longer holds the span.
	ResidentDrop residencyOp = "evicted"
)

// KVCacheEvent is the fleet-index unit one residency transition lowers into. Prefix
// is the leading run of stable SEGMENT identities of the shared prefix whose KV the
// transition concerns — a token-block hash from a vLLM KV-cache-event, an SGLang
// radix segment, or a gateway-derived per-message digest (see prefixSegments). The
// index is segment-typed and engine-blind, so the same Ingest serves both tracks.
// This is the consumer the cachemeta.KVRoute seam (a KV-aware router pinning a
// request to the replica holding the span) was named-but-unconsumed for.
type KVCacheEvent struct {
	Worker string
	Op     residencyOp
	Prefix []string
	Tier   OverlapTier
}

// ExternalKVCacheEventBatch is the field-only shape the Track-A bridge consumes
// from a serving engine's KV-event stream. vLLM emits BlockStored/BlockRemoved/
// AllBlocksCleared over block hashes; SGLang exposes the same information as radix
// segment residency. The gateway treats each block hash as one prefix segment and
// folds the resulting leading runs into the shared PrefixResidencyIndex.
type ExternalKVCacheEventBatch struct {
	Worker string
	Events []ExternalKVCacheEvent
}

// ExternalKVCacheEvent is one external-engine KV residency transition. Type uses
// the public engine event vocabulary ("BlockStored", "BlockRemoved",
// "AllBlocksCleared"); BlockHashes is the ordered prefix-block run affected by the
// event.
type ExternalKVCacheEvent struct {
	Type        string
	BlockHashes []string
}

// ResidentPrefixSource is the native (Track B) emitter seam: anything that can report
// the resident token-prefixes it currently holds. internal/radixkv (the shipped
// single-process radix prefix cache) is the native source — a per-worker adapter
// reads its resident leaf paths and feeds them in — but the gateway depends only on
// this interface, never on the cache implementation, so the dependency stays inverted.
type ResidentPrefixSource interface {
	// ResidentPrefixes returns the prefixes (each a leading segment run) the source
	// currently holds KV for, most-significant prefix first is not required.
	ResidentPrefixes() [][]string
}

// ResidentWorker is one worker's measured overlap with a queried prefix — the row the
// P/D orchestrator reads to co-locate decode with the replica holding the prefill KV.
type ResidentWorker struct {
	Worker  string
	Overlap int
}

// ResidencyView is the documented, read-only contract the prefill/decode orchestration
// seed (#28 native role split; #37 external P/D orchestration) consumes. It is THAT
// seed's named prerequisite: before splitting prefill from decode, the orchestrator
// must know which replica already holds (or, via a residency event, will receive) a
// request's KV, so it can place the decode where the prefill KV lives instead of
// moving bytes. PrefixResidencyIndex implements it; the orchestrator depends only on
// this interface, never on the index's internals.
type ResidencyView interface {
	// Overlap reports the longest resident leading-segment run worker is known to hold
	// for prefix (0 when the worker holds nothing of it).
	Overlap(worker string, prefix []string) int
	// ResidentWorkers lists every worker with nonzero overlap for prefix, best-overlap
	// first (ties broken by worker id) — the placement candidate set, ranked.
	ResidentWorkers(prefix []string) []ResidentWorker
}

// workerResidency is one worker's APPROXIMATE residency: a capacity-bounded LRU set of
// the prefixes it is known to hold KV for. Overlap is the longest common leading run
// over the held set — the SGLang-approximate per-worker tree, not an exact global
// state (issue non-goal: approximate per-worker trees + skew fallback are the target).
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

// removeFromOrder drops the first occurrence of k from the LRU order slice (a no-op if
// absent). Shared by touch (re-append to the MRU end) and drop (forget entirely).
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

// PrefixResidencyIndex is the fleet-level, per-worker prefix-residency index: a map
// from worker id to that worker's approximate resident-prefix set. It is the
// shared-substrate structure both emitters populate and the scorer reads. Safe for
// concurrent use.
type PrefixResidencyIndex struct {
	mu       sync.Mutex
	capacity int
	workers  map[string]*workerResidency
}

// NewPrefixResidencyIndex builds an empty index. capacityPerWorker bounds how many
// distinct resident prefixes each worker's approximate tree retains (LRU past it).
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

// Ingest folds one KV-cache-event (Track A) into the index. An empty worker or prefix
// is a no-op so a malformed event stream cannot corrupt the index.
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

// IngestExternalKVCacheEvents folds one external serving-engine KV-event batch into
// the same per-worker residency index the router scores against. A BlockStored event
// with hashes [h1,h2,h3] admits the cumulative prefix runs [h1], [h1,h2],
// [h1,h2,h3]; a BlockRemoved event drops every held prefix containing the removed
// block(s), avoiding a false full-prefix hit after an engine eviction.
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

// Observe is the convenience emitter both the live scorer (after it homes a request)
// and the Track-B adapter use: it records that worker now holds prefix's KV.
func (x *PrefixResidencyIndex) Observe(worker string, prefix []string) {
	x.Ingest(KVCacheEvent{Worker: worker, Op: ResidentAdd, Prefix: prefix})
}

// IngestResidentPrefixes is the Track-B (NATIVE) fold: pull a worker's current
// resident prefixes from a native source (internal/radixkv) and admit each. Returns
// the count admitted. Wiring a single emitter is enough — the schema is shared.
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

// Occupancy is a worker's resident distinct-prefix count — the bounded load term the
// scorer's cold placement uses to fill the fleet evenly before any worker evicts.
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

// SkewThreshold is the documented balancing threshold that decides when the per-worker
// trees have skewed far enough that locality routing would herd shared-prefix traffic
// onto one hot replica — at which point the scorer drops locality and routes purely by
// load (SGLang TierPolicy's balancing-threshold behavior). A fleet is "skewed" when BOTH
// hold: the busiest candidate's load exceeds the idlest by at least AbsLoad (absolute
// guard, so a near-balanced fleet is never tripped by noise) AND is at least RelLoad×
// the idlest (relative guard, so the threshold scales with fleet load). Rationale: the
// absolute term stops fallback from firing on tiny fleets where a 1-request gap is
// meaningless; the relative term keeps locality alive on a uniformly busy fleet where
// every worker is loaded but none is disproportionately hot.
type SkewThreshold struct {
	AbsLoad int
	RelLoad float64
}

// DefaultSkewThreshold is the standing threshold: a busiest-minus-idlest load gap of 8
// in-flight requests AND a busiest ≥ 1.5× the idlest. Documented so an operator can
// tune the locality/balance trade-off without reading the code.
func DefaultSkewThreshold() SkewThreshold { return SkewThreshold{AbsLoad: 8, RelLoad: 1.5} }

// CacheAwarePolicy is the power-of-two-choices, cache-aware pick policy. For each
// request it forms TWO choices over the live candidate set — the LOCALITY target (the
// worker with the longest resident prefix overlap) and the BALANCE target (the
// least-loaded worker) — and routes to whichever wins the cache-aware score
// (prefix-overlap-length × inverse-load). Two choices, picked by score, is the
// power-of-two-choices discipline that keeps a hot prefix's holder from absorbing all
// of its traffic: as the holder's load climbs, its score falls toward the idle balance
// target. Past the documented SkewThreshold it drops locality entirely and routes by
// load alone. Safe for concurrent use.
type affinityTarget struct {
	worker   string
	deadline time.Time
}

// defaultAffinityMax bounds the session-affinity map so transient session ids that
// are never queried again cannot grow it without limit in a long-running server.
const defaultAffinityMax = 10_000

type CacheAwarePolicy struct {
	mu          sync.Mutex
	index       *PrefixResidencyIndex
	scorer      *PrefixResidencyScorer
	skew        SkewThreshold
	tierEnabled bool
	tierWeights TierWeights
	decode      decodeFootprintRouteState
	affinityTTL time.Duration
	affinityMax int
	affinities  map[string]affinityTarget
	now         func() time.Time
}

// NewCacheAwarePolicy builds the policy over a residency index (a fresh one is created
// when index is nil) and a skew threshold (defaults filled when zero).
func NewCacheAwarePolicy(index *PrefixResidencyIndex, skew SkewThreshold) *CacheAwarePolicy {
	if index == nil {
		index = NewPrefixResidencyIndex(64)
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
		decode:      newDecodeFootprintRouteState(DefaultDecodeFootprintConfig()),
		affinityTTL: 5 * time.Minute,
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

// WithAffinityMax sets the maximum number of retained session affinities. Values
// <= 0 restore the default bound. Callers must hold the policy lock or call this
// before concurrent use.
func (p *CacheAwarePolicy) WithAffinityMax(max int) *CacheAwarePolicy {
	p.mu.Lock()
	defer p.mu.Unlock()
	if max <= 0 {
		max = defaultAffinityMax
	}
	p.affinityMax = max
	return p
}

// affinityEvictBudget bounds the per-call scan used to make room for a new
// affinity entry, so a server at capacity never pays an O(capacity) cost on the
// serving hot path. The budget grows with capacity but stays a small fraction of
// it, so a bounded number of calls fully drains expired entries.
func (p *CacheAwarePolicy) affinityEvictBudget(max int) int {
	budget := max / 64
	if budget < 16 {
		budget = 16
	}
	if budget > 512 {
		budget = 512
	}
	return budget
}

// evictAffinityLocked makes room for one new affinity entry when the map is at
// capacity. It scans at most affinityEvictBudget entries: expired entries are
// dropped, and if none of the visited entries has expired one is removed as the
// capacity victim. Go's randomized map iteration keeps the victim spread across
// one-shot keys, so a stream of transient session ids cannot grow the map without
// bound. Callers must hold p.mu.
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
	ttl := p.affinityTTL
	if ttl <= 0 {
		ttl = 5 * time.Minute
	}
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

// WithTierWeightedOverlap enables live tier-aware credit. Invalid weights fail closed;
// passing enabled=false is the rollback path to the historical raw-overlap score.
func (p *CacheAwarePolicy) WithTierWeightedOverlap(enabled bool, weights TierWeights) *CacheAwarePolicy {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.tierEnabled = enabled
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
	credit := float64(raw)
	if p.tierEnabled {
		if envEnabled("FAK_GATEWAY_MIXED_TIER_CHAIN_CREDIT") {
			credit = MixedTierChainCredit(p.tierWeights, mixedTierChainFromHeld(held))
		} else {
			credit = TierWeightedOverlapCredit(p.tierWeights, held)
		}
	}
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

// Index exposes the underlying residency index so callers can attach emitters (Ingest
// for Track A, IngestResidentPrefixes for Track B) and so the P/D seed can read it as
// a ResidencyView.
func (p *CacheAwarePolicy) Index() *PrefixResidencyIndex { return p.index }

// effectiveLoad is a worker's load for scoring: its resident occupancy (the bounded
// fill term that spreads cold prefixes to emptier workers) plus any external load
// (the live in-flight count membership supplies). ext may be nil.
func (p *CacheAwarePolicy) effectiveLoad(worker string, ext func(string) int) int {
	l := p.index.Occupancy(worker)
	if ext != nil {
		l += ext(worker)
	}
	return l
}

// score is the cache-aware scorer: prefix-overlap-length × inverse-load, with
// inverse-load = 1/(1+load) so a zero-load worker scores its full overlap and load
// only ever discounts. A cold worker (overlap 0) scores 0.
func (p *CacheAwarePolicy) score(worker string, prefix []string, ext func(string) int) float64 {
	return p.TierContribution(worker, prefix, ext).Score
}

// pickWorker is the name-level core the PlannerReplica adapter and the measurement
// harness share. It returns the chosen worker, whether that worker already held the
// FULL prefix (a routing-decision cache hit — no cold re-prefill), and ok=false only
// when there are no workers. It self-populates the index (Observe) so native routing
// builds residency the way an emitter would.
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
		// Balancing threshold crossed: drop locality, route by load alone so
		// shared-prefix traffic stops herding onto the hot holder.
		return bal
	}
	if p.score(bal, prefix, ext) > p.score(loc, prefix, ext) {
		return bal
	}
	return loc
}

// localityTarget is the worker holding the longest resident overlap with prefix; ties
// break to the lighter-loaded worker, then to the lower worker id (deterministic).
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

// AffinityPicker is the additive interface for placement implementations
// that support session-keyed sticky routing for multi-turn prompt cache affinity.
type AffinityPicker interface {
	PickPolicy
	PickWithAffinity(candidates []PlannerReplica, prefix []string, affinityKey string, load func(name string) int) (PlannerReplica, bool)
}

// PickWithAffinity implements AffinityPicker: it routes with affinity
// when affinityKey is non-empty, sticking to an unexpired target worker among candidates
// unless severely skewed/overloaded. On affinity miss, expiration, or target overload,
// it falls back to standard cache-aware placement and updates the affinity target.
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

	ttl := p.affinityTTL
	if ttl <= 0 {
		ttl = 5 * time.Minute
	}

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

// Pick implements PickPolicy: it adapts the live PlannerReplica candidate set to the
// name-level core and maps the chosen name back to its replica. ok=false only when the
// candidate set is empty (the router then falls back to its round-robin path).
func (p *CacheAwarePolicy) Pick(candidates []PlannerReplica, prefix []string, load func(name string) int) (PlannerReplica, bool) {
	return p.PickWithAffinity(candidates, prefix, "", load)
}

// CacheAwareRoutingResult is the measured witness for the cache-aware-beats-round-robin
// acceptance: both policies' prefix-cache hit-rates on the SAME synthetic shared-prefix
// stream, over an index with identical residency mechanics, so the lift isolates the
// PICK policy exactly (the fleet analogue of the on-instance FCFS→cache-aware recovery).
type CacheAwareRoutingResult struct {
	Workers           int                 `json:"workers"`
	Workload          KVFleetWorkloadSpec `json:"workload"`
	Requests          int                 `json:"requests"`
	RoundRobinHitRate float64             `json:"round_robin_hit_rate"`
	CacheAwareHitRate float64             `json:"cache_aware_p2c_hit_rate"`
	HitRateLift       float64             `json:"hit_rate_lift_x"`
}

// MeasureCacheAwareRouting routes one shared-prefix workload through round-robin and
// through the cache-aware power-of-two policy and reports the measured hit-rates. Pure
// and deterministic: the same spec always yields the same numbers, so a committed
// witness stays reproducible. Both arms use a PrefixResidencyIndex of the same
// capacity; only the placement differs, so the lift is the policy's, not the cache's.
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

	// Baseline: cache-blind round-robin over identical residency mechanics. A hit is a
	// request whose round-robin-chosen worker already held the full prefix.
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
