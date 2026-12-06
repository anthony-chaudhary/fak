package gateway

import (
	"sort"
	"strconv"

	"github.com/anthony-chaudhary/fak/internal/strmatch"
)

type residentSet struct {
	capacity int
	order    []string // least-recently-used first, most-recently-used last
	held     map[string]struct{}
	segments map[string][]string
}

func newResidentSet(capacity int) *residentSet {
	if capacity < 1 {
		capacity = 1
	}
	return &residentSet{
		capacity: capacity,
		held:     make(map[string]struct{}, capacity),
		segments: make(map[string][]string, capacity),
	}
}

func (s *residentSet) holds(key string) bool {
	_, ok := s.held[key]
	return ok
}

// touch marks an already-resident key most-recently-used (a hit re-prefills nothing).
func (s *residentSet) touch(key string) {
	for i, k := range s.order {
		if k == key {
			s.order = append(s.order[:i], s.order[i+1:]...)
			break
		}
	}
	s.order = append(s.order, key)
}

// admit brings a cold prefix resident, evicting the LRU prefix if at capacity.
func (s *residentSet) admit(key string) {
	if s.holds(key) {
		s.touch(key)
		return
	}
	if len(s.order) >= s.capacity {
		evict := s.order[0]
		s.order = s.order[1:]
		delete(s.held, evict)
		delete(s.segments, evict)
	}
	s.order = append(s.order, key)
	s.held[key] = struct{}{}
}

func (s *residentSet) admitPrefix(key string, prefix []string) {
	s.admit(key)
	if len(prefix) > 0 {
		if s.segments == nil {
			s.segments = make(map[string][]string, s.capacity)
		}
		s.segments[key] = append([]string(nil), prefix...)
	}
}

func (s *residentSet) overlap(prefix []string) int {
	if len(prefix) == 0 || len(s.held) == 0 {
		return 0
	}
	best := 0
	for k := range s.held {
		seg := s.segments[k]
		if len(seg) == 0 {
			seg = []string{k}
		}
		if l := strmatch.CommonSlicePrefixLen(seg, prefix); l > best {
			best = l
		}
	}
	return best
}

type FleetRouter interface {
	Route(prefixKey string) (instance int, hit bool)
}

type CacheBlindRouter struct {
	instances []*residentSet
	next      int
}

func newResidentInstances(n, capPerInstance int) []*residentSet {
	if n < 1 {
		n = 1
	}
	insts := make([]*residentSet, n)
	for i := range insts {
		insts[i] = newResidentSet(capPerInstance)
	}
	return insts
}

func NewCacheBlindRouter(n, capPerInstance int) *CacheBlindRouter {
	return &CacheBlindRouter{instances: newResidentInstances(n, capPerInstance)}
}

func (r *CacheBlindRouter) Route(prefixKey string) (int, bool) {
	i := r.next % len(r.instances)
	r.next++
	hit := r.instances[i].holds(prefixKey)
	r.instances[i].admit(prefixKey)
	return i, hit
}

type FleetCacheRouter struct {
	instances []*residentSet
	load      []int

	tolerance float64

	home map[string]int

	idx *loadIndex
}

func NewFleetCacheRouter(n, capPerInstance int) *FleetCacheRouter {
	insts := newResidentInstances(n, capPerInstance)
	return &FleetCacheRouter{instances: insts, load: make([]int, len(insts))}
}

func NewSlackTolerantFleetCacheRouter(n, capPerInstance int, tolerance float64) *FleetCacheRouter {
	r := NewFleetCacheRouter(n, capPerInstance)
	if tolerance > 0 {
		r.tolerance = tolerance
		r.home = make(map[string]int)
	}
	return r
}

func (r *FleetCacheRouter) Route(prefixKey string) (int, bool) {
	if r.tolerance > 0 && len(r.instances) > 1 {
		return r.routeSlack(prefixKey)
	}
	for i, s := range r.instances {
		if s.holds(prefixKey) {
			s.touch(prefixKey)
			r.bumpLoad(i)
			return i, true
		}
	}
	pick := r.coldPlacement()
	r.instances[pick].admit(prefixKey)
	r.bumpLoad(pick)
	return pick, false
}

func (r *FleetCacheRouter) routeSlack(prefixKey string) (int, bool) {
	if r.home == nil {
		r.home = make(map[string]int)
	}
	home, pinned := r.home[prefixKey]
	liveHome := pinned && r.instances[home].holds(prefixKey)
	if liveHome && float64(r.load[home]) <= r.tolerance*float64(r.minLoad()) {
		// Within the bounded slack: keep the sticky placement (prefix hit).
		r.instances[home].touch(prefixKey)
		r.bumpLoad(home)
		return home, true
	}
	exclude := -1
	if liveHome {
		exclude = home
	}
	pick := r.leastLoaded(exclude)
	hit := r.instances[pick].holds(prefixKey)
	r.instances[pick].admit(prefixKey)
	r.bumpLoad(pick)
	r.home[prefixKey] = pick
	return pick, hit
}

type loadIndex struct {
	buckets map[int][]int // load -> instance indices (order not significant)
	keys    []int         // distinct loads, ascending; keys[0] is the minimum
	ptr     *int          // &loads[0] at the last build
	n       int
	first   int
	last    int
}

func newLoadIndex(loads []int) *loadIndex {
	x := &loadIndex{buckets: make(map[int][]int, len(loads))}
	x.rebuild(loads)
	return x
}

func (x *loadIndex) rebuild(loads []int) {
	b := make(map[int][]int, len(loads))
	for i, l := range loads {
		b[l] = append(b[l], i)
	}
	keys := make([]int, 0, len(b))
	for l := range b {
		keys = append(keys, l)
	}
	sort.Ints(keys)
	x.buckets = b
	x.keys = keys
	if len(loads) > 0 {
		x.ptr = &loads[0]
		x.first = loads[0]
		x.last = loads[len(loads)-1]
	} else {
		x.ptr = nil
	}
	x.n = len(loads)
}

func (x *loadIndex) fresh(loads []int) bool {
	if x.n != len(loads) || x.n == 0 {
		return false
	}
	return x.ptr == &loads[0] && x.first == loads[0] && x.last == loads[x.n-1]
}

func (x *loadIndex) set(i, o, v int) {
	if o == v {
		return
	}
	src := x.buckets[o]
	for j := range src {
		if src[j] == i {
			x.buckets[o] = append(src[:j], src[j+1:]...)
			break
		}
	}
	if len(x.buckets[o]) == 0 {
		delete(x.buckets, o)
		x.dropKey(o)
	}
	if _, ok := x.buckets[v]; !ok {
		x.insertKey(v)
	}
	x.buckets[v] = append(x.buckets[v], i)
}

// dropKey removes load l from the sorted key list (no-op if absent).
func (x *loadIndex) dropKey(l int) {
	for j := range x.keys {
		if x.keys[j] == l {
			x.keys = append(x.keys[:j], x.keys[j+1:]...)
			return
		}
	}
}

// insertKey adds load l to the sorted key list in ascending position.
func (x *loadIndex) insertKey(l int) {
	j := len(x.keys)
	for k := range x.keys {
		if x.keys[k] > l {
			j = k
			break
		}
	}
	x.keys = append(x.keys, 0)
	copy(x.keys[j+1:], x.keys[j:])
	x.keys[j] = l
}

func (r *FleetCacheRouter) ensureFresh() {
	if r.idx == nil {
		r.idx = newLoadIndex(r.load)
		return
	}
	if !r.idx.fresh(r.load) {
		r.idx.rebuild(r.load)
	}
}

func (r *FleetCacheRouter) bumpLoad(i int) {
	if r.tolerance <= 0 {
		r.load[i]++
		return
	}
	r.ensureFresh()
	old := r.load[i]
	r.load[i] = old + 1
	r.idx.set(i, old, old+1)
}

func (r *FleetCacheRouter) minLoad() int {
	r.ensureFresh()
	return r.idx.keys[0]
}

func (r *FleetCacheRouter) leastLoaded(except int) int {
	r.ensureFresh()
	best := -1
	for _, l := range r.idx.keys {
		for _, i := range r.idx.buckets[l] {
			if i == except {
				continue
			}
			if best == -1 || i < best {
				best = i
			}
		}
		if best != -1 {
			return best
		}
	}
	return best
}

func (r *FleetCacheRouter) coldPlacement() int {
	best := 0
	for i := 1; i < len(r.instances); i++ {
		bi, ci := len(r.instances[best].order), len(r.instances[i].order)
		switch {
		case ci < bi:
			best = i
		case ci == bi && r.load[i] < r.load[best]:
			best = i
		}
	}
	return best
}

// FleetRoutingStats is one routing policy's outcome over a request stream.
type FleetRoutingStats struct {
	Requests int     `json:"requests"`
	Hits     int     `json:"hits"`
	HitRate  float64 `json:"hit_rate"`
}

func runFleetPolicy(router FleetRouter, stream []string) FleetRoutingStats {
	hits := 0
	for _, key := range stream {
		if _, hit := router.Route(key); hit {
			hits++
		}
	}
	st := FleetRoutingStats{Requests: len(stream), Hits: hits}
	if len(stream) > 0 {
		st.HitRate = float64(hits) / float64(len(stream))
	}
	return st
}

type KVFleetWorkloadSpec struct {
	Instances      int `json:"instances"`
	CapPerInstance int `json:"cap_per_instance_prefixes"`
	PrefixFamilies int `json:"prefix_families"`
	HotWeight      int `json:"zipf_hot_weight"`
}

func (w KVFleetWorkloadSpec) buildStream() []string {
	remaining := make([]int, w.PrefixFamilies)
	total := 0
	for i := range remaining {
		n := w.HotWeight / (i + 1)
		if n < 1 {
			n = 1
		}
		remaining[i] = n
		total += n
	}
	stream := make([]string, 0, total)
	for emitted := 0; emitted < total; {
		for i := range remaining {
			if remaining[i] > 0 {
				stream = append(stream, prefixKey(i))
				remaining[i]--
				emitted++
			}
		}
	}
	return stream
}

func prefixKey(family int) string {
	return "prefix-family-" + strconv.Itoa(family)
}

type KVFleetCompetitor struct {
	Name             string  `json:"name"`
	CrossReplicaHit  float64 `json:"cross_replica_cache_hit"`
	Replicas         int     `json:"replicas"`
	DownstreamEffect string  `json:"downstream_wallclock_effect"`
	Source           string  `json:"source"`
}

type KVFleetRoutingResult struct {
	Harness     string              `json:"harness"`
	Workload    KVFleetWorkloadSpec `json:"workload"`
	CacheBlind  FleetRoutingStats   `json:"cache_blind_round_robin"`
	KVAware     FleetRoutingStats   `json:"kv_aware_locality"`
	HitRateLift float64             `json:"hit_rate_lift_x"`
	Competitor  KVFleetCompetitor   `json:"competitor"`
}

const (
	defaultKVFleetInstances      = 4
	defaultKVFleetCapPerInstance = 8
	defaultKVFleetPrefixFamilies = 28
	defaultKVFleetHotWeight      = 120

	competitorDynamoCrossReplicaHit = 0.89
	competitorDynamoReplicas        = 4
)

func DefaultKVFleetWorkloadSpec() KVFleetWorkloadSpec {
	return DefaultKVFleetWorkload
}

func MeasureKVAwareFleetRouting(spec KVFleetWorkloadSpec) KVFleetRoutingResult {
	stream := spec.buildStream()
	blind := runFleetPolicy(NewCacheBlindRouter(spec.Instances, spec.CapPerInstance), stream)
	aware := runFleetPolicy(NewFleetCacheRouter(spec.Instances, spec.CapPerInstance), stream)
	lift := 0.0
	if blind.HitRate > 0 {
		lift = aware.HitRate / blind.HitRate
	}
	return KVFleetRoutingResult{
		Harness:     "TestKVAwareFleetRoutingHitRate",
		Workload:    spec,
		CacheBlind:  blind,
		KVAware:     aware,
		HitRateLift: lift,
		Competitor: KVFleetCompetitor{
			Name:             "Baseten on NVIDIA Dynamo (KV-aware router)",
			CrossReplicaHit:  competitorDynamoCrossReplicaHit,
			Replicas:         competitorDynamoReplicas,
			DownstreamEffect: "-50% TTFT / +62% output tok/s / +61% RPS on Qwen3 480B ~50k-token inputs (host-gated; not measured here)",
			Source:           "https://www.baseten.co/blog/how-baseten-achieved-2x-faster-inference-with-nvidia-dynamo/ (2025-01)",
		},
	}
}

var DefaultKVFleetWorkload = KVFleetWorkloadSpec{
	Instances:      defaultKVFleetInstances,
	CapPerInstance: defaultKVFleetCapPerInstance,
	PrefixFamilies: defaultKVFleetPrefixFamilies,
	HotWeight:      defaultKVFleetHotWeight,
}
