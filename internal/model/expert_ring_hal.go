package model

import (
	"errors"
	"sort"
	"strings"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/polymodel"
)

var errUntrackedExpertResidency = errors.New("routed expert has permanent residency outside the declared ring budget")

func (s *Session) routedExpertRing(name string) *pagedRing {
	if s == nil || !isRoutedExpertWeight(name) {
		return nil
	}
	s.validateCheckpointDeviceRingBudget(name)
	if s.ExpertRingBytes <= 0 || s.Backend == nil || s.halClosed {
		return nil
	}
	if s.expertRing == nil {
		s.expertRing = newPagedRing(s.Backend, s.ExpertRingBytes)
		s.expertRing.policy = s.ExpertRingEvict
		s.warmStartExpertPins(s.expertRing)
	}
	return s.expertRing
}

func (s *Session) validateCheckpointDeviceRingBudget(name string) int64 {
	if s == nil || s.M == nil {
		return 0
	}
	declared := s.M.expertCheckpoint.DeviceRingBudget()
	if declared <= 0 {
		return 0
	}
	s.ensureOpenBackendSession()
	if s.ExpertRingBytes != declared {
		s.failExpertRing(s.expertRing, &ExpertCheckpointDeviceBudgetError{Tensor: name, Bytes: declared, Budget: s.ExpertRingBytes})
	}
	if s.expertRing != nil && s.expertRing.budget() != declared {
		s.failExpertRing(s.expertRing, &ExpertCheckpointDeviceBudgetError{Tensor: name, Bytes: declared, Budget: s.expertRing.budget()})
	}
	if s.Backend == nil {
		s.failExpertRing(s.expertRing, errUntrackedExpertResidency)
	}
	return declared
}

func (s *Session) weightHALStagedBounded(key, name string, mk func() compute.Tensor, dtype compute.Dtype, weightBytes int64) compute.Tensor {
	declared := int64(0)
	if isRoutedExpertWeight(name) {
		declared = s.validateCheckpointDeviceRingBudget(name)
	}
	strict := isRoutedExpertWeight(name) && (declared > 0 || s.executionPolicy == ExecutionPolicyDeviceOnly && s.ExpertRingBytes > 0)
	if strict {
		s.ensureOpenBackendSession()
	}
	if s.halW != nil {
		if t, ok := s.halW[key]; ok {
			if strict {
				cause := errUntrackedExpertResidency
				if weightBytes > s.ExpertRingBytes {
					cause = errors.Join(cause, polymodel.ErrTooLarge)
				}
				s.failExpertRing(s.expertRing, cause)
			}
			return t
		}
	}
	if r := s.routedExpertRing(name); r != nil {
		done := s.ringEnter(r)
		defer done()
		pinned := false
		if layer, expert, ok := routedExpertIdentity(name); ok {
			pinned = r.isExpertPinned(layer, expert)
			r.observeExpert(layer, expert)
			r.observeTrace(layer, expert, weightBytes)
		}
		if t, err := r.stageWithError(key, mk, dtype, weightBytes, pinned); err == nil {
			return t
		} else if strict {
			s.failExpertRing(r, err)
		}
	}
	if isRoutedExpertWeight(name) {
		if s.halW != nil {
			if t, ok := s.halW[key]; ok {
				return t
			}
		}
		t := s.Backend.Upload(mk(), dtype)
		if s.halW != nil {
			s.halW[key] = t
		}
		return t
	}
	return s.weightHALStaged(key, mk, dtype)
}

func (s *Session) failExpertRing(r *pagedRing, cause error) {
	backend := ""
	if s.Backend != nil {
		backend = s.Backend.Name()
	}
	err := &BackendForwardOperationError{
		Backend: backend,
		Forward: s.deviceOnlyForward(),
		Path:    "expert-ring",
		Layer:   -1,
		Stage:   "routed expert residency",
		Cause:   cause,
	}
	s.halFailure = err
	s.cancelRingSpan(r)
	s.closeBackendOwned()
	panic(err)
}

func q4kResidentBytes(qt *q4kTensor) int64 {
	if qt == nil {
		return 0
	}
	if qt.lazy != nil {
		return int64(qt.lazy.Bytes)
	}
	return int64(len(qt.raw))
}

func kQuantResidentBytes(qt *kQuantTensor) int64 {
	if qt == nil {
		return 0
	}
	if qt.lazy != nil {
		return int64(qt.lazy.Bytes)
	}
	return int64(len(qt.raw))
}

func q8ResidentBytes(qt *q8Tensor) int64 {
	if qt == nil {
		return 0
	}
	return int64(len(qt.q)) + 4*int64(len(qt.d))
}

type ExpertRingStats struct {
	Enabled          bool                  `json:"enabled"`
	Policy           ExpertRingEvictPolicy `json:"policy"`
	PolicyGeneration uint64                `json:"policy_generation"`
	BudgetBytes      int64                 `json:"budget_bytes"`
	ResidentBytes    int64                 `json:"resident_bytes"`
	PeakBytes        int64                 `json:"peak_bytes"`
	ResidentCount    int                   `json:"resident_count"`
	PageIns          int                   `json:"page_ins"`
	Hits             int                   `json:"hits"`
	Evictions        int                   `json:"evictions"`
	Lookups          int                   `json:"lookups"`
	Refusals         int                   `json:"refusals"`
	PageInBytes      int64                 `json:"page_in_bytes"`
	PinnedCount      int                   `json:"pinned_count"`
	Prefetched       int                   `json:"prefetched"`
	ActivatedExperts int                   `json:"activated_experts"`
	ActivatedCovered int                   `json:"activated_covered"`
	AsyncOverlapped  int                   `json:"async_overlapped"`
	AsyncWaited      int                   `json:"async_waited"`
	StableCapBytes   int64                 `json:"stable_cap_bytes,omitempty"`
	StableBytes      int64                 `json:"stable_bytes,omitempty"`
	// ErgoLRU carries the Ergo bulk-DMA expert LRU's per-token miss-byte counters when attached.
	ErgoLRU *ErgoExpertLRUStats `json:"ergo_expert_lru,omitempty"`
}

func (s ExpertRingStats) AsyncOverlapFraction() float64 {
	fenced := s.AsyncOverlapped + s.AsyncWaited
	if fenced <= 0 {
		return 0
	}
	return float64(s.AsyncOverlapped) / float64(fenced)
}

func (s *Session) ExpertRing() ExpertRingStats {
	var lru *ErgoExpertLRUStats
	if st, ok := s.ErgoExpertLRU(); ok {
		lru = &st
	}
	if s == nil || s.expertRing == nil {
		return ExpertRingStats{ErgoLRU: lru}
	}
	r := s.expertRing
	done := s.ringEnter(r)
	defer done()
	st := r.stats()
	st.ErgoLRU = lru
	return st
}

func (r *pagedRing) stats() ExpertRingStats {
	return ExpertRingStats{
		Enabled:          true,
		Policy:           r.policy,
		PolicyGeneration: r.policyGeneration,
		BudgetBytes:      r.budget(),
		ResidentBytes:    r.used(),
		PeakBytes:        r.peakUsed(),
		ResidentCount:    r.residentCount(),
		PageIns:          r.pageIn,
		Hits:             r.hit,
		Evictions:        r.evict,
		Lookups:          r.lookups,
		Refusals:         r.refused,
		PageInBytes:      r.pageInBytes,
		StableCapBytes:   r.stableCap,
		StableBytes:      r.stableBytes,
		PinnedCount:      r.pins.Len(),

		Prefetched:       r.prefetched,
		ActivatedExperts: r.activatedExperts,
		ActivatedCovered: r.activatedCovered,
		AsyncOverlapped:  r.asyncOverlapped,
		AsyncWaited:      r.asyncWaited,
	}
}

type PagedExpertWindow struct {
	Experts        int   // E: routed experts per layer (Config.NumExperts)
	AvgExpertBytes int64 // resident bytes of ONE expert's three projections
	Budget         int64 // the session's declared expert-ring weight-byte budget
}

func (w PagedExpertWindow) K() int {
	if w.Experts <= 0 || w.AvgExpertBytes <= 0 || w.Budget <= 0 {
		return 0
	}
	k := int(w.Budget / w.AvgExpertBytes)
	if k > w.Experts {
		return w.Experts
	}
	return k
}

func PagedExpertWavePlan(demand, k int) int {
	if n := demand - k; n > 0 {
		return n
	}
	return 0
}

type PagedExpertSplit struct {
	Layer         int
	K             int // auto-sized window observed on the recorded steps
	Steps         int
	Demand        int // sum over steps of the distinct-expert demand (residents ∪ picks)
	Hits          int // picks whose three projections were all resident at decide time
	Misses        int // picks paged in through the ring's ordinary demand path
	WaveEvictions int // sum over steps of the planned LRU wave sizes
}

var pagedExpertState = struct {
	mu     sync.Mutex
	splits map[*Session]map[int]*PagedExpertSplit
}{splits: map[*Session]map[int]*PagedExpertSplit{}}

func PagedExpertSplitsFor(s *Session) []PagedExpertSplit {
	if s == nil {
		return nil
	}
	pagedExpertState.mu.Lock()
	defer pagedExpertState.mu.Unlock()
	byLayer := pagedExpertState.splits[s]
	if len(byLayer) == 0 {
		return nil
	}
	out := make([]PagedExpertSplit, 0, len(byLayer))
	for _, sp := range byLayer {
		out = append(out, *sp)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Layer < out[j].Layer })
	return out
}

func ResetPagedExpertSplits(s *Session) {
	if s == nil {
		return
	}
	pagedExpertState.mu.Lock()
	delete(pagedExpertState.splits, s)
	pagedExpertState.mu.Unlock()
}

// recordPagedExpertSplit folds one decided layer entry into s's ledger.
func recordPagedExpertSplit(s *Session, layer, k, demand, hits, misses, wave int) {
	if s == nil {
		return
	}
	pagedExpertState.mu.Lock()
	byLayer := pagedExpertState.splits[s]
	if byLayer == nil {
		byLayer = map[int]*PagedExpertSplit{}
		pagedExpertState.splits[s] = byLayer
	}
	sp := byLayer[layer]
	if sp == nil {
		sp = &PagedExpertSplit{Layer: layer}
		byLayer[layer] = sp
	}
	sp.Steps++
	sp.K = k
	sp.Demand += demand
	sp.Hits += hits
	sp.Misses += misses
	sp.WaveEvictions += wave
	pagedExpertState.mu.Unlock()
}

func ringKeyExpertIdentity(key polymodel.ModelID) (layer, expert int, ok bool) {
	name := string(key)
	switch {
	case strings.HasPrefix(name, "q4k:"):
		name = name[len("q4k:"):]
	case strings.HasPrefix(name, "kquant-raw:"):
		name = name[len("kquant-raw:"):]
	default:
		return 0, 0, false
	}
	return routedExpertIdentity(name)
}

func (s *Session) pagedExpertDecide(layer int, picks []routePick, r *pagedRing, names [][3]string) {
	if s == nil || r == nil || s.M == nil || len(picks) == 0 || len(names) != len(picks) {
		return
	}
	done := s.ringEnter(r)
	defer done()
	// Auto-K sizing, measured on the first pick's own triple: one expert's three projections.
	var expertBytes int64
	sized := true
	for _, name := range names[0] {
		w, ok := s.resolveExpertWeight(name)
		if !ok {
			sized = false
			break
		}
		switch {
		case w.ck != nil:
			expertBytes += w.ck.bytes
		case w.q4 != nil:
			expertBytes += q4kResidentBytes(w.q4)
		default:
			expertBytes += kQuantResidentBytes(w.kq)
		}
	}
	win := PagedExpertWindow{Experts: s.M.Cfg.NumExperts, Budget: s.ExpertRingBytes}
	if sized && expertBytes > 0 {
		win.AvgExpertBytes = expertBytes
	}
	k := win.K()
	incoming := make(map[int]struct{}, len(picks))
	for _, p := range picks {
		incoming[p.expert] = struct{}{}
	}
	counted := make(map[int]struct{})
	demand := 0
	for key := range r.resident {
		l, ex, ok := ringKeyExpertIdentity(key)
		if !ok || l != layer {
			continue
		}
		if _, in := incoming[ex]; in {
			continue
		}
		if _, done := counted[ex]; done {
			continue
		}
		counted[ex] = struct{}{}
		demand++
	}
	demand += len(incoming)
	wave := PagedExpertWavePlan(demand, k)
	hits, misses := 0, 0
	for slot := range picks {
		hit := true
		for _, name := range names[slot] {
			w, ok := s.resolveExpertWeight(name)
			if !ok || !r.isResident(w.halKey()) {
				hit = false
				break
			}
		}
		if hit {
			hits++
		} else {
			misses++
		}
	}
	recordPagedExpertSplit(s, layer, k, demand, hits, misses, wave)
}
