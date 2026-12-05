package model

import (
	"fmt"
	"os"
	"sort"

	"github.com/anthony-chaudhary/fak/internal/polymodel"
)

func (t *ExpertCheckpointTier) admitBounded(id polymodel.ModelID, name string, w expertWeight, slab int64) (expertWeight, error) {
	if t.retainedLayers != nil && !t.retainedLayers[t.index[name].layer] {
		return w, nil
	}
	evicted, admitErr := t.pool.Admit(polymodel.Model{ID: id, WeightBytes: slab})
	if admitErr != nil {
		if t.pool.Budget() > 0 {
			refusal := &ExpertCheckpointBudgetError{Tensor: name, Bytes: slab, Budget: t.pool.Budget()}
			t.failures, t.lastErr = t.failures+1, refusal
			return expertWeight{}, refusal
		}
		return w, nil
	}
	for _, vid := range evicted {
		delete(t.host, vid)
		t.evictions++
	}
	t.host[id] = w
	if used := t.pool.Used(); used > t.peak {
		t.peak = used
	}
	return w, nil
}

func (t *ExpertCheckpointTier) fault(name string) (w expertWeight, err error) {
	if t == nil {
		return expertWeight{}, fmt.Errorf("%w: %s (no checkpoint tier)", ErrGGUFExpertNotFound, name)
	}
	id := polymodel.ModelID(name)

	t.mu.Lock()
	entry, indexed := t.index[name]
	if !indexed {
		t.mu.Unlock()
		return expertWeight{}, fmt.Errorf("%w: %s", ErrGGUFExpertNotFound, name)
	}
	if w, live := t.host[id]; live {
		t.pool.Touch(id)
		t.hits++
		t.mu.Unlock()
		w.borrowed = true
		return w, nil
	}
	if r, ok := t.ready[id]; ok {
		delete(t.ready, id)
		t.prefetchHits++
		t.mu.Unlock()
		return r.weight, nil
	}
	if load := t.loading[id]; load != nil {
		t.coalesced++
		load.waiters++
		t.mu.Unlock()
		<-load.done
		w := load.weight
		if load.err == nil {
			w.borrowed = true
		}
		return w, load.err
	}
	load := &expertCheckpointLoad{done: make(chan struct{})}
	if t.loading == nil {
		t.loading = make(map[polymodel.ModelID]*expertCheckpointLoad)
	}
	t.loading[id] = load
	src := t.shards[entry.shard]
	overlay := t.overlays[entry.fused]
	t.mu.Unlock()
	completed := false
	defer func() {
		t.mu.Lock()
		defer t.mu.Unlock()
		if !completed {
			w, err = expertWeight{}, ErrExpertCheckpointLoadAborted
			t.failures, t.lastErr = t.failures+1, err
		}
		load.weight, load.err = w, err
		delete(t.loading, id)
		close(load.done)
	}()
	w, err = t.faultOwned(name, id, entry, src, overlay)
	completed = true
	return w, err
}

const fakExpertPrefetchWorkers = 8

const fakExpertPrefetchJobs = 32

func (t *ExpertCheckpointTier) prefetchDeclined(src *ggufExpertSource, overlay *ExpertSparseOverlay) bool {
	if overlay != nil {
		return true
	}
	if src == nil {
		return true
	}
	return src.PageCacheEnabled()
}

func (t *ExpertCheckpointTier) Prefetch(names []string) int {
	return len(t.startPrefetch(names))
}

func (t *ExpertCheckpointTier) prefetchJoined(names []string) (int, func()) {
	loads := t.startPrefetch(names)
	done := make([]<-chan struct{}, len(loads))
	for i, load := range loads {
		done[i] = load.done
	}
	return len(done), func() {
		for _, settled := range done {
			<-settled
		}
	}
}

func (t *ExpertCheckpointTier) prefetchDemandJoined(names [3]string) (fault func(string) (expertWeight, error), join func()) {
	owned := make(map[string]*expertCheckpointLoad, len(names))
	t.startPrefetchOwned(names[:], owned)
	fault = func(name string) (expertWeight, error) {
		load := owned[name]
		if load == nil {
			return t.fault(name)
		}
		<-load.done
		delete(owned, name)
		w := load.weight
		t.mu.Lock()
		t.prefetchJobs--
		if load.err == nil {
			w.borrowed = true
			t.prefetchHits++
		}
		t.mu.Unlock()
		return w, load.err
	}
	join = func() {
		for name, load := range owned {
			<-load.done
			t.mu.Lock()
			t.prefetchJobs--
			t.mu.Unlock()
			delete(owned, name)
		}
	}
	return fault, join
}

func (t *ExpertCheckpointTier) startPrefetch(names []string) []*expertCheckpointLoad {
	return t.startPrefetchOwned(names, nil)
}

func (t *ExpertCheckpointTier) startPrefetchOwned(names []string, demand map[string]*expertCheckpointLoad) []*expertCheckpointLoad {
	if t == nil || len(names) == 0 {
		return nil
	}
	type job struct {
		name    string
		id      polymodel.ModelID
		entry   expertCheckpointEntry
		src     *ggufExpertSource
		overlay *ExpertSparseOverlay
		load    *expertCheckpointLoad
		off     int64
	}
	t.mu.Lock()
	if demand != nil && t.pool.Budget() != 0 {
		t.mu.Unlock()
		return nil
	}
	if demand == nil {
		t.readyGen++
		for id, r := range t.ready {
			if r.gen+1 < t.readyGen {
				delete(t.ready, id)
				t.prefetchStale++
			}
		}
	}
	remainingJobs := max(0, fakExpertPrefetchJobs-t.prefetchJobs)
	jobs := make([]job, 0, min(len(names), remainingJobs))
	for _, name := range names {
		id := polymodel.ModelID(name)
		entry, indexed := t.index[name]
		if !indexed {
			continue
		}
		if _, live := t.host[id]; live {
			continue
		}
		if _, ok := t.ready[id]; ok {
			continue
		}
		if t.loading[id] != nil {
			continue
		}
		src := t.shards[entry.shard]
		overlay := t.overlays[entry.fused]
		if t.prefetchDeclined(src, overlay) {
			continue
		}
		if demand != nil {
			if _, plainFile := src.r.(*os.File); !plainFile {
				continue
			}
		}
		if budget := t.pool.Budget(); budget > 0 && entry.stride > budget {
			continue
		}
		if t.prefetchJobs+len(jobs) >= fakExpertPrefetchJobs {
			break
		}
		if t.loading == nil {
			t.loading = make(map[polymodel.ModelID]*expertCheckpointLoad)
		}
		load := &expertCheckpointLoad{done: make(chan struct{})}
		if demand != nil {
			load.waiters = 1
			demand[name] = load
		}
		t.loading[id] = load
		var off int64
		if src != nil {
			off, _, _ = src.expertReadSpan(entry.fused, entry.expert)
		}
		jobs = append(jobs, job{name: name, id: id, entry: entry, src: src, overlay: overlay, load: load, off: off})
	}
	sort.SliceStable(jobs, func(i, j int) bool { return jobs[i].off < jobs[j].off })
	gen := t.readyGen
	t.prefetched += len(jobs)
	t.prefetchJobs += len(jobs)
	t.mu.Unlock()

	queue := make(chan job, len(jobs))
	workers := fakExpertPrefetchWorkers
	if workers > len(jobs) {
		workers = len(jobs)
	}
	var drain func()
	drain = func() {
		drained := false
		defer func() {
			if !drained {
				go drain()
			}
		}()
		for j := range queue {
			t.finishPrefetchJobOwned(j.name, j.id, j.entry, j.src, j.overlay, j.load, gen, demand != nil)
		}
		drained = true
	}
	loads := make([]*expertCheckpointLoad, len(jobs))
	for i, j := range jobs {
		loads[i] = j.load
	}
	for w := 0; w < workers; w++ {
		go drain()
	}
	for _, j := range jobs {
		queue <- j
	}
	close(queue)
	return loads
}

func (t *ExpertCheckpointTier) finishPrefetchJobOwned(name string, id polymodel.ModelID, entry expertCheckpointEntry, src *ggufExpertSource, overlay *ExpertSparseOverlay, load *expertCheckpointLoad, gen uint64, demand bool) {
	var (
		w         expertWeight
		err       error
		completed bool
	)
	defer func() {
		if r := recover(); r != nil {
			w, err, completed = expertWeight{}, ErrExpertCheckpointLoadAborted, false
		}
		t.mu.Lock()
		defer t.mu.Unlock()
		if !completed {
			err = ErrExpertCheckpointLoadAborted
			t.failures, t.lastErr = t.failures+1, err
		}
		load.weight, load.err = w, err
		delete(t.loading, id)
		if !demand && t.prefetchJobs > 0 {
			t.prefetchJobs--
		}
		if err == nil && load.waiters == 0 {
			if _, live := t.host[id]; !live {
				if gen+1 < t.readyGen {
					t.prefetchStale++
				} else {
					if t.ready == nil {
						t.ready = make(map[polymodel.ModelID]expertCheckpointReady)
					}
					t.ready[id] = expertCheckpointReady{weight: w, gen: gen}
				}
			}
		}
		close(load.done)
	}()
	w, err = t.faultOwned(name, id, entry, src, overlay)
	completed = true
}

func (t *ExpertCheckpointTier) faultOwned(name string, id polymodel.ModelID, entry expertCheckpointEntry, src *ggufExpertSource, overlay *ExpertSparseOverlay) (expertWeight, error) {

	var raw []byte
	if overlay != nil {
		if have, ok := overlay.row(name); ok {
			t.mu.Lock()
			t.overlayRows++
			t.overlayBytes += int64(len(have))
			t.mu.Unlock()
			w := entry.weight(name, have)
			t.mu.Lock()
			defer t.mu.Unlock()
			return t.admitBounded(id, name, w, int64(len(have)))
		}
	}

	var err error
	var borrowed bool
	var ownedBytes int64
	if t.pool.Budget() == 0 && overlay == nil && !src.PageCacheEnabled() {
		_, borrowed = src.r.(ggufReadOnlyRange)
		raw, err = src.readExpertReadOnly(entry.fused, entry.expert)
	} else {
		raw, borrowed, ownedBytes, err = src.readExpertPageCacheOwned(entry.fused, entry.expert)
	}
	if err != nil {
		t.mu.Lock()
		t.failures, t.lastErr = t.failures+1, err
		t.mu.Unlock()
		return expertWeight{}, err
	}
	if budget := t.pool.Budget(); budget > 0 && int64(len(raw)) <= budget && ownedBytes > int64(len(raw)) {
		compact := make([]byte, len(raw))
		copy(compact, raw)
		raw = compact
	}
	w := entry.weight(name, raw)
	w.borrowed = borrowed

	t.mu.Lock()
	defer t.mu.Unlock()
	t.reads++
	t.bytesRead += int64(len(raw))
	return t.admitBounded(id, name, w, int64(len(raw)))
}

type ExpertCheckpointStats struct {
	Enabled       bool  `json:"enabled"`
	Tensors       int   `json:"tensors"`
	Reads         int   `json:"reads"`
	BytesRead     int64 `json:"bytes_read"`
	Hits          int   `json:"hits"`
	Coalesced     int   `json:"coalesced"`
	Prefetched    int   `json:"prefetched"`
	PrefetchHits  int   `json:"prefetch_hits"`
	PrefetchStale int   `json:"prefetch_stale"`

	Readahead ExpertCheckpointReadaheadStats `json:"readahead"`
	PageCache ExpertCheckpointPageCacheStats `json:"page_cache"`

	Evictions        int    `json:"evictions"`
	OverlayRows      int    `json:"overlay_rows"`
	OverlayBytesRead int64  `json:"overlay_bytes_read"`
	OverlayTensors   int    `json:"overlay_tensors"`
	OverlayPresent   int    `json:"overlay_present"`
	BudgetBytes      int64  `json:"budget_bytes"`
	ResidentBytes    int64  `json:"resident_bytes"`
	PeakBytes        int64  `json:"peak_bytes"`
	ResidentCount    int    `json:"resident_count"`
	Failures         int    `json:"failures"`
	LastError        string `json:"last_error,omitempty"`
}

type ExpertCheckpointPageCacheStats struct {
	ExpertPageCacheStats
	Accounting    string `json:"accounting"`
	Sources       int    `json:"sources"`
	MappedSources int    `json:"mapped_sources"`
}

func (t *ExpertCheckpointTier) Stats() ExpertCheckpointStats {
	if t == nil {
		return ExpertCheckpointStats{}
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	st := ExpertCheckpointStats{
		Enabled:       true,
		Tensors:       len(t.index),
		Reads:         t.reads,
		BytesRead:     t.bytesRead,
		Hits:          t.hits,
		Coalesced:     t.coalesced,
		Prefetched:    t.prefetched,
		PrefetchHits:  t.prefetchHits,
		PrefetchStale: t.prefetchStale,
		Readahead:     t.readahead,
		PageCache: ExpertCheckpointPageCacheStats{
			Accounting: "modeled_source_io",
			Sources:    len(t.shards),
		},
		Evictions:     t.evictions,
		BudgetBytes:   t.pool.Budget(),
		ResidentBytes: t.pool.Used(),
		PeakBytes:     t.peak,
		ResidentCount: len(t.host),
		Failures:      t.failures,

		OverlayRows:      t.overlayRows,
		OverlayBytesRead: t.overlayBytes,
		OverlayTensors:   len(t.overlays),
	}
	for _, o := range t.overlays {
		st.OverlayPresent += o.PresentRows()
	}
	for _, src := range t.shards {
		pc, mapped := src.pageCacheSession()
		if mapped {
			st.PageCache.Enabled = true
			st.PageCache.MappedSources++
		}
		st.PageCache.ExpertsRead += pc.ExpertsRead
		st.PageCache.BytesFromDevice += pc.BytesFromDevice
		st.PageCache.BytesFromMapping += pc.BytesFromMapping
		st.PageCache.WarmHits += pc.WarmHits
		st.PageCache.FillPins += pc.FillPins
		st.PageCache.AdvantageBytes += pc.AdvantageBytes
	}
	if t.lastErr != nil {
		st.LastError = t.lastErr.Error()
	}
	return st
}

func (m *Model) SetExpertCheckpoint(t *ExpertCheckpointTier) {
	if m == nil {
		return
	}
	m.expertCheckpoint = t
}

func (m *Model) ExpertCheckpointStats() ExpertCheckpointStats {
	if m == nil {
		return ExpertCheckpointStats{}
	}
	return m.expertCheckpoint.Stats()
}

type ExpertWarmResult struct {
	Reason        ExpertWarmReason
	Selected      int
	Retained      int
	RetainedBytes int64
	Skipped       int
	Reads         int
	ReadBytes     int64
	Evicted       int
	Failed        int
}

func (r ExpertWarmResult) Warmed() bool { return r.Retained > 0 && r.RetainedBytes > 0 }

func (m *Model) WarmExpertProfile(profile ExpertWarmProfile, identity ExpertWarmProfileIdentity, budgetBytes int64) ExpertWarmResult {
	if m == nil || m.expertCheckpoint == nil {
		return ExpertWarmResult{Reason: ExpertWarmReasonNoIndexedExpert}
	}
	t := m.expertCheckpoint

	plan := t.ExpertWarmPlanFor(profile, identity, budgetBytes)
	res := ExpertWarmResult{
		Reason:   plan.Reason,
		Selected: len(plan.Selected),
		Skipped:  plan.Skipped,
	}
	if plan.Empty() {
		return res
	}

	before := t.Stats()
	remaining := budgetBytes
	for _, sel := range plan.Selected {
		if sel.Bytes <= 0 || sel.Bytes > remaining {
			res.Skipped++
			continue
		}
		if !t.warmFits(sel.Bytes) {
			res.Skipped++
			continue
		}
		if _, err := t.fault(sel.Name); err != nil {
			res.Failed++
			continue
		}
		res.Retained++
		res.RetainedBytes += sel.Bytes
		remaining -= sel.Bytes
	}

	after := t.Stats()
	res.Reads = after.Reads - before.Reads
	res.ReadBytes = after.BytesRead - before.BytesRead
	res.Evicted = after.Evictions - before.Evictions
	if res.Retained == 0 {
		if res.Reason == ExpertWarmReasonPlanned {
			res.Reason = ExpertWarmReasonNoFit
		}
		return res
	}
	res.Reason = ExpertWarmReasonPlanned
	return res
}

func (t *ExpertCheckpointTier) warmFits(slabBytes int64) bool {
	if t == nil || t.pool == nil || slabBytes <= 0 {
		return false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	budget := t.pool.Budget()
	if budget <= 0 {
		return false
	}
	return t.pool.Used()+slabBytes <= budget
}
