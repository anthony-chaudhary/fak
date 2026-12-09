package v41offload

import (
	"context"
	"fmt"
	"io"
	"os"
	"sync"
)

type PrefetchLoadFunc func(ctx context.Context, key ExpertKey) error

type PrefetchConfig struct {
	QueueDepth int
	Workers    int
	L1         *L1LRU
	L2         *L2Cache
	L3         *L3NVMeStreamer
	Loader     PrefetchLoadFunc
}

type PrefetchStats struct {
	Submitted uint64
	Completed uint64
	Deduped   uint64
	Dropped   uint64
	Canceled  uint64
	Errors    uint64
	InFlight  int
	Queued    int
}

type prefetchTask struct {
	key ExpertKey
	gen uint64
}

type LookaheadPrefetcher struct {
	cfg PrefetchConfig

	mu          sync.Mutex
	cond        *sync.Cond
	queue       []prefetchTask
	qHead       int
	qCount      int
	qCap        int
	active      expertIndex
	layerGen    map[int32]uint64
	layerActive map[int32]int
	closed      bool

	submitted uint64
	completed uint64
	deduped   uint64
	dropped   uint64
	canceled  uint64
	errors    uint64
	inFlight  int

	rootCtx    context.Context
	rootCancel context.CancelFunc
	wg         sync.WaitGroup
}

func NewLookaheadPrefetcher(cfg PrefetchConfig) (*LookaheadPrefetcher, error) {
	if cfg.Loader == nil && (cfg.L2 == nil || cfg.L3 == nil) {
		return nil, fmt.Errorf("%w: need Loader or L2+L3", ErrInvalidConfig)
	}
	qCap := cfg.QueueDepth
	if qCap <= 0 {
		qCap = 32
	}
	workers := cfg.Workers
	if workers <= 0 {
		workers = 4
	}
	ctx, cancel := context.WithCancel(context.Background())
	p := &LookaheadPrefetcher{
		cfg:         cfg,
		queue:       make([]prefetchTask, qCap),
		qCap:        qCap,
		active:      newExpertIndex(qCap + workers),
		layerGen:    make(map[int32]uint64),
		layerActive: make(map[int32]int),
		rootCtx:     ctx,
		rootCancel:  cancel,
	}
	p.cond = sync.NewCond(&p.mu)
	p.wg.Add(workers)
	for i := 0; i < workers; i++ {
		go p.worker()
	}
	return p, nil
}

func (p *LookaheadPrefetcher) Enqueue(layer int32, expertIDs []int32) (queued, deduped, dropped int) {
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return 0, 0, len(expertIDs)
	}
	gen := p.layerGen[layer]
	for i := 0; i < len(expertIDs); i++ {
		key := ExpertKey{Layer: layer, ExpertID: expertIDs[i]}
		if p.cfg.L1 != nil {
			if _, ok := p.cfg.L1.Contains(key); ok {
				p.deduped++
				deduped++
				continue
			}
		}
		if p.cfg.L2 != nil {
			if _, ok := p.cfg.L2.Contains(key); ok {
				p.deduped++
				deduped++
				continue
			}
		}
		if p.active.get(key) != -1 {
			p.deduped++
			deduped++
			continue
		}
		if p.qCount >= p.qCap {
			p.dropped++
			dropped++
			continue
		}
		tail := (p.qHead + p.qCount) % p.qCap
		p.queue[tail] = prefetchTask{key: key, gen: gen}
		p.qCount++
		p.active.set(key, 1)
		p.layerActive[layer]++
		p.submitted++
		queued++
	}
	if queued > 0 {
		p.cond.Broadcast()
	}
	p.mu.Unlock()
	return queued, deduped, dropped
}

func (p *LookaheadPrefetcher) CancelLayer(layer int32) {
	p.mu.Lock()
	p.layerGen[layer]++
	newGen := p.layerGen[layer]
	kept := 0
	for i := 0; i < p.qCount; i++ {
		idx := (p.qHead + i) % p.qCap
		t := p.queue[idx]
		if t.key.Layer == layer && t.gen < newGen {
			p.active.delete(t.key)
			p.layerActive[layer]--
			p.canceled++
			continue
		}
		dst := (p.qHead + kept) % p.qCap
		p.queue[dst] = t
		kept++
	}
	p.qCount = kept
	p.cond.Broadcast()
	p.mu.Unlock()
}

func (p *LookaheadPrefetcher) CancelAll() {
	p.mu.Lock()
	for i := 0; i < p.qCount; i++ {
		idx := (p.qHead + i) % p.qCap
		t := p.queue[idx]
		p.active.delete(t.key)
		p.layerActive[t.key.Layer]--
		p.canceled++
	}
	p.qHead = 0
	p.qCount = 0
	for layer := range p.layerGen {
		p.layerGen[layer]++
	}
	p.cond.Broadcast()
	p.mu.Unlock()
}

func (p *LookaheadPrefetcher) WaitLayer(ctx context.Context, layer int32) error {
	done := make(chan struct{})
	go func() {
		select {
		case <-ctx.Done():
			p.mu.Lock()
			p.cond.Broadcast()
			p.mu.Unlock()
		case <-done:
		}
	}()
	defer close(done)

	p.mu.Lock()
	for p.layerActive[layer] > 0 && !p.closed && ctx.Err() == nil {
		p.cond.Wait()
	}
	err := ctx.Err()
	p.mu.Unlock()
	return err
}

func (p *LookaheadPrefetcher) worker() {
	defer p.wg.Done()
	for {
		p.mu.Lock()
		for p.qCount == 0 && !p.closed {
			p.cond.Wait()
		}
		if p.closed && p.qCount == 0 {
			p.mu.Unlock()
			return
		}
		task := p.queue[p.qHead]
		p.qHead = (p.qHead + 1) % p.qCap
		p.qCount--
		if task.gen < p.layerGen[task.key.Layer] {
			p.active.delete(task.key)
			p.layerActive[task.key.Layer]--
			p.canceled++
			p.cond.Broadcast()
			p.mu.Unlock()
			continue
		}
		p.inFlight++
		p.mu.Unlock()

		var err error
		if p.cfg.Loader != nil {
			err = p.cfg.Loader(p.rootCtx, task.key)
		} else {
			_, _, err = p.cfg.L3.ReadExpertIntoL2(p.rootCtx, p.cfg.L2, task.key)
		}

		p.mu.Lock()
		p.inFlight--
		p.active.delete(task.key)
		p.layerActive[task.key.Layer]--
		if err != nil {
			p.errors++
		} else {
			p.completed++
		}
		p.cond.Broadcast()
		p.mu.Unlock()
	}
}

func (p *LookaheadPrefetcher) Stats() PrefetchStats {
	p.mu.Lock()
	st := PrefetchStats{
		Submitted: p.submitted,
		Completed: p.completed,
		Deduped:   p.deduped,
		Dropped:   p.dropped,
		Canceled:  p.canceled,
		Errors:    p.errors,
		InFlight:  p.inFlight,
		Queued:    p.qCount,
	}
	p.mu.Unlock()
	return st
}

func (p *LookaheadPrefetcher) Close() error {
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return nil
	}
	p.closed = true
	p.rootCancel()
	for i := 0; i < p.qCount; i++ {
		idx := (p.qHead + i) % p.qCap
		t := p.queue[idx]
		p.active.delete(t.key)
		p.layerActive[t.key.Layer]--
		p.canceled++
	}
	p.qCount = 0
	p.cond.Broadcast()
	p.mu.Unlock()
	p.wg.Wait()
	return nil
}

type EngramKey struct {
	TableID   uint16
	NgramHash uint64
}

func hashEngramKey(k EngramKey) uint32 {
	x := k.NgramHash ^ (uint64(k.TableID) * 0x9e3779b97f4a7c15)
	x ^= x >> 33
	x *= 0xff51afd7ed558ccd
	x ^= x >> 33
	x *= 0xc4ceb9fe1a85ec53
	x ^= x >> 33
	return uint32(x)
}

type engramIndexEntry struct {
	key  EngramKey
	slot int32
}

type engramIndex struct {
	entries []engramIndexEntry
	mask    uint32
}

func newEngramIndex(capacity int) engramIndex {
	sz := nextPow2(capacity * 2)
	if sz < 8 {
		sz = 8
	}
	entries := make([]engramIndexEntry, sz)
	for i := range entries {
		entries[i].slot = -1
	}
	return engramIndex{entries: entries, mask: uint32(sz - 1)}
}

func (idx *engramIndex) get(k EngramKey) int32 {
	pos := hashEngramKey(k) & idx.mask
	for {
		e := idx.entries[pos]
		if e.slot == -1 {
			return -1
		}
		if e.key == k {
			return e.slot
		}
		pos = (pos + 1) & idx.mask
	}
}

func (idx *engramIndex) set(k EngramKey, slot int32) {
	pos := hashEngramKey(k) & idx.mask
	for {
		e := &idx.entries[pos]
		if e.slot == -1 || e.key == k {
			e.key = k
			e.slot = slot
			return
		}
		pos = (pos + 1) & idx.mask
	}
}

func (idx *engramIndex) delete(k EngramKey) {
	pos := hashEngramKey(k) & idx.mask
	for {
		e := idx.entries[pos]
		if e.slot == -1 {
			return
		}
		if e.key == k {
			break
		}
		pos = (pos + 1) & idx.mask
	}
	i := pos
	idx.entries[i].slot = -1
	j := (i + 1) & idx.mask
	for idx.entries[j].slot != -1 {
		ideal := hashEngramKey(idx.entries[j].key) & idx.mask
		if ((j - ideal) & idx.mask) >= ((j - i) & idx.mask) {
			idx.entries[i] = idx.entries[j]
			idx.entries[j].slot = -1
			i = j
		}
		j = (j + 1) & idx.mask
	}
}

type EngramCacheConfig struct {
	BudgetBytes     int64
	MaxBytes        int64
	EntryBytes      int64
	ShardIdx        uint16
	ShardPath       string
	RequireDirectIO bool
	AllowFallback   bool
}

type EngramStats struct {
	Capacity    int
	Resident    int
	Hits        uint64
	Misses      uint64
	Evictions   uint64
	NVMeReads   uint64
	ArenaBytes  int64
	MaxBytes    int64
	StrideBytes int64
	EntryBytes  int64
	ShardIdx    uint16
}

type engramNode struct {
	key      EngramKey
	prev     int32
	next     int32
	resident bool
}

type EngramNVMeCache struct {
	mu           sync.Mutex
	rawArena     []byte
	arena        []byte
	nodes        []engramNode
	index        engramIndex
	head         int32
	tail         int32
	freeHead     int32
	capacity     int
	resident     int
	entryBytes   int64
	strideBytes  int64
	maxBytes     int64
	shardIdx     uint16
	shardFile    *os.File
	requireAlign bool
	hits         uint64
	misses       uint64
	evictions    uint64
	nvmeReads    uint64
}

func NewEngramNVMeCache(cfg EngramCacheConfig) (*EngramNVMeCache, error) {
	if cfg.EntryBytes <= 0 {
		return nil, fmt.Errorf("%w: entryBytes=%d", ErrInvalidConfig, cfg.EntryBytes)
	}
	maxCap := cfg.MaxBytes
	if maxCap <= 0 {
		maxCap = DefaultEngramCacheBytes
	}
	if maxCap > DefaultEngramCacheBytes {
		return nil, fmt.Errorf("%w: maxBytes=%d > hard cap=%d", ErrEngramCapExceeded, maxCap, DefaultEngramCacheBytes)
	}
	budget := cfg.BudgetBytes
	if budget <= 0 {
		budget = maxCap
	}
	if budget > maxCap {
		return nil, fmt.Errorf("%w: budget=%d > max=%d", ErrEngramCapExceeded, budget, maxCap)
	}
	stride := alignUp(cfg.EntryBytes, DirectIOAlign)
	slots := int(budget / stride)
	if slots <= 0 {
		return nil, fmt.Errorf("%w: budget=%d < aligned stride=%d", ErrInvalidConfig, budget, stride)
	}
	arenaBytes := int64(slots) * stride
	if arenaBytes > maxCap {
		return nil, fmt.Errorf("%w: arena=%d > max=%d", ErrEngramCapExceeded, arenaBytes, maxCap)
	}

	var shardFile *os.File
	if cfg.ShardPath != "" {
		f, _, err := openShardFile(cfg.ShardPath, cfg.RequireDirectIO, cfg.AllowFallback)
		if err != nil {
			return nil, err
		}
		shardFile = f
	}

	shardIdx := cfg.ShardIdx
	if shardIdx == 0 {
		shardIdx = DefaultEngramShardIdx
	}

	raw, aligned := allocAlignedBytes(arenaBytes, DirectIOAlign)
	nodes := make([]engramNode, slots)
	for i := 0; i < slots; i++ {
		next := int32(i + 1)
		if i == slots-1 {
			next = -1
		}
		nodes[i] = engramNode{prev: -1, next: next}
	}

	return &EngramNVMeCache{
		rawArena:     raw,
		arena:        aligned,
		nodes:        nodes,
		index:        newEngramIndex(slots),
		head:         -1,
		tail:         -1,
		freeHead:     0,
		capacity:     slots,
		entryBytes:   cfg.EntryBytes,
		strideBytes:  stride,
		maxBytes:     maxCap,
		shardIdx:     shardIdx,
		shardFile:    shardFile,
		requireAlign: cfg.RequireDirectIO,
	}, nil
}

func (e *EngramNVMeCache) unlink(id int32) {
	n := &e.nodes[id]
	if n.prev != -1 {
		e.nodes[n.prev].next = n.next
	} else {
		e.head = n.next
	}
	if n.next != -1 {
		e.nodes[n.next].prev = n.prev
	} else {
		e.tail = n.prev
	}
	n.prev = -1
	n.next = -1
}

func (e *EngramNVMeCache) pushFront(id int32) {
	n := &e.nodes[id]
	n.prev = -1
	n.next = e.head
	if e.head != -1 {
		e.nodes[e.head].prev = id
	} else {
		e.tail = id
	}
	e.head = id
}

func (e *EngramNVMeCache) moveToFront(id int32) {
	if e.head == id {
		return
	}
	e.unlink(id)
	e.pushFront(id)
}

func (e *EngramNVMeCache) slabFull(id int32) []byte {
	off := int(id) * int(e.strideBytes)
	end := off + int(e.strideBytes)
	return e.arena[off:end:end]
}

func (e *EngramNVMeCache) slabPayload(id int32) []byte {
	off := int(id) * int(e.strideBytes)
	end := off + int(e.entryBytes)
	return e.arena[off:end:end]
}

func (e *EngramNVMeCache) Lookup(key EngramKey) ([]byte, bool) {
	e.mu.Lock()
	id := e.index.get(key)
	if id == -1 {
		e.misses++
		e.mu.Unlock()
		return nil, false
	}
	e.hits++
	e.moveToFront(id)
	buf := e.slabPayload(id)
	e.mu.Unlock()
	return buf, true
}

func (e *EngramNVMeCache) allocateSlotLocked(key EngramKey) (id int32, evicted EngramKey, didEvict bool, hit bool) {
	if existing := e.index.get(key); existing != -1 {
		e.moveToFront(existing)
		return existing, EngramKey{}, false, true
	}
	if e.freeHead != -1 {
		id = e.freeHead
		e.freeHead = e.nodes[id].next
		e.nodes[id].next = -1
		e.nodes[id].prev = -1
		e.resident++
	} else {
		id = e.tail
		evicted = e.nodes[id].key
		didEvict = true
		e.index.delete(evicted)
		e.unlink(id)
		e.evictions++
	}
	e.nodes[id].key = key
	e.nodes[id].resident = true
	e.index.set(key, id)
	e.pushFront(id)
	return id, evicted, didEvict, false
}

func (e *EngramNVMeCache) Put(key EngramKey, src []byte) (evicted EngramKey, didEvict bool, err error) {
	if int64(len(src)) > e.strideBytes {
		return EngramKey{}, false, ErrPayloadTooLarge
	}
	e.mu.Lock()
	id, ev, didEv, _ := e.allocateSlotLocked(key)
	copy(e.slabFull(id), src)
	e.mu.Unlock()
	return ev, didEv, nil
}

func (e *EngramNVMeCache) FetchOrLoad(ctx context.Context, key EngramKey, fileOffset int64) ([]byte, bool, error) {
	if err := ctx.Err(); err != nil {
		return nil, false, err
	}
	if buf, ok := e.Lookup(key); ok {
		return buf, true, nil
	}
	if e.shardFile == nil {
		return nil, false, ErrShardOutOfRange
	}

	e.mu.Lock()
	id, _, _, hit := e.allocateSlotLocked(key)
	if hit {
		buf := e.slabPayload(id)
		e.mu.Unlock()
		return buf, true, nil
	}
	full := e.slabFull(id)
	readLen := e.entryBytes
	if e.requireAlign {
		readLen = e.strideBytes
		if err := ValidateDirectIO(full, fileOffset, readLen); err != nil {
			e.index.delete(key)
			e.unlink(id)
			e.nodes[id].resident = false
			e.nodes[id].next = e.freeHead
			e.freeHead = id
			e.resident--
			e.mu.Unlock()
			return nil, false, err
		}
	}
	target := full[:readLen]
	total := 0
	for total < len(target) {
		n, err := e.shardFile.ReadAt(target[total:], fileOffset+int64(total))
		total += n
		if err != nil {
			if err == io.EOF && total == len(target) {
				break
			}
			e.index.delete(key)
			e.unlink(id)
			e.nodes[id].resident = false
			e.nodes[id].next = e.freeHead
			e.freeHead = id
			e.resident--
			e.mu.Unlock()
			return nil, false, err
		}
	}
	e.nvmeReads++
	buf := e.slabPayload(id)
	e.mu.Unlock()
	return buf, false, nil
}

func (e *EngramNVMeCache) Stats() EngramStats {
	e.mu.Lock()
	st := EngramStats{
		Capacity:    e.capacity,
		Resident:    e.resident,
		Hits:        e.hits,
		Misses:      e.misses,
		Evictions:   e.evictions,
		NVMeReads:   e.nvmeReads,
		ArenaBytes:  int64(len(e.arena)),
		MaxBytes:    e.maxBytes,
		StrideBytes: e.strideBytes,
		EntryBytes:  e.entryBytes,
		ShardIdx:    e.shardIdx,
	}
	e.mu.Unlock()
	return st
}

func (e *EngramNVMeCache) Close() error {
	e.mu.Lock()
	f := e.shardFile
	e.shardFile = nil
	e.mu.Unlock()
	if f != nil {
		return f.Close()
	}
	return nil
}

type SpecExpertGroup struct {
	ExpertID   int32
	TokenMask  uint64
	TokenCount int32
}

type SpecVerifyPlan struct {
	Layer              int32
	NumTokens          int
	TotalSelections    int
	UniqueExperts      []SpecExpertGroup
	UniqueExpertIDs    []int32
	DeduplicationRatio float64
}

func NewSpecVerifyPlan(maxUnique int) *SpecVerifyPlan {
	if maxUnique < 16 {
		maxUnique = 16
	}
	return &SpecVerifyPlan{
		UniqueExperts:   make([]SpecExpertGroup, 0, maxUnique),
		UniqueExpertIDs: make([]int32, 0, maxUnique),
	}
}

func (p *SpecVerifyPlan) Reset(layer int32, numTokens int) {
	p.Layer = layer
	p.NumTokens = numTokens
	p.TotalSelections = 0
	p.UniqueExperts = p.UniqueExperts[:0]
	p.UniqueExpertIDs = p.UniqueExpertIDs[:0]
	p.DeduplicationRatio = 0
}

func BuildSpecVerifyPlanInto(plan *SpecVerifyPlan, layer int32, numTokens, topK int, flatExpertIDs []int32) error {
	if numTokens <= 0 || topK <= 0 || len(flatExpertIDs) < numTokens*topK {
		return fmt.Errorf("%w: numTokens=%d topK=%d len=%d", ErrInvalidConfig, numTokens, topK, len(flatExpertIDs))
	}
	plan.Reset(layer, numTokens)
	plan.TotalSelections = numTokens * topK

	for tok := 0; tok < numTokens; tok++ {
		var bit uint64
		if tok < 64 {
			bit = uint64(1) << uint(tok)
		}
		base := tok * topK
		for k := 0; k < topK; k++ {
			eid := flatExpertIDs[base+k]
			found := -1
			for u := 0; u < len(plan.UniqueExperts); u++ {
				if plan.UniqueExperts[u].ExpertID == eid {
					found = u
					break
				}
			}
			if found >= 0 {
				if bit != 0 {
					if (plan.UniqueExperts[found].TokenMask & bit) == 0 {
						plan.UniqueExperts[found].TokenMask |= bit
						plan.UniqueExperts[found].TokenCount++
					}
				} else {
					plan.UniqueExperts[found].TokenCount++
				}
			} else {
				plan.UniqueExperts = append(plan.UniqueExperts, SpecExpertGroup{
					ExpertID:   eid,
					TokenMask:  bit,
					TokenCount: 1,
				})
				plan.UniqueExpertIDs = append(plan.UniqueExpertIDs, eid)
			}
		}
	}
	if plan.TotalSelections > 0 {
		plan.DeduplicationRatio = 1.0 - float64(len(plan.UniqueExperts))/float64(plan.TotalSelections)
	}
	return nil
}

func BuildSpecVerifyPlan(layer int32, tokenExperts [][]int32) (*SpecVerifyPlan, error) {
	if len(tokenExperts) == 0 || len(tokenExperts[0]) == 0 {
		return nil, fmt.Errorf("%w: empty tokenExperts", ErrInvalidConfig)
	}
	topK := len(tokenExperts[0])
	flat := make([]int32, 0, len(tokenExperts)*topK)
	for i := range tokenExperts {
		if len(tokenExperts[i]) != topK {
			return nil, fmt.Errorf("%w: jagged tokenExperts at %d", ErrInvalidConfig, i)
		}
		flat = append(flat, tokenExperts[i]...)
	}
	plan := NewSpecVerifyPlan(len(flat))
	if err := BuildSpecVerifyPlanInto(plan, layer, len(tokenExperts), topK, flat); err != nil {
		return nil, err
	}
	return plan, nil
}

func (p *SpecVerifyPlan) PartitionWith(planner *SplitPlanner, out *SplitPlan) {
	planner.PlanInto(out, p.Layer, p.UniqueExpertIDs)
}
