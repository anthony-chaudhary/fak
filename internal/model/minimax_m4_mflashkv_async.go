package model

import (
	"container/list"
	"fmt"
	"math"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/eviction"
)

type KVBlockPacker interface {
	Pack(kv []float32, blockTokens, headDim int) (packed []byte, scale float32)
	Unpack(packed []byte, scale float32) []float32
}

type AsyncKVBlockStore interface {
	Prefetch(layer int, blockIDs []int) error
	GetBlock(layer, blockID int) ([]byte, error)
	EvictHot(layer, blockID int)
	Close() error
}

type AsyncKVPacker interface {
	KVBlockPacker
	PrefetchAsync(layer int, blockIDs []int)
	WaitAndGetBlock(layer, blockID int) ([]byte, error)
	HotLen() int
	Stats() AsyncMFlashKVStats
	Close() error
}

type FP8E4M3KVPacker struct{}

func (FP8E4M3KVPacker) Pack(kv []float32, blockTokens, headDim int) ([]byte, float32) {
	return PackFP8KVBlock(kv, blockTokens, headDim)
}

func (FP8E4M3KVPacker) Unpack(packed []byte, scale float32) []float32 {
	return UnpackFP8KVBlock(packed, scale)
}

func PackFP8KVBlock(kv []float32, blockTokens, headDim int) ([]byte, float32) {
	n := blockTokens * headDim
	if blockTokens <= 0 || headDim <= 0 || len(kv) < n {
		return nil, 0
	}
	var maxAbs float64
	for _, v := range kv[:n] {
		if a := math.Abs(float64(v)); !math.IsNaN(a) && a > maxAbs {
			maxAbs = a
		}
	}
	scale := float32(1.0)
	if maxAbs > 0 {
		scale = float32(maxAbs / 448.0)
	}
	invScale := 1.0 / scale
	packed := make([]byte, n)
	for i, v := range kv[:n] {
		packed[i] = encodeE4M3FN(v * invScale)
	}
	return packed, scale
}

func UnpackFP8KVBlock(packed []byte, scale float32) []float32 {
	out := make([]float32, len(packed))
	for i, b := range packed {
		out[i] = fp8E4M3Lookup(b) * scale
	}
	return out
}

func PackMSA2FP8Block(kv []float32, blockTokens, headDim int) ([]byte, float32) {
	return PackFP8KVBlock(kv, blockTokens, headDim)
}

func UnpackMSA2FP8Block(packed []byte, scale float32) []float32 {
	return UnpackFP8KVBlock(packed, scale)
}

func encodeE4M3FN(v float32) byte {
	bits := math.Float32bits(v)
	sign := byte((bits >> 24) & 0x80)
	absBits := bits & 0x7fffffff
	if absBits > 0x7f800000 {
		return sign | 0x7f
	}
	if absBits >= 0x43e00000 {
		return sign | 0x7e
	}
	if absBits == 0 {
		return sign
	}
	exp := int((absBits>>23)&0xff) - 127 + 7
	if exp <= 0 {
		m := int(math.RoundToEven(math.Abs(float64(v)) * 512.0))
		if m >= 8 {
			return sign | 0x08
		}
		return sign | byte(m)
	}
	m := int((absBits >> 20) & 0x7)
	rem := absBits & 0xfffff
	if rem > 0x80000 || (rem == 0x80000 && (m&1) != 0) {
		m++
		if m == 8 {
			m = 0
			exp++
		}
	}
	if exp > 15 || (exp == 15 && m > 6) {
		return sign | 0x7e
	}
	return sign | byte((exp<<3)|m)
}

type AsyncMFlashKVStats struct {
	Prefetched uint64
	WaitHits   uint64
	WaitMisses uint64
	Evictions  uint64
}

type asyncLRUEntry struct {
	key  uint64
	data []byte
	elem *list.Element
}

type asyncInflight struct {
	done chan struct{}
	data []byte
	err  error
}

type asyncPrefetchReq struct {
	layer   int
	blockID int
	key     uint64
	inf     *asyncInflight
}

type AsyncMFlashKV struct {
	FP8E4M3KVPacker
	store        AsyncKVBlockStore
	maxHotBlocks int

	mu       sync.Mutex
	lru      *list.List
	policy   *eviction.S3FIFOPolicy
	hot      map[uint64]*asyncLRUEntry
	inflight map[uint64]*asyncInflight
	queue    []asyncPrefetchReq
	notify   chan struct{}
	closed   bool
	stats    AsyncMFlashKVStats
	wg       sync.WaitGroup
}

func NewAsyncKVPrefetcher(store AsyncKVBlockStore, maxHotBlocks int) (*AsyncMFlashKV, error) {
	return newAsyncKVPrefetcher(store, maxHotBlocks, false)
}

func NewScanResistantAsyncKVPrefetcher(store AsyncKVBlockStore, maxHotBlocks int) (*AsyncMFlashKV, error) {
	return newAsyncKVPrefetcher(store, maxHotBlocks, true)
}

func newAsyncKVPrefetcher(store AsyncKVBlockStore, maxHotBlocks int, scanResistant bool) (*AsyncMFlashKV, error) {
	if store == nil {
		return nil, fmt.Errorf("async mflashkv: nil store")
	}
	if maxHotBlocks <= 0 {
		return nil, fmt.Errorf("async mflashkv: invalid maxHotBlocks=%d", maxHotBlocks)
	}
	a := &AsyncMFlashKV{
		store:        store,
		maxHotBlocks: maxHotBlocks,
		lru:          list.New(),
		hot:          make(map[uint64]*asyncLRUEntry, maxHotBlocks),
		inflight:     make(map[uint64]*asyncInflight),
		notify:       make(chan struct{}, 1),
	}
	if scanResistant {
		a.policy, _ = eviction.NewDeterministicS3FIFOPolicy(uint64(maxHotBlocks), false)
	}
	a.wg.Add(1)
	go a.worker()
	return a, nil
}

func NewAsyncMFlashKV(store *MFlashKVStore, maxHotBlocks int) (*AsyncMFlashKV, error) {
	if store == nil {
		return nil, fmt.Errorf("async mflashkv: nil store")
	}
	return NewAsyncKVPrefetcher(store, maxHotBlocks)
}

func (a *AsyncMFlashKV) worker() {
	defer a.wg.Done()
	for {
		a.mu.Lock()
		for len(a.queue) == 0 && !a.closed {
			a.mu.Unlock()
			<-a.notify
			a.mu.Lock()
		}
		if len(a.queue) == 0 && a.closed {
			a.mu.Unlock()
			return
		}
		req := a.queue[0]
		a.queue[0] = asyncPrefetchReq{}
		a.queue = a.queue[1:]
		if len(a.queue) == 0 {
			a.queue = a.queue[:0]
		}
		a.mu.Unlock()

		var data []byte
		err := a.store.Prefetch(req.layer, []int{req.blockID})
		if err == nil {
			data, err = a.store.GetBlock(req.layer, req.blockID)
			a.store.EvictHot(req.layer, req.blockID)
		}

		a.mu.Lock()
		if err == nil {
			a.insertHotLocked(req.key, data)
			a.stats.Prefetched++
		}
		req.inf.data = data
		req.inf.err = err
		delete(a.inflight, req.key)
		close(req.inf.done)
		a.mu.Unlock()
	}
}

func (a *AsyncMFlashKV) insertHotLocked(key uint64, data []byte) {
	if ent, ok := a.hot[key]; ok {
		ent.data = data
		a.touchHotLocked(ent)
		return
	}
	ent := &asyncLRUEntry{key: key, data: data}
	a.hot[key] = ent
	if a.policy != nil {
		for _, victim := range a.policy.Add(key, 1) {
			if _, ok := a.hot[victim]; ok {
				delete(a.hot, victim)
				a.stats.Evictions++
			}
		}
		return
	}
	ent.elem = a.lru.PushFront(ent)
	for a.lru.Len() > a.maxHotBlocks {
		back := a.lru.Back()
		if back == nil {
			break
		}
		a.lru.Remove(back)
		delete(a.hot, back.Value.(*asyncLRUEntry).key)
		a.stats.Evictions++
	}
}

func (a *AsyncMFlashKV) touchHotLocked(ent *asyncLRUEntry) {
	if a.policy != nil {
		a.policy.Access(ent.key)
		return
	}
	a.lru.MoveToFront(ent.elem)
}

func (a *AsyncMFlashKV) PrefetchAsync(layer int, blockIDs []int) {
	a.mu.Lock()
	if a.closed {
		a.mu.Unlock()
		return
	}
	enqueued := false
	for _, bid := range blockIDs {
		k := mflashKey(layer, bid)
		if _, ok := a.hot[k]; ok {
			continue
		}
		if _, ok := a.inflight[k]; ok {
			continue
		}
		inf := &asyncInflight{done: make(chan struct{})}
		a.inflight[k] = inf
		a.queue = append(a.queue, asyncPrefetchReq{
			layer:   layer,
			blockID: bid,
			key:     k,
			inf:     inf,
		})
		enqueued = true
	}
	a.mu.Unlock()
	if enqueued {
		select {
		case a.notify <- struct{}{}:
		default:
		}
	}
}

func (a *AsyncMFlashKV) WaitAndGetBlock(layer, blockID int) ([]byte, error) {
	k := mflashKey(layer, blockID)
	a.mu.Lock()
	if ent, ok := a.hot[k]; ok {
		a.touchHotLocked(ent)
		a.stats.WaitHits++
		data := ent.data
		a.mu.Unlock()
		return data, nil
	}
	if inf, ok := a.inflight[k]; ok {
		a.mu.Unlock()
		<-inf.done
		if inf.err != nil {
			return nil, inf.err
		}
		a.mu.Lock()
		a.stats.WaitHits++
		if ent, ok := a.hot[k]; ok {
			a.touchHotLocked(ent)
			data := ent.data
			a.mu.Unlock()
			return data, nil
		}
		a.insertHotLocked(k, inf.data)
		a.mu.Unlock()
		return inf.data, nil
	}
	a.stats.WaitMisses++
	a.mu.Unlock()

	data, err := a.store.GetBlock(layer, blockID)
	if err != nil {
		return nil, err
	}
	a.store.EvictHot(layer, blockID)

	a.mu.Lock()
	a.insertHotLocked(k, data)
	a.mu.Unlock()
	return data, nil
}

func (a *AsyncMFlashKV) HotLen() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return len(a.hot)
}

func (a *AsyncMFlashKV) Stats() AsyncMFlashKVStats {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.stats
}

func (a *AsyncMFlashKV) Close() error {
	a.mu.Lock()
	if a.closed {
		a.mu.Unlock()
		a.wg.Wait()
		return nil
	}
	a.closed = true
	a.mu.Unlock()
	select {
	case a.notify <- struct{}{}:
	default:
	}
	a.wg.Wait()
	return a.store.Close()
}
