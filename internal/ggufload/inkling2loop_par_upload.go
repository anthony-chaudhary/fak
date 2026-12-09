package ggufload

import (
	"context"
	"errors"
	"os"
	"strconv"
	"sync"
	"sync/atomic"
	"syscall"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

const (
	inkling2ParUploadWorkersDefault   = 16
	inkling2ParUploadWorkersMax       = 64
	inkling2ParUploadRingSlotsDefault = 6
	inkling2ParUploadRingSlotsMin     = 4
	inkling2ParUploadRingSlotsMax     = 8
	inkling2ParUploadChunkBytes       = 4 << 20
	inkling2ParUploadMaxInflightBytes = int64(1536) << 20
)

type ParWeightUploadConfig struct {
	Workers          int
	RingSlots        int
	ChunkBytes       int
	MaxInflightBytes int64
	Advise           func([][]byte)
	Populate         func([]byte) error
}

type Inkling2ParUploadConfig = ParWeightUploadConfig

type MappedWeightShard struct {
	Data []byte
	Path string
}

type ParWeightUploadItem struct {
	Raw        []byte
	HeapCharge int64
}

type ParWeightUploader struct {
	shards []inkling2MappedShard
	cfg    ParWeightUploadConfig
}

func NewParWeightUploader(shards []MappedWeightShard, cfg ParWeightUploadConfig) *ParWeightUploader {
	mapped := make([]inkling2MappedShard, len(shards))
	for i, s := range shards {
		mapped[i] = inkling2MappedShard{data: s.Data, path: s.Path}
	}
	return &ParWeightUploader{shards: mapped, cfg: cfg.normalized()}
}

func (u *ParWeightUploader) Config() ParWeightUploadConfig {
	return u.cfg
}

func (u *ParWeightUploader) PrefetchRanges(ranges [][]byte) {
	prefetchMappedShardRanges(ranges, u.shards, u.cfg)
}

func (u *ParWeightUploader) Run(
	ctx context.Context,
	items []ParWeightUploadItem,
	prepare func(ctx context.Context, idx int, raw []byte) (any, error),
	consume func(idx int, prepared any) error,
) error {
	if len(items) == 0 {
		return nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	cfg := u.cfg.normalized()
	slots := min(cfg.RingSlots, len(items))
	prepWorkers := min(cfg.Workers, slots)

	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	files := newParShardFiles(u.shards)
	defer files.close()

	prefetchPool := newParPrefetchPool(runCtx, cfg.Workers, cfg.ChunkBytes, cfg.Populate, files)
	budget := newParHeapBudget(cfg.MaxInflightBytes)

	type slotState struct {
		ready    chan struct{}
		free     chan struct{}
		idx      int
		prepared any
		charge   int64
		err      error
	}
	type workItem struct {
		idx    int
		raw    []byte
		slot   *slotState
		charge int64
	}

	ring := make([]slotState, slots)
	for i := range ring {
		ring[i].ready = make(chan struct{}, 1)
		ring[i].free = make(chan struct{}, 1)
		ring[i].free <- struct{}{}
	}

	workCh := make(chan workItem, slots)
	var prepWG sync.WaitGroup
	prepWG.Add(prepWorkers)
	for i := 0; i < prepWorkers; i++ {
		go func() {
			defer prepWG.Done()
			for w := range workCh {
				var prepared any
				var err error
				if runCtx.Err() != nil {
					err = runCtx.Err()
				} else {
					if len(w.raw) > 0 {
						cfg.Advise([][]byte{w.raw})
						prefetchPool.prefetch(w.raw)
					}
					if runCtx.Err() != nil {
						err = runCtx.Err()
					} else if prepare != nil {
						prepared, err = prepare(runCtx, w.idx, w.raw)
					}
				}
				w.slot.idx = w.idx
				w.slot.prepared = prepared
				w.slot.charge = w.charge
				w.slot.err = err
				w.slot.ready <- struct{}{}
			}
		}()
	}

	var dispatchWG sync.WaitGroup
	dispatchWG.Add(1)
	go func() {
		defer dispatchWG.Done()
		defer close(workCh)
		for idx, it := range items {
			slot := &ring[idx%slots]
			select {
			case <-runCtx.Done():
				return
			case <-slot.free:
			}
			if !budget.acquire(it.HeapCharge) {
				slot.free <- struct{}{}
				return
			}
			select {
			case <-runCtx.Done():
				budget.release(it.HeapCharge)
				slot.free <- struct{}{}
				return
			case workCh <- workItem{idx: idx, raw: it.Raw, slot: slot, charge: it.HeapCharge}:
			}
		}
	}()

	var firstErr error
	for idx := 0; idx < len(items); idx++ {
		slot := &ring[idx%slots]
		<-slot.ready
		err := slot.err
		prepared := slot.prepared
		charge := slot.charge
		slot.prepared = nil
		slot.err = nil
		if err == nil && consume != nil {
			err = consume(idx, prepared)
		}
		budget.release(charge)
		slot.free <- struct{}{}
		if err != nil {
			firstErr = err
			cancel()
			budget.cancel()
			break
		}
	}

	cancel()
	budget.cancel()
	dispatchWG.Wait()
	prepWG.Wait()
	prefetchPool.close()
	return firstErr
}

func (u *ParWeightUploader) PrefetchAndUpload(
	ctx context.Context,
	items []ParWeightUploadItem,
	upload func(idx int) error,
) error {
	return u.Run(ctx, items, nil, func(idx int, _ any) error {
		if upload == nil {
			return nil
		}
		return upload(idx)
	})
}

func defaultInkling2ParUploadConfig(lookup func(string) (string, bool)) Inkling2ParUploadConfig {
	cfg := Inkling2ParUploadConfig{
		Workers:          inkling2ParUploadWorkersDefault,
		RingSlots:        inkling2ParUploadRingSlotsDefault,
		ChunkBytes:       inkling2ParUploadChunkBytes,
		MaxInflightBytes: inkling2ParUploadMaxInflightBytes,
		Advise:           inkling2RAMAdvise,
		Populate:         inkling2UploadPopulate,
	}
	if lookup == nil {
		return cfg
	}
	if v, ok := lookup("FAK_INKLING2_PAR_UPLOAD_WORKERS"); ok {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			cfg.Workers = min(n, inkling2ParUploadWorkersMax)
		}
	}
	if v, ok := lookup("FAK_INKLING2_PAR_UPLOAD_SLOTS"); ok {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			cfg.RingSlots = min(n, inkling2ParUploadRingSlotsMax)
		}
	}
	return cfg
}

func (c Inkling2ParUploadConfig) normalized() Inkling2ParUploadConfig {
	if c.Workers <= 0 {
		c.Workers = inkling2ParUploadWorkersDefault
	}
	if c.Workers > inkling2ParUploadWorkersMax {
		c.Workers = inkling2ParUploadWorkersMax
	}
	if c.RingSlots <= 0 {
		c.RingSlots = inkling2ParUploadRingSlotsDefault
	}
	if c.RingSlots > inkling2ParUploadRingSlotsMax {
		c.RingSlots = inkling2ParUploadRingSlotsMax
	}
	if c.ChunkBytes <= 0 {
		c.ChunkBytes = inkling2ParUploadChunkBytes
	}
	if c.MaxInflightBytes <= 0 {
		c.MaxInflightBytes = inkling2ParUploadMaxInflightBytes
	}
	if c.Advise == nil {
		c.Advise = inkling2RAMAdvise
	}
	if c.Populate == nil {
		c.Populate = inkling2UploadPopulate
	}
	return c
}

type parShardFiles struct {
	shards []inkling2MappedShard
	mu     sync.Mutex
	files  []*os.File
	failed []bool
}

func newParShardFiles(shards []inkling2MappedShard) *parShardFiles {
	return &parShardFiles{
		shards: shards,
		files:  make([]*os.File, len(shards)),
		failed: make([]bool, len(shards)),
	}
}

func (f *parShardFiles) openIndex(i int) *os.File {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.files[i] != nil {
		return f.files[i]
	}
	if f.failed[i] || f.shards[i].path == "" {
		return nil
	}
	fh, err := os.Open(f.shards[i].path)
	if err != nil {
		f.failed[i] = true
		return nil
	}
	f.files[i] = fh
	return fh
}

func (f *parShardFiles) pread(b, scratch []byte) bool {
	if len(b) == 0 || len(f.shards) == 0 {
		return false
	}
	s := inkling2SpanRange(b)
	for i, sh := range f.shards {
		if len(sh.data) == 0 || sh.path == "" {
			continue
		}
		base := inkling2SpanRange(sh.data)
		if s[0] < base[0] || s[1] > base[1] {
			continue
		}
		fh := f.openIndex(i)
		if fh == nil {
			return false
		}
		off := int64(s[0] - base[0])
		rest := len(b)
		for rest > 0 {
			n, err := fh.ReadAt(scratch[:min(rest, len(scratch))], off)
			if n <= 0 {
				return err == nil
			}
			off += int64(n)
			rest -= n
		}
		return true
	}
	return false
}

func (f *parShardFiles) close() {
	f.mu.Lock()
	defer f.mu.Unlock()
	for i, fh := range f.files {
		if fh != nil {
			_ = fh.Close()
			f.files[i] = nil
		}
	}
}

type parPrefetchJob struct {
	chunk []byte
	wg    *sync.WaitGroup
}

type parPrefetchPool struct {
	ctx        context.Context
	chunkBytes int
	populate   func([]byte) error
	noPopulate atomic.Bool
	files      *parShardFiles
	page       int
	jobs       chan parPrefetchJob
	wg         sync.WaitGroup
}

func newParPrefetchPool(ctx context.Context, workers, chunkBytes int, populate func([]byte) error, files *parShardFiles) *parPrefetchPool {
	p := &parPrefetchPool{
		ctx:        ctx,
		chunkBytes: chunkBytes,
		populate:   populate,
		files:      files,
		page:       max(os.Getpagesize(), 1),
		jobs:       make(chan parPrefetchJob, workers*2),
	}
	p.wg.Add(workers)
	for i := 0; i < workers; i++ {
		go p.worker()
	}
	return p
}

func (p *parPrefetchPool) worker() {
	defer p.wg.Done()
	var scratch []byte
	var sink byte
	for job := range p.jobs {
		if p.ctx.Err() == nil && len(job.chunk) > 0 {
			p.readChunk(job.chunk, &scratch, &sink)
		}
		job.wg.Done()
	}
	_ = sink
}

func (p *parPrefetchPool) readChunk(b []byte, scratch *[]byte, sink *byte) {
	if !p.noPopulate.Load() && p.populate != nil {
		err := p.populate(b)
		for i := 0; i < 3 && errors.Is(err, syscall.EINTR); i++ {
			err = p.populate(b)
		}
		if !inkling2PopulateUnsupported(err) {
			return
		}
		p.noPopulate.Store(true)
	}
	if p.files != nil {
		if *scratch == nil {
			*scratch = make([]byte, p.chunkBytes)
		}
		if p.files.pread(b, *scratch) {
			return
		}
	}
	for i := 0; i < len(b); i += p.page {
		*sink += b[i]
	}
}

func (p *parPrefetchPool) prefetch(raw []byte) {
	if len(raw) == 0 || p.ctx.Err() != nil {
		return
	}
	var wg sync.WaitGroup
	for off := 0; off < len(raw); off += p.chunkBytes {
		if p.ctx.Err() != nil {
			break
		}
		end := min(off+p.chunkBytes, len(raw))
		wg.Add(1)
		p.jobs <- parPrefetchJob{chunk: raw[off:end:end], wg: &wg}
	}
	wg.Wait()
}

func (p *parPrefetchPool) close() {
	close(p.jobs)
	p.wg.Wait()
}

func prefetchMappedShardRanges(ranges [][]byte, mappedShards []inkling2MappedShard, cfg Inkling2ParUploadConfig) {
	if len(ranges) == 0 {
		return
	}
	cfg = cfg.normalized()
	cfg.Advise(ranges)
	files := newParShardFiles(mappedShards)
	defer files.close()
	pool := newParPrefetchPool(context.Background(), cfg.Workers, cfg.ChunkBytes, cfg.Populate, files)
	defer pool.close()
	var wg sync.WaitGroup
	for _, r := range ranges {
		for off := 0; off < len(r); off += cfg.ChunkBytes {
			end := min(off+cfg.ChunkBytes, len(r))
			wg.Add(1)
			pool.jobs <- parPrefetchJob{chunk: r[off:end:end], wg: &wg}
		}
	}
	wg.Wait()
}

type parHeapBudget struct {
	mu        sync.Mutex
	cond      *sync.Cond
	limit     int64
	inflight  int64
	cancelled bool
}

func newParHeapBudget(limit int64) *parHeapBudget {
	b := &parHeapBudget{limit: limit}
	b.cond = sync.NewCond(&b.mu)
	return b
}

func (b *parHeapBudget) acquire(charge int64) bool {
	if charge <= 0 {
		return true
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	for !b.cancelled && b.inflight > 0 && b.inflight+charge > b.limit {
		b.cond.Wait()
	}
	if b.cancelled {
		return false
	}
	b.inflight += charge
	return true
}

func (b *parHeapBudget) release(charge int64) {
	if charge <= 0 {
		return
	}
	b.mu.Lock()
	b.inflight -= charge
	if b.inflight < 0 {
		b.inflight = 0
	}
	b.cond.Broadcast()
	b.mu.Unlock()
}

func (b *parHeapBudget) cancel() {
	b.mu.Lock()
	b.cancelled = true
	b.cond.Broadcast()
	b.mu.Unlock()
}

func inkling2SlabItemRaw(it inkling2SlabUploadItem) []byte {
	if it.exps != nil {
		return it.exps.raw
	}
	if it.mat != nil {
		return it.mat.raw
	}
	return nil
}

func inkling2SlabItemHeapCharge(it inkling2SlabUploadItem) int64 {
	var typ TensorType
	var rows, cols int
	var rawLen int
	if it.exps != nil {
		typ = it.exps.typ
		rows = it.exps.experts * it.exps.rows
		cols = it.exps.cols
		rawLen = len(it.exps.raw)
	} else if it.mat != nil {
		typ = it.mat.typ
		rows = it.mat.rows
		cols = it.mat.cols
		rawLen = len(it.mat.raw)
	} else {
		return 0
	}
	switch typ {
	case TensorQ2_K, TensorQ3_K, TensorQ4_K, TensorQ5_K, TensorQ6_K,
		TensorIQ2_XXS, TensorIQ2_XS, TensorIQ2_S, TensorIQ1_M, TensorIQ3_XXS, TensorIQ3_S, TensorIQ4_XS:
		return 0
	}
	if n := it.entry.Bytes + it.entry.ScaleBytes; n > 0 {
		return n
	}
	switch typ {
	case TensorF32, TensorF16, TensorBF16:
		return int64(rows) * int64(cols) * 4
	default:
		return int64(rawLen) * 2
	}
}

type parSlabSlot struct {
	ready   chan struct{}
	free    chan struct{}
	idx     int
	item    inkling2SlabUploadItem
	payload inkling2PreparedSlabPayload
	charge  int64
	err     error
}

type parSlabWork struct {
	idx    int
	item   inkling2SlabUploadItem
	slot   *parSlabSlot
	charge int64
}

func parallelPrepareInkling2SlabItems(
	items []inkling2SlabUploadItem,
	mappedShards []inkling2MappedShard,
	cfg Inkling2ParUploadConfig,
	consume func(idx int, it inkling2SlabUploadItem, p inkling2PreparedSlabPayload) error,
) error {
	if len(items) == 0 {
		return nil
	}
	cfg = cfg.normalized()
	slots := min(cfg.RingSlots, len(items))
	prepWorkers := min(cfg.Workers, slots)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	files := newParShardFiles(mappedShards)
	defer files.close()

	prefetchPool := newParPrefetchPool(ctx, cfg.Workers, cfg.ChunkBytes, cfg.Populate, files)
	budget := newParHeapBudget(cfg.MaxInflightBytes)

	ring := make([]parSlabSlot, slots)
	for i := range ring {
		ring[i].ready = make(chan struct{}, 1)
		ring[i].free = make(chan struct{}, 1)
		ring[i].free <- struct{}{}
	}

	workCh := make(chan parSlabWork, slots)
	var prepWG sync.WaitGroup
	prepWG.Add(prepWorkers)
	for i := 0; i < prepWorkers; i++ {
		go func() {
			defer prepWG.Done()
			for w := range workCh {
				var p inkling2PreparedSlabPayload
				var err error
				if ctx.Err() != nil {
					err = ctx.Err()
				} else {
					raw := inkling2SlabItemRaw(w.item)
					if len(raw) > 0 {
						cfg.Advise([][]byte{raw})
						prefetchPool.prefetch(raw)
					}
					if ctx.Err() != nil {
						err = ctx.Err()
					} else if w.item.exps != nil {
						p, err = prepareInkling2SlabPayload(w.item.exps.typ, w.item.exps.raw, w.item.exps.experts*w.item.exps.rows, w.item.exps.cols)
					} else if w.item.mat != nil {
						p, err = prepareInkling2SlabPayload(w.item.mat.typ, w.item.mat.raw, w.item.mat.rows, w.item.mat.cols)
					}
				}
				w.slot.idx = w.idx
				w.slot.item = w.item
				w.slot.payload = p
				w.slot.charge = w.charge
				w.slot.err = err
				w.slot.ready <- struct{}{}
			}
		}()
	}

	var dispatchWG sync.WaitGroup
	dispatchWG.Add(1)
	go func() {
		defer dispatchWG.Done()
		defer close(workCh)
		for idx, it := range items {
			slot := &ring[idx%slots]
			select {
			case <-ctx.Done():
				return
			case <-slot.free:
			}
			charge := inkling2SlabItemHeapCharge(it)
			if !budget.acquire(charge) {
				slot.free <- struct{}{}
				return
			}
			select {
			case <-ctx.Done():
				budget.release(charge)
				slot.free <- struct{}{}
				return
			case workCh <- parSlabWork{idx: idx, item: it, slot: slot, charge: charge}:
			}
		}
	}()

	var firstErr error
	for idx := 0; idx < len(items); idx++ {
		slot := &ring[idx%slots]
		<-slot.ready
		err := slot.err
		p := slot.payload
		it := slot.item
		charge := slot.charge
		slot.payload = inkling2PreparedSlabPayload{}
		slot.item = inkling2SlabUploadItem{}
		slot.err = nil
		if err == nil && consume != nil {
			err = consume(idx, it, p)
		}
		p = inkling2PreparedSlabPayload{}
		budget.release(charge)
		slot.free <- struct{}{}
		if err != nil {
			firstErr = err
			cancel()
			budget.cancel()
			break
		}
	}

	cancel()
	budget.cancel()
	dispatchWG.Wait()
	prepWG.Wait()
	prefetchPool.close()
	return firstErr
}

func uploadInkling2VMMSlabParallel(
	vmm compute.VMMSlabBackend,
	base unsafe.Pointer,
	items []inkling2SlabUploadItem,
	mappedShards []inkling2MappedShard,
) error {
	cfg := defaultInkling2ParUploadConfig(os.LookupEnv)
	return parallelPrepareInkling2SlabItems(items, mappedShards, cfg, func(_ int, it inkling2SlabUploadItem, p inkling2PreparedSlabPayload) error {
		if len(p.mainBytes) > 0 {
			if err := vmm.CopyToVMMSlab(unsafe.Add(base, it.entry.Offset), p.mainBytes); err != nil {
				return err
			}
		}
		if len(p.scaleBytes) > 0 {
			if err := vmm.CopyToVMMSlab(unsafe.Add(base, it.entry.ScaleOffset), p.scaleBytes); err != nil {
				return err
			}
		}
		return nil
	})
}

type parUploadSlot struct {
	ready chan struct{}
	free  chan struct{}
	idx   int
	item  inkling2UploadItem
}

func prefetchInkling2UploadItems(
	items []inkling2UploadItem,
	mappedShards []inkling2MappedShard,
	cfg Inkling2ParUploadConfig,
	upload func(idx int, it inkling2UploadItem) error,
) error {
	if len(items) == 0 {
		return nil
	}
	cfg = cfg.normalized()
	slots := min(cfg.RingSlots, len(items))
	prepWorkers := min(cfg.Workers, slots)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	files := newParShardFiles(mappedShards)
	defer files.close()

	prefetchPool := newParPrefetchPool(ctx, cfg.Workers, cfg.ChunkBytes, cfg.Populate, files)

	ring := make([]parUploadSlot, slots)
	for i := range ring {
		ring[i].ready = make(chan struct{}, 1)
		ring[i].free = make(chan struct{}, 1)
		ring[i].free <- struct{}{}
	}

	type work struct {
		idx  int
		item inkling2UploadItem
		slot *parUploadSlot
	}
	workCh := make(chan work, slots)
	var prepWG sync.WaitGroup
	prepWG.Add(prepWorkers)
	for i := 0; i < prepWorkers; i++ {
		go func() {
			defer prepWG.Done()
			for w := range workCh {
				if ctx.Err() == nil {
					if raw := w.item.raw(); len(raw) > 0 {
						cfg.Advise([][]byte{raw})
						prefetchPool.prefetch(raw)
					}
				}
				w.slot.idx = w.idx
				w.slot.item = w.item
				w.slot.ready <- struct{}{}
			}
		}()
	}

	var dispatchWG sync.WaitGroup
	dispatchWG.Add(1)
	go func() {
		defer dispatchWG.Done()
		defer close(workCh)
		for idx, it := range items {
			slot := &ring[idx%slots]
			select {
			case <-ctx.Done():
				return
			case <-slot.free:
			}
			select {
			case <-ctx.Done():
				slot.free <- struct{}{}
				return
			case workCh <- work{idx: idx, item: it, slot: slot}:
			}
		}
	}()

	var firstErr error
	for idx := 0; idx < len(items); idx++ {
		slot := &ring[idx%slots]
		<-slot.ready
		it := slot.item
		slot.item = inkling2UploadItem{}
		var err error
		if upload != nil {
			err = upload(idx, it)
		}
		slot.free <- struct{}{}
		if err != nil {
			firstErr = err
			cancel()
			break
		}
	}

	cancel()
	dispatchWG.Wait()
	prepWG.Wait()
	prefetchPool.close()
	return firstErr
}
