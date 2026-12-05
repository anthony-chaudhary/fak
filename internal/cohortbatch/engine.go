package cohortbatch

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"sync"
	"sync/atomic"
	"time"
)

var (
	// ErrClosed is returned when a request is submitted to or drained from a
	// closed Engine.
	ErrClosed = errors.New("cohortbatch: engine closed")
	// ErrInvalidRequest is returned when a submitted request fails validation.
	ErrInvalidRequest = errors.New("cohortbatch: invalid request")
)

// BatchRow is one row handed to a model's batch executor. Emit forwards tokens
// through the closeable RowSink; Done answers the caller the moment the row
// ends while the cohort may still be stepping.
type BatchRow[Req, Res, Tok any] struct {
	Context context.Context
	Request Req
	Emit    func(Tok) bool
	Done    func(Res, error)
}

// RowOutcome holds the final result and error for a single batch row.
type RowOutcome[Res any] struct {
	Result Res
	Err    error
}

// AutotuneStats captures live cohort/autotune counters from an Engine.
type AutotuneStats struct {
	ChunkStepdownsTotal     uint64
	C1LongCtxFallbacksTotal uint64
	LastCohortWidth         int64
	LastChunkSize           int64
}

// Stats captures a point-in-time snapshot of an Engine's scheduling counters.
type Stats struct {
	PeakWidth    int32
	ScalarGroups uint64
	BatchGroups  uint64
	SplitGroups  uint64
	AdmittedRows uint64
	HoLBackfills uint64
	Autotune     AutotuneStats
}

// QueuedRequest is an in-flight request inside Engine's queue and worker loop.
type QueuedRequest[Req, Res, Tok any] struct {
	Entered time.Time
	Ctx     context.Context
	Req     Req
	Sink    *RowSink[Tok]
	Done    chan RowOutcome[Res]
}

// Config configures a model-agnostic continuous-batching Engine.
type Config[Req, Res, Tok any] struct {
	Admission AdmissionConfig
	// Queue optionally supplies a pre-allocated request channel.
	Queue         chan *QueuedRequest[Req, Res, Tok]
	ContextTokens int

	// HoLBackfillMax bounds how many fitting requests may backfill finished
	// cohort slots while a non-fitting pending request waits. When
	// HoLBackfillExplicit is false and HoLBackfillMax == 0, it defaults to
	// DefaultHoLBackfillMax (2). Set HoLBackfillExplicit=true with 0 to disable.
	HoLBackfillMax      int
	HoLBackfillExplicit bool

	// InitialDecodeHeadroom caps upfront per-row decode KV reservation passed to
	// Positions; 0 reserves full length.
	InitialDecodeHeadroom int

	// LoneCohort runs a single batchable request as a one-row cohort instead of
	// scalar so it reads and feeds a cross-request prefix store.
	LoneCohort bool
	SpecActive bool

	Trace       bool
	TracePrefix string
	TraceWriter io.Writer

	// Request inspection callbacks.
	Validate     func(req Req, contextTokens int) error
	Positions    func(req Req, headroom int) int
	CanBatch     func(req Req) bool // nil means all requests are batch-eligible
	PromptTokens func(req Req) int
	CachedTokens func(res Res) int
	StampWidth   func(res Res, width int) Res

	// Execution callbacks.
	RunScalar         func(ctx context.Context, req Req, emit func(Tok) bool) (Res, error)
	RunBatch          func(rows []BatchRow[Req, Res, Tok]) ([]RowOutcome[Res], error)
	RunBatchAdmitting func(rows []BatchRow[Req, Res, Tok], admit func(maxPositions int) (BatchRow[Req, Res, Tok], bool)) ([]RowOutcome[Res], error)
	IsMemoryRefusal   func(err error) bool

	// Optional splitting, memory-admission, observability, and teardown hooks.
	Split               func(positions []int) ([][]int, error)
	FitsMultiRow        func(positions int) bool
	Ledger              *ByteLedger
	ShedIdleSlots       func(needBytes int64) int64
	EvictIdleSlots      func(needBytes int64) int
	SlotMemoryStatus    func() SlotMemoryStatus
	ReleaseArenas       func()
	CohortArenaBytes    func() int64
	PrefixStoreBytes    func() int64
	PrefixTrace         func() string
	DropScalarSlots     func() error
	CohortAutotuneStats func() (stepdowns uint64, lastChunk int64)
	CloseCohorts        func()
	CloseScalar         func() error

	PrefixHitWatch *PrefixHitWatch
	OnPrefixAlert  func(msg string)
}

// Engine is a model-agnostic single-executor continuous-batching cohort
// scheduler: adaptive burst admission, dead-caller pre-slot eviction,
// pluggable batch/scalar partitioning, dynamic slot admission with bounded HoL
// backfill, upfront memory splitting, OOM-refusal recursive halving down to
// scalar, unified ByteLedger memory shedding, panic recovery across initial
// and admitted rows, and clean Close draining.
type Engine[Req, Res, Tok any] struct {
	cfg            Config[Req, Res, Tok]
	admission      AdmissionConfig
	queue          chan *QueuedRequest[Req, Res, Tok]
	holBackfillMax int

	peak               atomic.Int32
	scalarGroups       atomic.Uint64
	batchGroups        atomic.Uint64
	splitGroups        atomic.Uint64
	admittedRows       atomic.Uint64
	holBackfills       atomic.Uint64
	chunkStepdowns     atomic.Uint64
	c1LongCtxFallbacks atomic.Uint64
	lastCohortWidth    atomic.Int64
	lastChunkSize      atomic.Int64

	// Run-worker-only state.
	pending        *QueuedRequest[Req, Res, Tok]
	deferred       []*QueuedRequest[Req, Res, Tok]
	arenasCached   bool
	lastArenaBytes int64

	startOnce sync.Once
	started   atomic.Bool
	life      sync.Mutex
	senders   sync.WaitGroup
	closed    bool
	quit      chan struct{}
	done      chan struct{}
	closeOnce sync.Once
	closeErr  error
}

// NewEngine constructs an Engine from cfg without launching its worker
// goroutine; call Start to begin background processing or drive Execute/Run
// directly in deterministic tests.
func NewEngine[Req, Res, Tok any](cfg Config[Req, Res, Tok]) *Engine[Req, Res, Tok] {
	adm := cfg.Admission.normalized()
	q := cfg.Queue
	if q == nil {
		q = make(chan *QueuedRequest[Req, Res, Tok], max(adm.MaxWidth, 1))
	}
	hol := cfg.HoLBackfillMax
	if !cfg.HoLBackfillExplicit && hol == 0 {
		hol = DefaultHoLBackfillMax
	}
	if hol < 0 {
		hol = 0
	}
	if cfg.TracePrefix == "" {
		cfg.TracePrefix = "cohortbatch"
	}
	if cfg.TraceWriter == nil {
		cfg.TraceWriter = os.Stderr
	}
	return &Engine[Req, Res, Tok]{
		cfg:            cfg,
		admission:      adm,
		queue:          q,
		holBackfillMax: hol,
		quit:           make(chan struct{}),
		done:           make(chan struct{}),
	}
}

// Start launches the single background worker goroutine once.
func (e *Engine[Req, Res, Tok]) Start() {
	e.startOnce.Do(func() {
		e.started.Store(true)
		go e.Run()
	})
}

// SerializesGPUAccess reports true: the single run worker is the serialization
// boundary so callers may admit concurrent turns.
func (*Engine[Req, Res, Tok]) SerializesGPUAccess() bool { return true }

// Submit validates and enqueues req, waiting for completion or cancellation of
// ctx. Cancelling ctx closes the RowSink immediately so the caller can return
// without the worker ever invoking emit again.
func (e *Engine[Req, Res, Tok]) Submit(ctx context.Context, req Req, emit func(Tok) bool) (Res, error) {
	var zero Res
	if ctx == nil || emit == nil {
		return zero, ErrInvalidRequest
	}
	if e.cfg.Validate != nil {
		if err := e.cfg.Validate(req, e.cfg.ContextTokens); err != nil {
			return zero, err
		}
	}
	if err := ctx.Err(); err != nil {
		return zero, err
	}
	e.life.Lock()
	closed := e.closed
	quit := e.quit
	if !closed {
		e.senders.Add(1)
	}
	e.life.Unlock()
	if closed {
		return zero, ErrClosed
	}
	r := &QueuedRequest[Req, Res, Tok]{
		Entered: e.admission.Clock.Now(),
		Ctx:     ctx,
		Req:     req,
		Sink:    NewRowSink(emit),
		Done:    make(chan RowOutcome[Res], 1),
	}
	queued := false
	select {
	case e.queue <- r:
		queued = true
	case <-quit:
	case <-ctx.Done():
		e.senders.Done()
		return zero, ctx.Err()
	}
	e.senders.Done()
	if !queued {
		return zero, ErrClosed
	}
	select {
	case outcome := <-r.Done:
		if outcome.Err == nil && e.cfg.PrefixHitWatch != nil && e.cfg.PromptTokens != nil && e.cfg.CachedTokens != nil {
			if alert := e.cfg.PrefixHitWatch.Observe(e.cfg.PromptTokens(req), e.cfg.CachedTokens(outcome.Result), e.cfg.LoneCohort); alert != "" && e.cfg.OnPrefixAlert != nil {
				e.cfg.OnPrefixAlert(alert)
			}
		}
		return outcome.Result, outcome.Err
	case <-ctx.Done():
		r.Sink.Close()
		select {
		case outcome := <-r.Done:
			return outcome.Result, outcome.Err
		default:
			return zero, ctx.Err()
		}
	}
}

func rowLive[Req, Res, Tok any](r *QueuedRequest[Req, Res, Tok]) bool {
	if r.Ctx == nil || r.Ctx.Err() == nil {
		return true
	}
	select {
	case r.Done <- RowOutcome[Res]{Err: r.Ctx.Err()}:
	default:
	}
	return false
}

// Run serves cohorts in arrival order until Close is called or the queue
// closes. A request a running cohort could not fit becomes the next cohort's
// first row, ahead of deferred non-fitting rows and queued arrivals.
func (e *Engine[Req, Res, Tok]) Run() {
	e.started.Store(true)
	defer func() {
		e.drainOnClose()
		if e.done != nil {
			close(e.done)
		}
	}()
	for {
		select {
		case <-e.quit:
			return
		default:
		}
		var first *QueuedRequest[Req, Res, Tok]
		switch {
		case e.pending != nil:
			first = e.pending
			e.pending = nil
		case len(e.deferred) > 0:
			first = e.deferred[0]
			e.deferred = e.deferred[1:]
		default:
			select {
			case <-e.quit:
				return
			case r, ok := <-e.queue:
				if !ok {
					return
				}
				first = r
			}
		}
		if group := Collect(e.admission, first, e.queue, rowLive[Req, Res, Tok]); len(group) > 0 {
			e.Execute(group)
		}
	}
}

func (e *Engine[Req, Res, Tok]) drainOnClose() {
	failQueued := func(r *QueuedRequest[Req, Res, Tok]) {
		if r == nil {
			return
		}
		select {
		case r.Done <- RowOutcome[Res]{Err: ErrClosed}:
		default:
		}
	}
	failQueued(e.pending)
	e.pending = nil
	for _, r := range e.deferred {
		failQueued(r)
	}
	e.deferred = nil
	for {
		select {
		case r, ok := <-e.queue:
			if !ok {
				return
			}
			failQueued(r)
		default:
			return
		}
	}
}

func (e *Engine[Req, Res, Tok]) canBatch(req Req) bool {
	if e.cfg.CanBatch == nil {
		return true
	}
	return e.cfg.CanBatch(req)
}

func (e *Engine[Req, Res, Tok]) positions(req Req) int {
	if e.cfg.Positions == nil {
		return 0
	}
	return e.cfg.Positions(req, e.cfg.InitialDecodeHeadroom)
}

func (e *Engine[Req, Res, Tok]) stampWidth(res Res, width int) Res {
	if e.cfg.StampWidth == nil {
		return res
	}
	return e.cfg.StampWidth(res, width)
}

// Execute runs a collected cohort group synchronously on the worker thread.
func (e *Engine[Req, Res, Tok]) Execute(group []*QueuedRequest[Req, Res, Tok]) {
	owned := group
	defer func() {
		if p := recover(); p != nil {
			err := fmt.Errorf("%s batch worker panic: %v", e.cfg.TracePrefix, p)
			for _, r := range owned {
				select {
				case r.Done <- RowOutcome[Res]{Err: err}:
				default:
				}
			}
		}
	}()
	e.observePeak(len(group))
	if e.cfg.Trace {
		now := e.admission.Clock.Now()
		waits := make([]int64, len(group))
		for i, r := range group {
			waits[i] = now.Sub(r.Entered).Nanoseconds()
		}
		fmt.Fprintf(e.cfg.TraceWriter, "%s.admission width=%d queue_wait_ns=%v\n", e.cfg.TracePrefix, len(group), waits)
	}
	var batchable []*QueuedRequest[Req, Res, Tok]
	for _, r := range group {
		if !e.canBatch(r.Req) {
			e.runScalar(r)
			continue
		}
		batchable = append(batchable, r)
	}
	if len(batchable) == 0 {
		return
	}
	if len(batchable) == 1 && e.shouldRunScalarLone(batchable[0]) {
		if e.cfg.LoneCohort && !e.cfg.SpecActive && e.cfg.FitsMultiRow != nil {
			e.c1LongCtxFallbacks.Add(1)
		}
		e.runScalar(batchable[0])
		return
	}
	if e.cfg.SpecActive && e.cfg.DropScalarSlots != nil {
		if err := e.cfg.DropScalarSlots(); err != nil {
			for _, r := range batchable {
				r.Done <- RowOutcome[Res]{Err: err}
			}
			return
		}
	}
	for _, g := range e.splitGroup(batchable) {
		e.runGroup(g, &owned)
	}
}

func (e *Engine[Req, Res, Tok]) shouldRunScalarLone(r *QueuedRequest[Req, Res, Tok]) bool {
	if !e.cfg.LoneCohort || e.cfg.SpecActive {
		return true
	}
	if e.cfg.FitsMultiRow != nil {
		return !e.cfg.FitsMultiRow(e.positions(r.Req))
	}
	return false
}

func (e *Engine[Req, Res, Tok]) runScalar(r *QueuedRequest[Req, Res, Tok]) {
	if r.Ctx != nil {
		if err := r.Ctx.Err(); err != nil {
			r.Done <- RowOutcome[Res]{Err: err}
			return
		}
	}
	e.scalarGroups.Add(1)
	e.lastCohortWidth.Store(1)
	if e.arenasCached && e.cfg.ReleaseArenas != nil {
		e.cfg.ReleaseArenas()
	}
	e.arenasCached = false
	if e.cfg.Ledger != nil {
		e.cfg.Ledger.Delete("cohort_arena")
	}
	var res Res
	var err error
	if e.cfg.RunScalar == nil {
		err = fmt.Errorf("%s: scalar executor not configured", e.cfg.TracePrefix)
	} else {
		res, err = e.cfg.RunScalar(r.Ctx, r.Req, r.Sink.Send)
	}
	res = e.stampWidth(res, 1)
	r.Done <- RowOutcome[Res]{Result: res, Err: err}
}

func (e *Engine[Req, Res, Tok]) splitGroup(group []*QueuedRequest[Req, Res, Tok]) [][]*QueuedRequest[Req, Res, Tok] {
	if e.cfg.Split == nil {
		return [][]*QueuedRequest[Req, Res, Tok]{group}
	}
	pos := make([]int, len(group))
	for i, r := range group {
		pos[i] = e.positions(r.Req)
	}
	plan, err := e.cfg.Split(pos)
	if err != nil || len(plan) <= 1 {
		return [][]*QueuedRequest[Req, Res, Tok]{group}
	}
	e.splitGroups.Add(1)
	groups := make([][]*QueuedRequest[Req, Res, Tok], len(plan))
	widths := make([]int, len(plan))
	for g, rows := range plan {
		for _, i := range rows {
			groups[g] = append(groups[g], group[i])
		}
		widths[g] = len(rows)
	}
	if e.cfg.Trace {
		fmt.Fprintf(e.cfg.TraceWriter, "%s.split width=%d groups=%v\n", e.cfg.TracePrefix, len(group), widths)
	}
	return groups
}

func (e *Engine[Req, Res, Tok]) runGroup(group []*QueuedRequest[Req, Res, Tok], owned *[]*QueuedRequest[Req, Res, Tok]) {
	if len(group) == 1 && e.shouldRunScalarLone(group[0]) {
		if e.cfg.LoneCohort && !e.cfg.SpecActive && e.cfg.FitsMultiRow != nil {
			e.c1LongCtxFallbacks.Add(1)
		}
		e.runScalar(group[0])
		return
	}
	e.batchGroups.Add(1)
	need := int64(0)
	if !e.arenasCached {
		need = e.lastArenaBytes
	}
	AdmitCohortMemory(e.cfg.Ledger, need, &e.arenasCached, e.cfg.ShedIdleSlots, e.cfg.EvictIdleSlots, e.cfg.ReleaseArenas)
	e.arenasCached = true
	ran := e.runBatch(group, owned)
	SyncCohortLedger(e.cfg.Ledger, e.cfg.CohortArenaBytes, e.cfg.PrefixStoreBytes, &e.lastArenaBytes)
	if e.cfg.Trace && e.cfg.PrefixTrace != nil {
		fmt.Fprintf(e.cfg.TraceWriter, "%s.prefix width=%d %s\n", e.cfg.TracePrefix, len(group), e.cfg.PrefixTrace())
	}
	if ran {
		return
	}
	if len(group) == 1 {
		e.c1LongCtxFallbacks.Add(1)
		e.runScalar(group[0])
		return
	}
	e.splitGroups.Add(1)
	if e.cfg.Trace {
		fmt.Fprintf(e.cfg.TraceWriter, "%s.split refused width=%d halves=%d+%d\n", e.cfg.TracePrefix, len(group), len(group)/2, len(group)-len(group)/2)
	}
	half := len(group) / 2
	e.runGroup(group[:half], owned)
	e.runGroup(group[half:], owned)
}

type cohortState[Req, Res, Tok any] struct {
	width        int
	rows         []*QueuedRequest[Req, Res, Tok]
	owned        *[]*QueuedRequest[Req, Res, Tok]
	answered     []bool
	holBackfills int
}

func sendOutcome[Res any](ch chan<- RowOutcome[Res], outcome RowOutcome[Res]) {
	select {
	case ch <- outcome:
	default:
	}
}

func (c *cohortState[Req, Res, Tok]) makeRow(e *Engine[Req, Res, Tok], i int, r *QueuedRequest[Req, Res, Tok]) BatchRow[Req, Res, Tok] {
	return BatchRow[Req, Res, Tok]{
		Context: r.Ctx,
		Request: r.Req,
		Emit:    r.Sink.Send,
		Done: func(res Res, err error) {
			c.answered[i] = true
			sendOutcome(r.Done, RowOutcome[Res]{Result: e.stampWidth(res, c.width), Err: err})
		},
	}
}

func (c *cohortState[Req, Res, Tok]) admit(e *Engine[Req, Res, Tok], r *QueuedRequest[Req, Res, Tok]) BatchRow[Req, Res, Tok] {
	*c.owned = append(*c.owned, r)
	c.rows = append(c.rows, r)
	c.answered = append(c.answered, false)
	return c.makeRow(e, len(c.answered)-1, r)
}

func (e *Engine[Req, Res, Tok]) admitQueued(c *cohortState[Req, Res, Tok], maxPositions int) (BatchRow[Req, Res, Tok], bool) {
	for e.pending == nil || c.holBackfills < e.holBackfillMax {
		var r *QueuedRequest[Req, Res, Tok]
		var ok bool
		select {
		case r, ok = <-e.queue:
		default:
			return BatchRow[Req, Res, Tok]{}, false
		}
		if !ok {
			return BatchRow[Req, Res, Tok]{}, false
		}
		if !rowLive(r) {
			continue
		}
		pos := e.positions(r.Req)
		if !e.canBatch(r.Req) || (maxPositions > 0 && pos > 0 && pos-1 > maxPositions) {
			if e.pending == nil {
				e.pending = r
				if c.holBackfills >= e.holBackfillMax {
					return BatchRow[Req, Res, Tok]{}, false
				}
				continue
			}
			e.deferred = append(e.deferred, r)
			return BatchRow[Req, Res, Tok]{}, false
		}
		if e.pending != nil {
			c.holBackfills++
			e.holBackfills.Add(1)
		}
		e.admittedRows.Add(1)
		return c.admit(e, r), true
	}
	return BatchRow[Req, Res, Tok]{}, false
}

func (e *Engine[Req, Res, Tok]) runBatch(group []*QueuedRequest[Req, Res, Tok], owned *[]*QueuedRequest[Req, Res, Tok]) bool {
	if e.cfg.DropScalarSlots != nil {
		if err := e.cfg.DropScalarSlots(); err != nil {
			for _, r := range group {
				sendOutcome(r.Done, RowOutcome[Res]{Err: err})
			}
			return true
		}
	}
	e.lastCohortWidth.Store(int64(len(group)))
	c := &cohortState[Req, Res, Tok]{
		width:    len(group),
		rows:     append([]*QueuedRequest[Req, Res, Tok](nil), group...),
		owned:    owned,
		answered: make([]bool, len(group)),
	}
	reqs := make([]BatchRow[Req, Res, Tok], len(group))
	for i, r := range group {
		reqs[i] = c.makeRow(e, i, r)
	}
	var results []RowOutcome[Res]
	var fatal error
	switch {
	case e.cfg.RunBatchAdmitting != nil:
		results, fatal = e.cfg.RunBatchAdmitting(reqs, func(maxPositions int) (BatchRow[Req, Res, Tok], bool) {
			return e.admitQueued(c, maxPositions)
		})
	case e.cfg.RunBatch != nil:
		results, fatal = e.cfg.RunBatch(reqs)
	default:
		fatal = fmt.Errorf("%s: batch executor not configured", e.cfg.TracePrefix)
	}
	if fatal != nil && e.cfg.IsMemoryRefusal != nil && e.cfg.IsMemoryRefusal(fatal) &&
		len(c.rows) == len(group) && !slices.Contains(c.answered, true) {
		return false
	}
	for i, r := range c.rows {
		if c.answered[i] {
			continue
		}
		if fatal == nil && i < len(results) {
			sendOutcome(r.Done, RowOutcome[Res]{Result: e.stampWidth(results[i].Result, c.width), Err: results[i].Err})
			continue
		}
		err := fatal
		if err == nil {
			err = fmt.Errorf("%s batch: %d results for %d rows", e.cfg.TracePrefix, len(results), len(group))
		}
		sendOutcome(r.Done, RowOutcome[Res]{Err: err})
	}
	return true
}

func (e *Engine[Req, Res, Tok]) observePeak(width int) {
	for old := e.peak.Load(); int32(width) > old && !e.peak.CompareAndSwap(old, int32(width)); old = e.peak.Load() {
	}
}

// AutotuneStats returns a snapshot of the engine's autotune counters.
func (e *Engine[Req, Res, Tok]) AutotuneStats() AutotuneStats {
	if e == nil {
		return AutotuneStats{}
	}
	stepdowns := e.chunkStepdowns.Load()
	lastChunk := e.lastChunkSize.Load()
	if e.cfg.CohortAutotuneStats != nil {
		cs, lc := e.cfg.CohortAutotuneStats()
		stepdowns += cs
		if lc > 0 {
			lastChunk = lc
		}
	}
	return AutotuneStats{
		ChunkStepdownsTotal:     stepdowns,
		C1LongCtxFallbacksTotal: e.c1LongCtxFallbacks.Load(),
		LastCohortWidth:         e.lastCohortWidth.Load(),
		LastChunkSize:           lastChunk,
	}
}

// Stats returns a snapshot of the engine's scheduling and autotune counters.
func (e *Engine[Req, Res, Tok]) Stats() Stats {
	if e == nil {
		return Stats{}
	}
	return Stats{
		PeakWidth:    e.peak.Load(),
		ScalarGroups: e.scalarGroups.Load(),
		BatchGroups:  e.batchGroups.Load(),
		SplitGroups:  e.splitGroups.Load(),
		AdmittedRows: e.admittedRows.Load(),
		HoLBackfills: e.holBackfills.Load(),
		Autotune:     e.AutotuneStats(),
	}
}

// SlotMemoryStatus returns the unified memory-decider status payload.
func (e *Engine[Req, Res, Tok]) SlotMemoryStatus() SlotMemoryStatus {
	if e == nil {
		return SlotMemoryStatus{}
	}
	if e.cfg.SlotMemoryStatus != nil {
		return e.cfg.SlotMemoryStatus()
	}
	if e.cfg.Ledger != nil {
		return SlotMemoryStatus{HeldBytes: e.cfg.Ledger.Snapshot().Total}
	}
	return SlotMemoryStatus{}
}

// ShedIdleSlots frees at least needBytes from idle, unpinned scalar slots in
// LRU order and returns the bytes freed.
func (e *Engine[Req, Res, Tok]) ShedIdleSlots(needBytes int64) int64 {
	if e == nil || e.cfg.ShedIdleSlots == nil {
		return 0
	}
	return e.cfg.ShedIdleSlots(needBytes)
}

// Close finishes in-flight cohort work, stops the run worker (if started), and
// releases cohort and scalar resources cleanly once on shutdown.
func (e *Engine[Req, Res, Tok]) Close() error {
	if e == nil {
		return nil
	}
	e.closeOnce.Do(func() {
		e.life.Lock()
		e.closed = true
		quit, done := e.quit, e.done
		e.life.Unlock()
		if quit != nil {
			close(quit)
		}
		e.senders.Wait()
		if e.started.Load() && done != nil {
			<-done
		}
		e.drainOnClose()
		if e.cfg.CloseCohorts != nil {
			e.cfg.CloseCohorts()
		}
		if e.cfg.CloseScalar != nil {
			e.closeErr = e.cfg.CloseScalar()
		}
	})
	return e.closeErr
}

// SplitByTokenBudget partitions row indices into sub-cohorts whose summed KV
// position reservations stay within maxCohortTokens, preserving row order
// within each bin. A row exceeding maxCohortTokens on its own is placed in its
// own singleton sub-cohort so the caller can route it to scalar fallback.
func SplitByTokenBudget(positions []int, maxCohortTokens int) [][]int {
	if len(positions) <= 1 || maxCohortTokens <= 0 {
		if len(positions) == 0 {
			return nil
		}
		all := make([]int, len(positions))
		for i := range all {
			all[i] = i
		}
		return [][]int{all}
	}
	type bin struct {
		rows  []int
		total int
	}
	var bins []bin
	for i, p := range positions {
		if p < 0 {
			p = 0
		}
		placed := false
		for b := range bins {
			if bins[b].total+p <= maxCohortTokens {
				bins[b].rows = append(bins[b].rows, i)
				bins[b].total += p
				placed = true
				break
			}
		}
		if !placed {
			bins = append(bins, bin{rows: []int{i}, total: p})
		}
	}
	out := make([][]int, len(bins))
	for i, b := range bins {
		out[i] = b.rows
	}
	return out
}
