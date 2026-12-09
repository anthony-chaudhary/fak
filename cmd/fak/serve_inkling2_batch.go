package main

import (
	"context"
	"errors"
	"fmt"
	"log"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/cohortbatch"
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/ggufload"
)

// Admission collects a cohort while arrivals keep coming within gap of each other,
// bounded by maxWait from the first arrival. A fixed short window closes before
// concurrent HTTP clients finish parsing, tokenizing and templating, splitting one
// burst into several narrow cohorts.
const (
	inkling2BatchGapDefault     = cohortbatch.DefaultGap
	inkling2BatchMaxWaitDefault = cohortbatch.DefaultMaxWait
	inkling2BatchDurationMax    = cohortbatch.MaxDuration
)

// inkling2SpecContendedCohortDefault is the resolved default for
// FAK_INKLING2_SPEC_CONTENDED_COHORT. It is off: the greedy-token parity between the
// one-row cohort and the spec scalar path is covered only by fake engines, and no GPU
// witness has run. When the default-on path is witnessed, flip it here, not per call
// site. Once on, it applies to every spec-active backend, not only CUDA.
const (
	inkling2SpecContendedCohortEnv     = "FAK_INKLING2_SPEC_CONTENDED_COHORT"
	inkling2SpecContendedCohortDefault = false
)

// inkling2SpecContendedCohort resolves FAK_INKLING2_SPEC_CONTENDED_COHORT once at
// engine construction: 1/on/true enable it, 0/off/false disable it, and an unset or
// unrecognised value keeps the default.
func inkling2SpecContendedCohort(lookup func(string) (string, bool)) bool {
	if lookup == nil {
		return inkling2SpecContendedCohortDefault
	}
	v, ok := lookup(inkling2SpecContendedCohortEnv)
	if !ok {
		return inkling2SpecContendedCohortDefault
	}
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "1", "on", "true":
		return true
	case "0", "off", "false":
		return false
	}
	return inkling2SpecContendedCohortDefault
}

// inkling2ServeBatchEnabled reads the explicit or backend-selected serving mode.
func inkling2ServeBatchEnabled(lookup func(string) (string, bool)) bool {
	v, _ := lookup("FAK_INKLING2_SERVE_BATCH")
	return v == "1"
}

func inkling2EnvOptOut(lookup func(string) (string, bool), key string) bool {
	v, ok := lookup(key)
	if !ok {
		return false
	}
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "0", "false", "off":
		return true
	}
	return false
}

// inkling2CUDAPrefillReady reports whether be can run CUDA cohort batching out of
// the box (batch device + ready f16 KV prefill, independent of sm_120f W4A4).
func inkling2CUDAPrefillReady(be compute.Backend, lookup func(string) (string, bool)) bool {
	cuda, ok := be.(interface {
		compute.Inkling2BatchDevice
		compute.Inkling2PrefillHalfKV
	})
	if !ok {
		return false
	}
	for _, key := range []string{
		"FAK_INKLING2_SERVE_BATCH", "FAK_INKLING2_BATCHED_PREFILL",
		"FAK_INKLING2_COHORT_PREFILL", "FAK_INKLING2_BATCH_SEQOPS",
	} {
		if inkling2EnvOptOut(lookup, key) {
			return false
		}
	}
	if value, set := lookup("FAK_INKLING2_COHORT_PREFILL_KV"); set {
		switch strings.ToLower(strings.TrimSpace(value)) {
		case "f16", "fp16", "fp8", "e4m3", "e4m3fn", "nvfp4", "fp4", "e2m1":
		default:
			return false
		}
	}
	return cuda.Ink2PHalfKVReady() == nil
}

// inkling2CUDAPrefillW4A4Active reports whether sm_120f NVFP4 W4A4 prefill is
// active for startup reporting; its absence does not disable cohort concurrency.
func inkling2CUDAPrefillW4A4Active(be compute.Backend, lookup func(string) (string, bool)) bool {
	if inkling2EnvOptOut(lookup, "FAK_INKLING2_PREFILL_NVFP4_W4A4") {
		return false
	}
	w4, ok := be.(interface{ Ink2PNVFP4W4A4Available() bool })
	return ok && w4.Ink2PNVFP4W4A4Available()
}

// inkling2CUDAPrefillKernelLabel reports whether native W4A4 NVFP4 prefill is active
// or whether prefill falls back to Q8/dense kernels.
func inkling2CUDAPrefillKernelLabel(be compute.Backend, lookup func(string) (string, bool)) string {
	if lookup != nil && inkling2EnvOptOut(lookup, "FAK_INKLING2_PREFILL_NVFP4_W4A4") {
		return "q8/dense prefill"
	}
	if w4a4, ok := be.(interface{ Ink2PNVFP4W4A4Available() bool }); ok && w4a4.Ink2PNVFP4W4A4Available() {
		return "w4a4 nvfp4 prefill"
	}
	return "q8/dense prefill"
}

func inkling2InheritedBatchKV(lookup func(string) (string, bool)) (string, bool) {
	if lookup == nil {
		return "", false
	}
	v, ok := lookup("FAK_INKLING2_KV")
	if !ok {
		return "", false
	}
	switch norm := strings.ToLower(strings.TrimSpace(v)); norm {
	case "f32", "fp32", "f16", "fp16", "fp8", "e4m3", "e4m3fn", "nvfp4", "fp4", "e2m1":
		return norm, true
	default:
		return "", false
	}
}

func inkling2AsyncEmitEnabled(lookup func(string) (string, bool)) bool {
	if lookup == nil {
		return true
	}
	return !inkling2EnvOptOut(lookup, "FAK_INKLING2_ASYNC_EMIT")
}

func inkling2CUDAPrefillDefaults(lookup func(string) (string, bool)) func(string) (string, bool) {
	return func(key string) (string, bool) {
		if value, set := lookup(key); set {
			return value, true
		}
		switch key {
		case "FAK_INKLING2_SERVE_BATCH":
			return "1", true
		case "FAK_INKLING2_BATCH_KV", "FAK_INKLING2_COHORT_PREFILL_KV":
			if kv, ok := inkling2InheritedBatchKV(lookup); ok {
				return kv, true
			}
			return "f16", true
		case "FAK_INKLING2_BATCH_GAP":
			return "25ms", true
		case "FAK_INKLING2_BATCH_WAIT":
			return "75ms", true
		case "FAK_INKLING2_BATCH_PREFIX_CACHE_MIB":
			return "16384", true
		case "FAK_INKLING2_PREFIX_SLOTS":
			return strconv.Itoa(inkling2PrefixSlotsMax), true
		case "FAK_INKLING2_HOL_BACKFILL_MAX":
			return "4", true
		case "FAK_INKLING2_SPEC_CONTENDED_COHORT":
			return "1", true
		case "FAK_INKLING2_COHORT_SHARED_PREFIX":
			return "64", true
		default:
			return "", false
		}
	}
}

func inkling2BatchDurationEnv(lookup func(string) (string, bool), name string, def time.Duration) (time.Duration, error) {
	v, ok := lookup(name)
	if !ok {
		return def, nil
	}
	return cohortbatch.ParseDurationBounded(name, v, def, inkling2BatchDurationMax)
}

// inkling2Clock is injected so admission timing is testable without real sleeps.
type inkling2Clock = cohortbatch.Clock

type inkling2RealClock = cohortbatch.RealClock

type inkling2Admission struct {
	gap, maxWait time.Duration
	max          int
	clock        inkling2Clock
}

func inkling2AdmissionFromEnv(lookup func(string) (string, bool)) (inkling2Admission, error) {
	gap, err := inkling2BatchDurationEnv(lookup, "FAK_INKLING2_BATCH_GAP", inkling2BatchGapDefault)
	if err != nil {
		return inkling2Admission{}, err
	}
	wait, err := inkling2BatchDurationEnv(lookup, "FAK_INKLING2_BATCH_WAIT", inkling2BatchMaxWaitDefault)
	if err != nil {
		return inkling2Admission{}, err
	}
	rows, err := inkling2ServeBatchRows(lookup)
	if err != nil {
		return inkling2Admission{}, err
	}
	return inkling2Admission{gap: gap, maxWait: wait, max: rows, clock: inkling2RealClock{}}, nil
}

// inkling2ServeBatchRowsEnv bounds the cohort width; collection never gathers more
// rows than this, and a running cohort only admits into a finished row's slot.
const inkling2ServeBatchRowsEnv = "FAK_INKLING2_SERVE_BATCH_ROWS"

// inkling2ServeBatchRows is FAK_INKLING2_SERVE_BATCH_ROWS in [1, Inkling2LoopMaxBatch];
// unset is the widest cohort the forward serves.
func inkling2ServeBatchRows(lookup func(string) (string, bool)) (int, error) {
	v, ok := lookup(inkling2ServeBatchRowsEnv)
	if v = strings.TrimSpace(v); !ok || v == "" {
		return ggufload.Inkling2LoopMaxBatch, nil
	}
	n, err := strconv.Atoi(v)
	if err != nil || n < 1 || n > ggufload.Inkling2LoopMaxBatch {
		return 0, fmt.Errorf("%s=%q must be a row count in [1, %d]", inkling2ServeBatchRowsEnv, v, ggufload.Inkling2LoopMaxBatch)
	}
	return n, nil
}

// collect grows a cohort from first until the queue goes quiet for gap, the
// cohort reaches max, maxWait elapses since collection began, or the queue closes.
// The deadline starts at collection, not arrival: requests that queued behind the
// previous cohort are already waiting and must still be gathered. A row whose
// caller has already gone is answered here and never takes a slot, so it is never
// prefilled; a nil result means no live row was collected.
func (a inkling2Admission) collect(first *inkling2QueuedRequest, queue <-chan *inkling2QueuedRequest) []*inkling2QueuedRequest {
	return cohortbatch.Collect(
		cohortbatch.AdmissionConfig{Gap: a.gap, MaxWait: a.maxWait, MaxWidth: a.max, Clock: a.clock},
		first,
		queue,
		inkling2RowLive,
	)
}

func (a inkling2Admission) collectInflight(first *inkling2QueuedRequest, queue <-chan *inkling2QueuedRequest, inflight func() int64) []*inkling2QueuedRequest {
	if inflight == nil {
		return a.collect(first, queue)
	}
	if !inkling2RowLive(first) {
		return nil
	}
	clk := a.clock
	if clk == nil {
		clk = inkling2RealClock{}
	}
	maxW := a.max
	if maxW <= 0 {
		maxW = 1
	}
	group := []*inkling2QueuedRequest{first}
	deadline := clk.Now().Add(a.maxWait)
	for len(group) < maxW {
		select {
		case r, ok := <-queue:
			if !ok {
				return group
			}
			if inkling2RowLive(r) {
				group = append(group, r)
			}
			continue
		default:
		}
		if n := inflight(); n > 0 && int64(len(group)) >= n {
			return group
		}
		wait := min(a.gap, deadline.Sub(clk.Now()))
		if wait <= 0 {
			break
		}
		fire, stop := clk.After(wait)
		select {
		case r, ok := <-queue:
			stop()
			if !ok {
				return group
			}
			if inkling2RowLive(r) {
				group = append(group, r)
			}
		case <-fire:
			return group
		}
	}
	return group
}

// inkling2RowLive reports whether the row's caller still waits. A row whose caller
// has gone is completed with the context error; done is buffered and the send is
// non-blocking, so no reader is ever needed.
func inkling2RowLive(r *inkling2QueuedRequest) bool {
	if r.ctx == nil || r.ctx.Err() == nil {
		return true
	}
	select {
	case r.done <- inkling2QueuedResult{err: r.ctx.Err()}:
	default:
	}
	return false
}

type inkling2QueuedRequest struct {
	entered time.Time
	ctx     context.Context
	prompt  []int
	maxNew  int
	stops   map[int]bool
	sample  func([]float32) (int, error)
	draft   agent.Inkling2LoopDrafter
	sink    *inkling2RowSink
	done    chan inkling2QueuedResult
}

// inkling2RowSink is the worker's only path to a caller's emit. Generate closes it
// before returning early, and close waits out an emit in flight, so the worker can
// never call emit after its caller has returned.
const inkling2RowSinkBuf = 64

type inkling2RowSink struct {
	mu       sync.Mutex
	inner    *cohortbatch.RowSink[int]
	emit     func(int) bool
	async    bool
	started  bool
	closed   bool
	draining bool
	stopped  atomic.Bool
	ch       chan int
	eof      chan struct{}
	cancel   chan struct{}
	done     chan struct{}
}

func (s *inkling2RowSink) consume() {
	defer close(s.done)
	for {
		select {
		case <-s.cancel:
			return
		default:
		}
		select {
		case <-s.cancel:
			return
		case id := <-s.ch:
			if !s.stopped.Load() && !s.emit(id) {
				s.stopped.Store(true)
			}
		case <-s.eof:
			for {
				select {
				case <-s.cancel:
					return
				default:
				}
				select {
				case id := <-s.ch:
					if !s.stopped.Load() && !s.emit(id) {
						s.stopped.Store(true)
					}
				default:
					return
				}
			}
		}
	}
}

func (s *inkling2RowSink) enableAsync() {
	s.mu.Lock()
	if !s.started && !s.closed && !s.draining && s.inner == nil {
		s.async = true
	}
	s.mu.Unlock()
}

func (s *inkling2RowSink) send(id int) bool {
	if s.stopped.Load() {
		return false
	}
	s.mu.Lock()
	if !s.async {
		if s.inner == nil {
			s.inner = cohortbatch.NewRowSink(s.emit)
		}
		inner := s.inner
		s.mu.Unlock()
		return inner.Send(id)
	}
	if s.closed || s.draining || s.emit == nil {
		s.mu.Unlock()
		return false
	}
	if !s.started {
		s.ch = make(chan int, inkling2RowSinkBuf)
		s.eof = make(chan struct{})
		s.cancel = make(chan struct{})
		s.done = make(chan struct{})
		s.started = true
		go s.consume()
	}
	select {
	case s.ch <- id:
		s.mu.Unlock()
		return true
	default:
	}
	ch, cancel := s.ch, s.cancel
	s.mu.Unlock()
	select {
	case ch <- id:
		return !s.stopped.Load()
	case <-cancel:
		return false
	}
}

func (s *inkling2RowSink) drain() bool {
	s.mu.Lock()
	if !s.async {
		s.mu.Unlock()
		return s.stopped.Load()
	}
	if !s.started || s.closed {
		s.draining = true
		s.mu.Unlock()
		return s.stopped.Load()
	}
	if !s.draining {
		s.draining = true
		close(s.eof)
	}
	done := s.done
	s.mu.Unlock()
	<-done
	return s.stopped.Load()
}

func (s *inkling2RowSink) close() {
	s.mu.Lock()
	if !s.async {
		if s.inner == nil {
			s.inner = cohortbatch.NewRowSink(s.emit)
		}
		inner := s.inner
		s.mu.Unlock()
		inner.Close()
		return
	}
	if s.closed {
		done := s.done
		s.mu.Unlock()
		if done != nil {
			<-done
		}
		return
	}
	s.closed = true
	if !s.started {
		s.mu.Unlock()
		return
	}
	close(s.cancel)
	done := s.done
	s.mu.Unlock()
	<-done
}

type inkling2QueuedResult struct {
	gen agent.Inkling2LoopGeneration
	err error
}

type inkling2ScalarGenerate func(context.Context, []int, int, map[int]bool, func(int) bool) (agent.Inkling2LoopGeneration, error)
type inkling2ScalarGenerateLogits func(context.Context, []int, int, map[int]bool, func([]float32) (int, error), func(int) bool) (agent.Inkling2LoopGeneration, error)
type inkling2ScalarGenerateDraft func(context.Context, []int, int, map[int]bool, func([]float32) (int, error), agent.Inkling2LoopDrafter, func(int) bool) (agent.Inkling2LoopGeneration, error)
type inkling2BatchGenerate func([]ggufload.Inkling2LoopBatchRequest) ([]ggufload.Inkling2LoopBatchResult, error)

// inkling2BatchAdmitting runs a cohort that takes queued requests into the slots of
// rows that finish: admit is polled at each boundary and returns the next request that
// fits the cohort, if one is waiting.
type inkling2BatchAdmitting func([]ggufload.Inkling2LoopBatchRequest, func(int) (ggufload.Inkling2LoopBatchRequest, bool)) ([]ggufload.Inkling2LoopBatchResult, error)

// inkling2LoopBatchEngine owns the only GPU executor: a lone admission runs the
// scalar engine, a wider cohort shares one row-batched greedy forward.
type inkling2LoopBatchEngine struct {
	admission            inkling2Admission
	contextTokens        int
	queue                chan *inkling2QueuedRequest
	peak                 atomic.Int32
	scalarGroups         atomic.Uint64
	batchGroups          atomic.Uint64
	scalarGenerate       inkling2ScalarGenerate
	scalarGenerateLogits inkling2ScalarGenerateLogits
	scalarGenerateDraft  inkling2ScalarGenerateDraft
	batchGenerate        inkling2BatchGenerate
	// batchAdmitting, when set, runs cohorts with admission instead of batchGenerate.
	batchAdmitting inkling2BatchAdmitting
	// pending is the first queued request a running cohort could not fit: it is the
	// next cohort's first row. Only the run worker touches it.
	pending *inkling2QueuedRequest
	// deferred holds non-fitting requests seen behind pending during bounded HoL
	// backfill, preserving arrival order. Only the run worker touches it.
	deferred []*inkling2QueuedRequest
	// holBackfillMax bounds how many short requests may backfill finished slots while
	// an oversized pending request waits (default 2; 0 disables).
	holBackfillMax int
	// admittedRows counts requests that joined a running cohort.
	admittedRows atomic.Uint64
	// split partitions a cohort by each row's len(prompt)+maxNew into sub-cohorts that
	// fit device memory; nil runs every collected group as one cohort.
	split func(positions []int) ([][]int, error)
	// fitsMultiRow reports whether a single request needing positions tokens fits a C>=2
	// cohort at chunk>=128; when false, it routes directly to runScalar.
	fitsMultiRow func(positions int) bool
	// splitGroups counts cohorts split for memory, up front or after a refusal.
	splitGroups atomic.Uint64
	// releaseArenas frees the cached cohort arenas, keeping the weight binding, so
	// a lone request's scalar session does not have to fit beside the widest
	// cohort's KV. arenasCached is touched only by the run worker.
	releaseArenas func()
	arenasCached  bool
	trace         bool
	// loneCohort serves a lone request as a one-row cohort rather than on the
	// serialized engine, so it reads and feeds the cohorts' cross-request prefix store
	loneCohort               bool
	setPrefixStoreTenantSalt func(string)
	// prefixStats reads the prefix store's counters for the trace; nil when it is off
	prefixStats func() ggufload.Inkling2PrefixStoreStats
	// ledger is the unified byte ledger shared across slots, cohort arenas, and prefix store.
	ledger *inkling2ByteLedger
	// evictIdleSlots sheds unpinned scalar slots in LRU order before cohort admission.
	evictIdleSlots func(needBytes int64) int
	// shedIdleSlots sheds at least needBytes from unpinned scalar slots in LRU order.
	shedIdleSlots func(needBytes int64) int64
	// slotMemoryStatus reports the unified memory-decider status payload.
	slotMemoryStatus func() Inkling2SlotMemoryStatus
	// cohortArenaBytes reports bytes currently held by cached cohort arenas.
	cohortArenaBytes func() int64
	// lastArenaBytes is the last observed cohort arena footprint, used as the
	// admission estimate when the arenas were released. Run worker only.
	lastArenaBytes int64
	// initialDecodeHeadroom caps the upfront per-row decode KV reservation; 0 reserves full maxNew.
	initialDecodeHeadroom int
	// autotune observability counters
	chunkStepdowns      atomic.Uint64
	c1LongCtxFallbacks  atomic.Uint64
	lastCohortWidth     atomic.Int64
	lastChunkSize       atomic.Int64
	cohortAutotuneStats func() ggufload.Inkling2CohortAutotuneStats
	prefixHitWatch      inkling2PrefixHitWatch
	specActive          bool
	// specContendedCohort routes a lone greedy row under spec to a one-row cohort
	// while other work waits, so later arrivals can be admitted beside it. Resolved
	// once in newInkling2LoopBatchEngine; false in newInkling2LoopBatchEngineWith.
	specContendedCohort bool
	asyncEmit           bool
	batchSpecActive     bool
	cohortsSetServeSpec func(*ggufload.Inkling2ServeSpec)
	cohortsSpecStats    func() ggufload.Inkling2SpecStats
	// checkpointUnavailable reads the scalar lane's swallowed-checkpoint count; nil when unset.
	checkpointUnavailable func() uint64
	// inflightRequests reports the server's active HTTP request count; when <= 1
	// and the engine queues are empty, a lone arrival skips the admission gap.
	inflightRequests func() int64
	scalarOpen       inkling2LoopSessionOpener
	scalarClose      func() error
	scalarDropSlots  func() error
	cohortsClose     func()
	life             sync.Mutex
	closed           bool
	quit             chan struct{}
	done             chan struct{}
	senders          sync.WaitGroup
	closeOnce        sync.Once
	closeErr         error
}

// Inkling2AutotuneStats captures live cohort/autotune counters from an
// inkling2LoopBatchEngine.
type Inkling2AutotuneStats = cohortbatch.AutotuneStats

// CheckpointUnavailableTotal reports checkpoints the scalar lane swallowed as
// unavailable; zero when the scalar lane is not wired.
func (e *inkling2LoopBatchEngine) CheckpointUnavailableTotal() uint64 {
	if e == nil || e.checkpointUnavailable == nil {
		return 0
	}
	return e.checkpointUnavailable()
}

// AutotuneStats returns a snapshot of the batch engine's autotune counters.
func (e *inkling2LoopBatchEngine) AutotuneStats() Inkling2AutotuneStats {
	if e == nil {
		return Inkling2AutotuneStats{}
	}
	stepdowns := e.chunkStepdowns.Load()
	lastChunk := e.lastChunkSize.Load()
	if e.cohortAutotuneStats != nil {
		cs := e.cohortAutotuneStats()
		stepdowns += cs.ChunkStepdownsTotal
		if cs.LastChunkSize > 0 {
			lastChunk = cs.LastChunkSize
		}
	}
	return Inkling2AutotuneStats{
		ChunkStepdownsTotal:     stepdowns,
		C1LongCtxFallbacksTotal: e.c1LongCtxFallbacks.Load(),
		LastCohortWidth:         e.lastCohortWidth.Load(),
		LastChunkSize:           lastChunk,
	}
}

var (
	_ agent.Inkling2LoopGenerator      = (*inkling2LoopBatchEngine)(nil)
	_ agent.Inkling2LoopLogitGenerator = (*inkling2LoopBatchEngine)(nil)
	_ agent.Inkling2LoopDraftGenerator = (*inkling2LoopBatchEngine)(nil)
)

// inkling2ConfigSanityWarnings returns startup warnings when KV prefix caching
// is disabled or misconfigured for multi-turn agentic workloads.
func inkling2ConfigSanityWarnings(lookup func(string) (string, bool), batchEnabled bool, prefixReuse inkling2PrefixReuseMode) []string {
	var warnings []string
	if prefixReuse == inkling2PrefixReuseOff {
		warnings = append(warnings, "WARNING: prefix reuse is disabled (FAK_INKLING2_PREFIX_REUSE=0)")
	}
	if batchEnabled {
		v := ""
		if lookup != nil {
			v, _ = lookup("FAK_INKLING2_BATCH_PREFIX_CACHE_MIB")
		}
		v = strings.TrimSpace(v)
		if v == "0" {
			warnings = append(warnings, "WARNING: batch prefix cache is disabled (FAK_INKLING2_BATCH_PREFIX_CACHE_MIB=0); multi-turn prompts will re-prefill from scratch")
		}
	}
	return warnings
}

type inkling2PrefixHitWatch struct {
	mu    sync.Mutex
	inner cohortbatch.PrefixHitWatch
}

// observe tracks consecutive large prompts (>=4096 tokens) with zero cached
// prefix tokens and emits a rate-limited red-flag alert on the 2nd miss and
// every 10th miss thereafter.
func (w *inkling2PrefixHitWatch) observe(promptTokens, cachedTokens int, cacheEnabled bool) string {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.inner.Hint == "" {
		w.inner.Hint = "default multi-turn usage is re-prefilling every turn from scratch; check FAK_INKLING2_BATCH_PREFIX_CACHE_MIB, FAK_INKLING2_PREFIX_REUSE, or dynamic prompt/tool jitter"
	}
	return w.inner.Observe(promptTokens, cachedTokens, cacheEnabled)
}

const (
	inkling2HoLBackfillMaxDefault = cohortbatch.DefaultHoLBackfillMax
	inkling2HoLBackfillMaxEnv     = "FAK_INKLING2_HOL_BACKFILL_MAX"
)

func inkling2HoLBackfillMax(lookup func(string) (string, bool)) int {
	if lookup == nil {
		return inkling2HoLBackfillMaxDefault
	}
	v, ok := lookup(inkling2HoLBackfillMaxEnv)
	if !ok || strings.TrimSpace(v) == "" {
		return inkling2HoLBackfillMaxDefault
	}
	n, err := strconv.Atoi(strings.TrimSpace(v))
	if err != nil || n < 0 {
		return inkling2HoLBackfillMaxDefault
	}
	return n
}

type inkling2CohortSpecSetter interface {
	SetServeSpec(*ggufload.Inkling2ServeSpec)
}

type inkling2CohortSpecStatsProvider interface {
	BatchSpecStats() ggufload.Inkling2SpecStats
}

func (e *inkling2LoopBatchEngine) setServeSpec(spec *ggufload.Inkling2ServeSpec) bool {
	if e == nil || spec == nil || !spec.Active() || e.cohortsSetServeSpec == nil {
		return false
	}
	e.cohortsSetServeSpec(spec)
	e.batchSpecActive = true
	return true
}

func (e *inkling2LoopBatchEngine) BatchSpecStats() ggufload.Inkling2SpecStats {
	if e == nil || e.cohortsSpecStats == nil {
		return ggufload.Inkling2SpecStats{}
	}
	return e.cohortsSpecStats()
}

// newInkling2LoopBatchEngine keeps one cohort state for the engine's life: the run
// worker is its only user.
func newInkling2LoopBatchEngine(scalar inkling2ScalarGenerate, model *ggufload.Inkling2LoopModel, backend compute.Backend, adm inkling2Admission, contextTokens int, lookup func(string) (string, bool)) *inkling2LoopBatchEngine {
	if contextTokens <= 0 {
		contextTokens = ggufload.Inkling2LoopResidentContext
	}
	cohorts := ggufload.NewInkling2LoopCohortsWithLookup(model, backend, lookup)
	cohorts.SetMaxContext(contextTokens)
	e := newInkling2LoopBatchEngineWith(scalar, cohorts.Generate, adm, contextTokens)
	e.initialDecodeHeadroom = ggufload.Inkling2InitialDecodeHeadroom(lookup)
	e.holBackfillMax = inkling2HoLBackfillMax(lookup)
	e.specContendedCohort = inkling2SpecContendedCohort(lookup)
	e.asyncEmit = inkling2AsyncEmitEnabled(lookup)
	_, capBytes := inkling2PrefixCacheFromEnvWithDevice(lookup, inkling2BackendDeviceBytes(backend))
	e.ledger = newInkling2ByteLedger(capBytes)
	e.releaseArenas = cohorts.ReleaseArenas
	e.cohortArenaBytes = cohorts.ArenaBytes
	e.batchAdmitting = cohorts.GenerateAdmitting
	e.split = cohorts.Split
	e.fitsMultiRow = cohorts.FitsMultiRow
	e.cohortAutotuneStats = cohorts.AutotuneStats
	e.cohortsClose = cohorts.Close
	if setter, ok := any(cohorts).(inkling2CohortSpecSetter); ok {
		e.cohortsSetServeSpec = setter.SetServeSpec
	}
	if provider, ok := any(cohorts).(inkling2CohortSpecStatsProvider); ok {
		e.cohortsSpecStats = provider.BatchSpecStats
	}
	if on, _ := cohorts.UsePrefixStore(lookup); on {
		e.loneCohort = true
		if setter, ok := any(cohorts).(interface{ SetPrefixStoreTenantSalt(string) }); ok {
			e.setPrefixStoreTenantSalt = setter.SetPrefixStoreTenantSalt
		}
		e.prefixStats = cohorts.PrefixStats
	}
	if v, _ := lookup("FAK_INKLING2_TRACE"); v == "1" {
		e.trace = true
	}
	go e.run()
	return e
}

func newInkling2LoopBatchEngineWith(scalar inkling2ScalarGenerate, batch inkling2BatchGenerate, adm inkling2Admission, contextTokens int) *inkling2LoopBatchEngine {
	return &inkling2LoopBatchEngine{
		admission: adm, contextTokens: contextTokens,
		queue:                 make(chan *inkling2QueuedRequest, adm.max),
		quit:                  make(chan struct{}),
		done:                  make(chan struct{}),
		scalarGenerate:        scalar,
		batchGenerate:         batch,
		initialDecodeHeadroom: ggufload.Inkling2InitialDecodeHeadroomDefault,
		holBackfillMax:        inkling2HoLBackfillMaxDefault,
	}
}

// SerializesGPUAccess lets the planner admit concurrent turns: the single run
// worker is the serialization boundary.
func (*inkling2LoopBatchEngine) SerializesGPUAccess() bool { return true }

func (e *inkling2LoopBatchEngine) Generate(ctx context.Context, prompt []int, maxNew int, stops map[int]bool, emit func(int) bool) (agent.Inkling2LoopGeneration, error) {
	return e.enqueue(ctx, prompt, maxNew, stops, nil, nil, emit)
}

// GenerateLogits serves non-greedy sampled turns through the serialized scalar
// logit path so sampling parameters (temperature, top_p, seed, penalties) are
// honored without racing the greedy cohort executor.
func (e *inkling2LoopBatchEngine) GenerateLogits(ctx context.Context, prompt []int, maxNew int, stops map[int]bool, sample func([]float32) (int, error), emit func(int) bool) (agent.Inkling2LoopGeneration, error) {
	return e.enqueue(ctx, prompt, maxNew, stops, sample, nil, emit)
}

// GenerateDraft serves forced-draft grammar turns through the serialized scalar
// engine so deterministic spans advance via batched Prefill.
func (e *inkling2LoopBatchEngine) GenerateDraft(ctx context.Context, prompt []int, maxNew int, stops map[int]bool, sample func([]float32) (int, error), draft agent.Inkling2LoopDrafter, emit func(int) bool) (agent.Inkling2LoopGeneration, error) {
	return e.enqueue(ctx, prompt, maxNew, stops, sample, draft, emit)
}

func (e *inkling2LoopBatchEngine) enqueue(ctx context.Context, prompt []int, maxNew int, stops map[int]bool, sample func([]float32) (int, error), draft agent.Inkling2LoopDrafter, emit func(int) bool) (agent.Inkling2LoopGeneration, error) {
	if ctx == nil || len(prompt) == 0 || maxNew <= 0 || emit == nil || len(prompt)+maxNew-1 > e.contextTokens {
		return agent.Inkling2LoopGeneration{}, fmt.Errorf("inkling2 batch queue: invalid request")
	}
	if err := ctx.Err(); err != nil {
		return agent.Inkling2LoopGeneration{}, err
	}
	e.life.Lock()
	if e.closed {
		e.life.Unlock()
		return agent.Inkling2LoopGeneration{}, errInkling2LoopEngineClosed
	}
	quit := e.quit
	e.senders.Add(1)
	e.life.Unlock()
	r := &inkling2QueuedRequest{entered: e.admission.clock.Now(), ctx: ctx, prompt: append([]int(nil), prompt...), maxNew: maxNew, stops: stops,
		sample: sample, draft: draft, sink: &inkling2RowSink{emit: emit}, done: make(chan inkling2QueuedResult, 1)}
	queued := false
	select {
	case e.queue <- r:
		queued = true
	case <-quit:
	case <-ctx.Done():
		e.senders.Done()
		return agent.Inkling2LoopGeneration{}, ctx.Err()
	}
	e.senders.Done()
	if !queued {
		return agent.Inkling2LoopGeneration{}, errInkling2LoopEngineClosed
	}
	select {
	case result := <-r.done:
		if result.err == nil {
			if alert := e.prefixHitWatch.observe(len(prompt), result.gen.CachedPromptTokens, e.loneCohort); alert != "" {
				log.Printf("fak serve: %s", alert)
			}
		}
		return result.gen, result.err
	case <-ctx.Done():
		// the worker retires the row at its next step; closing the sink lets the
		// caller go now without the worker ever reaching emit again
		r.sink.close()
		select {
		case result := <-r.done:
			return result.gen, result.err
		default:
			return agent.Inkling2LoopGeneration{}, ctx.Err()
		}
	}
}

// run serves cohorts in arrival order. A request a running cohort could not fit is
// the next cohort's first row, ahead of anything still queued.
func (e *inkling2LoopBatchEngine) run() {
	defer func() {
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
		var first *inkling2QueuedRequest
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
		var group []*inkling2QueuedRequest
		if e.pending == nil && len(e.deferred) == 0 {
			if len(e.queue) == 0 && e.inflightRequests != nil && e.inflightRequests() <= 1 {
				if inkling2RowLive(first) {
					group = []*inkling2QueuedRequest{first}
				}
			} else {
				group = e.admission.collectInflight(first, e.queue, e.inflightRequests)
			}
		} else {
			group = e.admission.collect(first, e.queue)
		}
		if len(group) > 0 {
			e.execute(group)
		}
	}
}

func (e *inkling2LoopBatchEngine) drainOnClose() {
	failQueued := func(r *inkling2QueuedRequest) {
		if r == nil {
			return
		}
		select {
		case r.done <- inkling2QueuedResult{err: errInkling2LoopEngineClosed}:
		default:
		}
	}
	failQueued(e.pending)
	e.pending = nil
	for _, r := range e.deferred {
		failQueued(r)
	}
	e.deferred = nil
	if e.queue == nil {
		return
	}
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

func (e *inkling2LoopBatchEngine) execute(group []*inkling2QueuedRequest) {
	// The worker goroutine sits outside net/http's per-handler recovery, so a
	// panic here would kill the server; fail the cohort instead. done has a
	// one-slot buffer, so the non-blocking send skips rows already answered.
	// owned grows as a running cohort admits rows, so a panic answers those too.
	owned := group
	defer func() {
		if p := recover(); p != nil {
			err := fmt.Errorf("inkling2 batch worker panic: %v", p)
			for _, r := range owned {
				if r.sink != nil {
					r.sink.close()
				}
				select {
				case r.done <- inkling2QueuedResult{err: err}:
				default:
				}
			}
		}
	}()
	e.observePeak(len(group))
	if e.trace {
		now := e.admission.clock.Now()
		waits := make([]int64, len(group))
		for i, r := range group {
			waits[i] = now.Sub(r.entered).Nanoseconds()
		}
		fmt.Fprintf(os.Stderr, "inkling2.admission width=%d queue_wait_ns=%v\n", len(group), waits)
	}
	// Non-greedy sampled and forced-draft turns run on the serialized scalar
	// path; greedy turns continue through the row-batched cohort path.
	var greedy []*inkling2QueuedRequest
	for _, r := range group {
		if r.sample != nil || r.draft != nil {
			e.runScalar(r)
			continue
		}
		greedy = append(greedy, r)
	}
	if len(greedy) == 0 {
		return
	}
	for _, tg := range splitByTenantSalt(greedy) {
		if len(tg) == 1 && e.shouldRunScalarLone(tg[0]) {
			if e.loneCohort && !e.specActive && e.fitsMultiRow != nil {
				e.c1LongCtxFallbacks.Add(1)
			}
			e.runScalar(tg[0])
			continue
		}
		if e.specActive && e.scalarDropSlots != nil {
			if err := e.scalarDropSlots(); err != nil {
				for _, r := range tg {
					r.done <- inkling2QueuedResult{err: err}
				}
				continue
			}
		}
		for _, g := range e.splitGroup(tg) {
			e.runGroup(g, &owned, len(tg) == 1)
		}
	}
}

func splitByTenantSalt(group []*inkling2QueuedRequest) [][]*inkling2QueuedRequest {
	if len(group) <= 1 {
		return [][]*inkling2QueuedRequest{group}
	}
	firstSalt := inkling2TenantSaltFromContext(group[0].ctx)
	allSame := true
	for _, r := range group[1:] {
		if inkling2TenantSaltFromContext(r.ctx) != firstSalt {
			allSame = false
			break
		}
	}
	if allSame {
		return [][]*inkling2QueuedRequest{group}
	}
	var order []string
	buckets := make(map[string][]*inkling2QueuedRequest)
	for _, r := range group {
		salt := inkling2TenantSaltFromContext(r.ctx)
		if _, ok := buckets[salt]; !ok {
			order = append(order, salt)
		}
		buckets[salt] = append(buckets[salt], r)
	}
	out := make([][]*inkling2QueuedRequest, 0, len(order))
	for _, salt := range order {
		out = append(out, buckets[salt])
	}
	return out
}

func (e *inkling2LoopBatchEngine) shouldRunScalarLone(r *inkling2QueuedRequest) bool {
	if !e.loneCohort {
		return true
	}
	if e.specActive {
		if e.prefixStats != nil && len(r.prompt) >= 64 && e.prefixStats().Entries > 0 {
			if e.fitsMultiRow != nil {
				pos := ggufload.Inkling2InitialReservePositions(len(r.prompt), r.maxNew, e.initialDecodeHeadroom)
				if e.fitsMultiRow(pos) {
					return false
				}
			} else {
				return false
			}
		}
		// Under spec an uncontended lone greedy row keeps the spec scalar path. With
		// other work waiting it runs as a one-row cohort, so arrivals behind it are not
		// serialized behind a whole spec decode.
		// execute routes only greedy rows here, so the sample and draft checks are defensive.
		return !(e.specContendedCohort && r.sample == nil && r.draft == nil && e.contended())
	}
	if e.fitsMultiRow != nil {
		pos := ggufload.Inkling2InitialReservePositions(len(r.prompt), r.maxNew, e.initialDecodeHeadroom)
		return !e.fitsMultiRow(pos)
	}
	return false
}

// contended reports whether other greedy or non-greedy work waits behind the request
// being executed. The run worker is the only reader of pending and deferred, and
// len on the queue channel is safe from any goroutine.
func (e *inkling2LoopBatchEngine) contended() bool {
	return e.pending != nil || len(e.deferred) > 0 || len(e.queue) > 0
}

// runScalar serves one row on the serialized engine, beside the weight binding only.
func (e *inkling2LoopBatchEngine) runScalar(r *inkling2QueuedRequest) {
	if r.ctx != nil {
		if err := r.ctx.Err(); err != nil {
			r.done <- inkling2QueuedResult{err: err}
			return
		}
	}
	e.scalarGroups.Add(1)
	e.lastCohortWidth.Store(1)
	if e.arenasCached && e.releaseArenas != nil {
		e.releaseArenas()
	}
	e.arenasCached = false
	if e.ledger != nil {
		e.ledger.Delete("cohort_arena")
	}
	var (
		gen agent.Inkling2LoopGeneration
		err error
	)
	if r.draft != nil && e.scalarGenerateDraft != nil {
		gen, err = e.scalarGenerateDraft(r.ctx, r.prompt, r.maxNew, r.stops, r.sample, r.draft, r.sink.send)
	} else if r.sample != nil && e.scalarGenerateLogits != nil {
		gen, err = e.scalarGenerateLogits(r.ctx, r.prompt, r.maxNew, r.stops, r.sample, r.sink.send)
	} else {
		if r.sample != nil {
			fmt.Fprintln(os.Stderr, "fak serve: inkling2_loop batch: non-greedy sampling requested without logit generator; falling back to greedy")
		}
		gen, err = e.scalarGenerate(r.ctx, r.prompt, r.maxNew, r.stops, r.sink.send)
	}
	gen.Width = 1
	r.done <- inkling2QueuedResult{gen: gen, err: err}
}

// SlotMemoryStatus returns the unified memory-decider status payload.
func (e *inkling2LoopBatchEngine) SlotMemoryStatus() Inkling2SlotMemoryStatus {
	if e == nil {
		return Inkling2SlotMemoryStatus{}
	}
	if e.slotMemoryStatus != nil {
		return e.slotMemoryStatus()
	}
	if e.ledger != nil {
		return Inkling2SlotMemoryStatus{HeldBytes: e.ledger.Snapshot().Total}
	}
	return Inkling2SlotMemoryStatus{}
}

// ShedIdleSlots frees at least needBytes from idle, unpinned scalar slots in
// LRU order and returns the bytes freed.
func (e *inkling2LoopBatchEngine) ShedIdleSlots(needBytes int64) int64 {
	if e == nil || e.shedIdleSlots == nil {
		return 0
	}
	return e.shedIdleSlots(needBytes)
}

// admitCohortMemory enforces the TICKET-02 admission order on cohort arrival:
// 1) evict unpinned scalar slots in LRU order, 2) release cached arenas if
// the watermark is still tight, 3) let the cohort allocate and run.
func (e *inkling2LoopBatchEngine) admitCohortMemory(needBytes int64) {
	cohortbatch.AdmitCohortMemory(e.ledger, needBytes, &e.arenasCached, e.shedIdleSlots, e.evictIdleSlots, e.releaseArenas)
}

// syncCohortLedger updates the unified byte ledger with the current cohort
// arena and cross-request prefix store footprints.
func (e *inkling2LoopBatchEngine) syncCohortLedger() {
	var prefixBytes func() int64
	if e.prefixStats != nil {
		prefixBytes = func() int64 { return e.prefixStats().HeldBytes }
	}
	cohortbatch.SyncCohortLedger(e.ledger, e.cohortArenaBytes, prefixBytes, &e.lastArenaBytes)
}

// splitGroup partitions a collected cohort into the sub-cohorts split plans, in plan
// order. A failed plan keeps the cohort whole, so the batch reports the failure.
func (e *inkling2LoopBatchEngine) splitGroup(group []*inkling2QueuedRequest) [][]*inkling2QueuedRequest {
	if e.split == nil {
		return [][]*inkling2QueuedRequest{group}
	}
	positions := make([]int, len(group))
	for i, r := range group {
		positions[i] = ggufload.Inkling2InitialReservePositions(len(r.prompt), r.maxNew, e.initialDecodeHeadroom)
	}
	plan, err := e.split(positions)
	if err != nil || len(plan) <= 1 {
		return [][]*inkling2QueuedRequest{group}
	}
	e.splitGroups.Add(1)
	groups := make([][]*inkling2QueuedRequest, len(plan))
	widths := make([]int, len(plan))
	for g, rows := range plan {
		for _, i := range rows {
			groups[g] = append(groups[g], group[i])
		}
		widths[g] = len(rows)
	}
	if e.trace {
		fmt.Fprintf(os.Stderr, "inkling2.split width=%d groups=%v\n", len(group), widths)
	}
	return groups
}

// runGroup serves a sub-cohort: one row on the serialized engine, more as a batch. A
// batch refused for device memory before any row ran is halved and each half served
// the same way, so memory pressure narrows a cohort down to the serialized engine
// instead of failing its rows. decided reports that the caller already applied
// shouldRunScalarLone to a lone row, so the lone decision is not re-evaluated: contended()
// can flip between the two reads and split one row across both lanes.
func (e *inkling2LoopBatchEngine) runGroup(group []*inkling2QueuedRequest, owned *[]*inkling2QueuedRequest, decided bool) {
	if len(group) == 1 && !decided && e.shouldRunScalarLone(group[0]) {
		if e.loneCohort && !e.specActive && e.fitsMultiRow != nil {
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
	e.admitCohortMemory(need)
	e.arenasCached = true
	ran := e.runBatch(group, owned)
	e.syncCohortLedger()
	if e.trace && e.prefixStats != nil {
		fmt.Fprintf(os.Stderr, "inkling2.prefix width=%d store=%+v\n", len(group), e.prefixStats())
	}
	if ran {
		return
	}
	if len(group) == 1 {
		// a one-row cohort refused device memory still fits the serialized engine
		e.c1LongCtxFallbacks.Add(1)
		e.runScalar(group[0])
		return
	}
	e.splitGroups.Add(1)
	if e.trace {
		fmt.Fprintf(os.Stderr, "inkling2.split refused width=%d halves=%d+%d\n", len(group), len(group)/2, len(group)-len(group)/2)
	}
	half := len(group) / 2
	e.runGroup(group[:half], owned, false)
	e.runGroup(group[half:], owned, false)
}

func (e *inkling2LoopBatchEngine) observePeak(width int) {
	for old := e.peak.Load(); int32(width) > old && !e.peak.CompareAndSwap(old, int32(width)); old = e.peak.Load() {
	}
}

func inkling2BatchRowResult(br ggufload.Inkling2LoopBatchResult, width int) inkling2QueuedResult {
	return inkling2QueuedResult{err: br.Err, gen: agent.Inkling2LoopGeneration{
		Generated: br.Generated, Stopped: br.Stopped, Width: width, CachedPromptTokens: br.Restored,
		PrefillSeconds: br.Stats.Prefill.Seconds(), DecodeSeconds: br.Stats.Decode.Seconds(),
	}}
}

// inkling2Cohort is the set of rows one batch run owns: rows are its collected and
// admitted rows, answered marks those already completed, and owned is the worker's
// list of every row it must answer if the run panics.
type inkling2Cohort struct {
	width        int
	tenantSalt   string
	asyncEmit    bool
	rows         []*inkling2QueuedRequest
	owned        *[]*inkling2QueuedRequest
	answered     []bool
	holBackfills int
}

// request wraps row i of the cohort for the batch: its Done answers the caller the
// moment the row ends, while the cohort may still be stepping.
func (c *inkling2Cohort) request(i int, r *inkling2QueuedRequest) ggufload.Inkling2LoopBatchRequest {
	if c.asyncEmit && c.width >= 2 && r.sink != nil {
		r.sink.enableAsync()
	}
	return ggufload.Inkling2LoopBatchRequest{
		Context: r.ctx, Prompt: r.prompt, MaxTokens: r.maxNew,
		Stop: func(token int) bool { return r.stops[token] },
		Emit: r.sink.send,
		Done: func(br ggufload.Inkling2LoopBatchResult) {
			if r.sink != nil && r.sink.drain() {
				br.Stopped = true
			}
			c.answered[i] = true
			r.done <- inkling2BatchRowResult(br, c.width)
		},
	}
}

// admit records r as a cohort row and wraps it.
func (c *inkling2Cohort) admit(r *inkling2QueuedRequest) ggufload.Inkling2LoopBatchRequest {
	*c.owned = append(*c.owned, r)
	c.rows = append(c.rows, r)
	c.answered = append(c.answered, false)
	return c.request(len(c.answered)-1, r)
}

// admitQueued is the admission callback of a running cohort. It takes the next live
// queued request if it fits maxPositions. One that does not fit is held as pending;
// up to e.holBackfillMax short requests behind pending may backfill finished slots
// before the cohort drains for pending.
func (e *inkling2LoopBatchEngine) admitQueued(c *inkling2Cohort, maxPositions int) (ggufload.Inkling2LoopBatchRequest, bool) {
	for e.pending == nil || c.holBackfills < e.holBackfillMax {
		var r *inkling2QueuedRequest
		var ok bool
		select {
		case r, ok = <-e.queue:
		default:
			return ggufload.Inkling2LoopBatchRequest{}, false
		}
		if !ok {
			return ggufload.Inkling2LoopBatchRequest{}, false
		}
		if !inkling2RowLive(r) {
			continue
		}
		if r.sample != nil || r.draft != nil || inkling2TenantSaltFromContext(r.ctx) != c.tenantSalt || ggufload.Inkling2InitialReservePositions(len(r.prompt), r.maxNew, e.initialDecodeHeadroom)-1 > maxPositions {
			if e.pending == nil {
				e.pending = r
				if c.holBackfills >= e.holBackfillMax {
					return ggufload.Inkling2LoopBatchRequest{}, false
				}
				continue
			}
			e.deferred = append(e.deferred, r)
			return ggufload.Inkling2LoopBatchRequest{}, false
		}
		if e.pending != nil {
			c.holBackfills++
		}
		e.admittedRows.Add(1)
		return c.admit(r), true
	}
	return ggufload.Inkling2LoopBatchRequest{}, false
}

// runBatch answers each row the moment it ends, so a row that stops or is cancelled
// early does not wait for the cohort's longest row. Rows admitted while the cohort runs
// are answered the same way; any row the batch leaves unanswered gets the batch's error.
// It reports false, answering nothing, when the batch was refused device memory before
// any row ran: the caller serves those rows on narrower cohorts.
func (e *inkling2LoopBatchEngine) runBatch(group []*inkling2QueuedRequest, owned *[]*inkling2QueuedRequest) bool {
	if e.scalarDropSlots != nil {
		if err := e.scalarDropSlots(); err != nil {
			for _, r := range group {
				r.done <- inkling2QueuedResult{err: err}
			}
			return true
		}
	}
	tenantSalt := inkling2TenantSaltFromContext(group[0].ctx)
	if e.setPrefixStoreTenantSalt != nil {
		e.setPrefixStoreTenantSalt(tenantSalt)
	}
	e.lastCohortWidth.Store(int64(len(group)))
	c := &inkling2Cohort{width: len(group), tenantSalt: tenantSalt, asyncEmit: e.asyncEmit, rows: append([]*inkling2QueuedRequest(nil), group...), owned: owned, answered: make([]bool, len(group))}
	reqs := make([]ggufload.Inkling2LoopBatchRequest, len(group))
	for i, r := range group {
		reqs[i] = c.request(i, r)
	}
	var results []ggufload.Inkling2LoopBatchResult
	var fatal error
	if e.batchAdmitting != nil {
		results, fatal = e.batchAdmitting(reqs, func(maxPositions int) (ggufload.Inkling2LoopBatchRequest, bool) {
			return e.admitQueued(c, maxPositions)
		})
	} else {
		results, fatal = e.batchGenerate(reqs)
	}
	var refused *ggufload.Inkling2BatchMemoryError
	if errors.As(fatal, &refused) && len(c.rows) == len(group) && !slices.Contains(c.answered, true) {
		return false
	}
	for i, r := range c.rows {
		if c.answered[i] {
			continue
		}
		if fatal == nil && i < len(results) {
			br := results[i]
			if r.sink != nil && r.sink.drain() {
				br.Stopped = true
			}
			r.done <- inkling2BatchRowResult(br, c.width)
			continue
		}
		if r.sink != nil {
			r.sink.close()
		}
		err := fatal
		if err == nil {
			err = fmt.Errorf("inkling2 batch: %d results for %d rows", len(results), len(group))
		}
		r.done <- inkling2QueuedResult{err: err}
	}
	return true
}

// Close finishes in-flight cohort work, stops the run worker, and releases
// cohort and underlying scalar resources once cleanly on shutdown.
func (e *inkling2LoopBatchEngine) Close() error {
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
		if done != nil {
			<-done
		}
		e.drainOnClose()
		if e.cohortsClose != nil {
			e.cohortsClose()
		}
		if e.scalarClose != nil {
			e.closeErr = e.scalarClose()
		}
	})
	return e.closeErr
}
