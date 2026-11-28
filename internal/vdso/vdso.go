// Package vdso is the tool vDSO: a 3-tier local fast path that answers a tool
// call with NO engine and NO remote round-trip — the agentic analogue of the
// kernel vDSO that serves gettimeofday() from userspace without a syscall.
//
// Three tiers, consulted cheapest-first (registered at ascending FastPath tiers):
//
//	tier 1  pure registry   — the result is a pure function of args; gated on
//	                          readOnlyHint+idempotentHint, re-checked not trusted.
//	tier 2  content cache    — keyed on (tool, args/tool identity, world-version); filled
//	                          from EvComplete events; a world bump invalidates it.
//	tier 3  static table     — canned answers for static tools.
//
// Soundness invariant (unit 38, also steward vdso-soundness): a cache hit equals
// a fresh call. Tier-2 enforces it by binding every key to the world-version and
// bumping the version on any write-shaped completion (so a stale read can never
// be served). The vDSO also registers an Emitter to observe completions — that is
// how the cache fills and the world advances, with no new ABI seam.
package vdso

import (
	"bytes"
	"container/list"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/kernel"
)

// DefaultCacheSize is the tier-2 LRU capacity (unit 35 RSI tweak target).
const DefaultCacheSize = 1024

// ErrInvalidTier2Capacity is returned when a live resize requests a non-positive
// capacity. The current capacity, entries, LRU order, and generation are unchanged.
var ErrInvalidTier2Capacity = errors.New("vdso: tier-2 capacity must be positive")

// ResultReplicationStatus reports how far one tier-2 result-store insertion got.
// The default is resident-only; fully replicated is possible only after an
// explicitly configured durable store acknowledges the same Ref.
type ResultReplicationStatus string

const (
	// ResultResidentOnly means the result is present only in the current vDSO LRU.
	ResultResidentOnly ResultReplicationStatus = "resident_only"
	// ResultFullyReplicated means both the current vDSO LRU and its durable delegate
	// accepted the same result Ref.
	ResultFullyReplicated ResultReplicationStatus = "fully_replicated"
	// ResultPartiallyReplicated means the current vDSO LRU accepted the result but
	// the configured durable delegate failed.
	ResultPartiallyReplicated ResultReplicationStatus = "partially_replicated"
)

// MetaResultReplication is the tier-2 Lookup metadata key that reports the
// stored result's replication status.
const MetaResultReplication = "result_replication"

// Tool-dependent adapters declare that their output changes with the executing
// binary or toolchain. Both identities are then mandatory tier-2 key dimensions;
// an absent identity makes the call ineligible rather than sharing an ambiguous hit.
const (
	MetaToolchainDependent = "toolchain_dependent"
	MetaBinaryIdentity     = "binary_identity"
	MetaToolchainIdentity  = "toolchain_identity"
)

// ResultStore is the optional durable delegate behind the vDSO's resident result
// store. Store must persist the supplied Ref without replacing its content identity.
type ResultStore interface {
	Store(context.Context, abi.Ref) error
}

// ResultStoreReceipt reports the observable outcome of one eligible result
// insertion. Resident remains true on a durable failure because write-through is
// ordered current-store first, durable delegate second.
type ResultStoreReceipt struct {
	Ref         abi.Ref
	Resident    bool
	Durable     bool
	Replication ResultReplicationStatus
	// ProducerDiagnostics is a canonical, versioned receipt. Its zero value keeps
	// receipts produced before diagnostic replay source-compatible.
	ProducerDiagnostics string
}

// PartialReplicationError reports that the resident insertion succeeded but the
// opt-in durable delegate failed. The receipt remains available for fail-closed
// status handling, while Unwrap exposes the delegate failure.
type PartialReplicationError struct {
	Receipt ResultStoreReceipt
	Cause   error
}

func (e *PartialReplicationError) Error() string {
	if e == nil || e.Cause == nil {
		return "vdso: partial result-store replication"
	}
	return "vdso: partial result-store replication: " + e.Cause.Error()
}

// Unwrap returns the durable delegate failure.
func (e *PartialReplicationError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Cause
}

// Tier2CacheState is the coherent readback for the live tier-2 cache budget.
// Generation belongs only to this configuration; it is independent of the world
// and trust epochs that govern cache-entry validity.
type Tier2CacheState struct {
	Capacity   int    `json:"capacity"`
	Occupancy  int    `json:"occupancy"`
	Evictions  uint64 `json:"evictions"`
	Generation uint64 `json:"generation"`
}

// Tier2ResizeRequest asks a live VDSO to change its tier-2 entry capacity.
type Tier2ResizeRequest struct {
	Capacity int    `json:"capacity"`
	Reason   string `json:"reason,omitempty"`
}

// Tier2ResizeReceipt seals one accepted resize request. A same-capacity request
// is accepted as an idempotent no-op (Changed=false) and preserves Generation.
type Tier2ResizeReceipt struct {
	OldCapacity   int       `json:"old_capacity"`
	NewCapacity   int       `json:"new_capacity"`
	OldOccupancy  int       `json:"old_occupancy"`
	NewOccupancy  int       `json:"new_occupancy"`
	Evicted       int       `json:"evicted"`
	OldGeneration uint64    `json:"old_generation"`
	NewGeneration uint64    `json:"new_generation"`
	Changed       bool      `json:"changed"`
	Reason        string    `json:"reason,omitempty"`
	Timestamp     time.Time `json:"timestamp"`
}

// DefaultNodeEpochLimit bounds the finer-eraser epoch table. When pressure evicts
// a node epoch, the vDSO bumps the root epoch so old keys cannot become reachable.
const DefaultNodeEpochLimit = 8192

// DefaultRevokedWitnessLimit bounds the exact refuted-witness ledger. On overflow,
// unknown witness-bearing entries fail closed (revoke.go) rather than growing the
// ledger without bound or re-admitting stale CAS bytes.
const DefaultRevokedWitnessLimit = 8192

// PureFunc computes a tool's result purely from its argument bytes.
type PureFunc func(args []byte) (result []byte, ok bool)

// VDSO holds all three tiers + counters. The package registers one Default.
type VDSO struct {
	mu sync.Mutex

	pure   map[string]PureFunc // tier 1
	static map[string][]byte   // tier 3

	// shareable (principal.go) names tools whose result is identity-INDEPENDENT
	// public knowledge (e.g. a shared policy doc): for them the per-principal cache
	// dimension is dropped so the entry is shared ACROSS principals — the opt-in
	// cross-tenant win. Guarded by v.mu, like pure/static: written at registration,
	// read in keyLocked (which already holds v.mu). A nil map reads as "none".
	shareable map[string]bool

	cap       int
	cache     map[string]*list.Element // tier 2: key -> LRU node
	lru       *list.List               // front = most-recent
	cacheGen  uint64                   // live tier-2 capacity generation; starts at 1
	evictions uint64                   // cumulative CacheEvict removals
	worldVer  uint64                   // the root ("*") epoch — lock-free Global hot path

	// Finer-eraser state (scope.go). gran selects how broadly a write invalidates;
	// nodes holds the per-namespace / per-entity epochs the hierarchical key binds;
	// subs is the coherence-bus subscriber set. All zero-valued => Global behavior.
	gran      Granularity
	nearDup   int32             // neardup.go: 1 => collapse formatting-variant args (opt-in)
	nodes     map[string]uint64 // tag (depth>=1) -> epoch; root lives in worldVer
	nodeCap   int
	nodeLRU   *list.List
	nodeIndex map[string]*list.Element
	subs      subList[Mutation] // coherence-bus observers of write mutations
	subSeq    uint64            // subscriber id allocator (mutation + revocation subs)
	mutSeq    uint64            // monotone coherence-bus sequence (one order over writes+refutations)
	mutations int64             // write-shaped completions observed (bus event count)

	// Integrity-direction eraser (revoke.go) — the mutable TRUST EPOCH layered over the
	// durable, content-addressed CAS. revoked names the external world-state witnesses a
	// refutation has retired (no entry admitted under one may be served or re-admitted);
	// trustEpoch is the monotone integrity clock (dual of worldVer); revSubs is the
	// integrity-bus subscriber set. All zero-valued => no revocation has ever fired.
	revoked         map[string]uint64 // refuted external witnesses -> trust epoch
	revokedCap      int
	revokedLRU      *list.List
	revokedIndex    map[string]*list.Element
	revokedOverflow bool   // exact ledger overflowed; unknown witnesses fail closed
	trustEpoch      uint64 // monotone refutation epoch — dual of worldVer
	revSubs         subList[Revocation]
	revocations     int64 // refutations observed (integrity-bus event count)

	// fileWitnesses maps a normalized file path or directory to its active external witnesses.
	// Used for causal revocation when an external write (Write, Edit) touches that path.
	fileWitnesses map[string]map[string]struct{}

	// searchCache is the tier-2 search result memoization cache with hierarchical
	// path-scope invalidation (#11492).
	searchCache *SearchCache

	// promoted tracks dynamically promoted read-only tools based on verified idempotency receipts.
	promotedMu sync.RWMutex
	promoted   *PromotedRegistry

	// cachemeta emission (§2.5). cacheSink observes tier-2 lifecycle events as
	// cachemeta entries; witnessAdapters are per-tool external-witness extractors.
	// resultStore is the opt-in durable write-through delegate. All are opt-in
	// (nil/empty = unchanged behavior) and invoked outside v.mu. regMu keeps their
	// reads race-free without contending v.mu on the hot Lookup path.
	regMu                 sync.RWMutex
	cacheSink             func(CacheEvent)
	witnessAdapters       map[string]WitnessFunc
	resultStore           ResultStore
	nonsemanticPathFields map[string]map[string]struct{}

	// emitDropped counts cachemeta emissions dropped because the tier-2 key could
	// not be parsed by FromVDSOKey (#1939). Without this, a key-format regression
	// silently shrinks the cache-event stream — it reads as "less cache activity"
	// rather than "the emitter is dropping events". Exposed via EmitDropped(),
	// rendered as fak_vdso_cachemeta_emit_dropped_total{reason="key_parse"}.
	emitDropped int64

	// now is the clock the tier-2 fill timestamp + hit-age are read from. nil => time.Now
	// (production). A test sets it to a controllable clock so age assertions never depend
	// on wall-clock. Read via v.clock().
	now func() time.Time

	lookups int64
	hits    int64
	fills   int64

	// missCtr attributes every ok=false to the reason that produced it, so a low
	// hit rate is explainable ("is it write-shaped tools, missing hints, or churn?")
	// instead of collapsing to a bare miss. Lock-free: each is bumped at the exact
	// early-return that decided the miss. See MissReasons + the Miss* constants.
	missCtr struct {
		destructive      int64
		missingHints     int64
		resourceMisnamed int64
		witnessRevoked   int64
		notCached        int64
	}
}

// The closed vocabulary of vDSO miss reasons (the WHY behind ok=false):
//   - MissDestructive:      the tool is write-shaped/destructive, so it is never
//     fast-path eligible (a cached read of it would be unsound).
//   - MissMissingHints:     the call lacks readOnlyHint/idempotentHint or a declared
//     tool-dependent identity, so the soundness gate cannot prove it is cacheable.
//   - MissResourceMisnamed: a read that cannot name its entity (no fine-grained
//     write could invalidate it) — refused to the engine for soundness.
//   - MissWitnessRevoked:   a cached entry was admitted under a now-refuted
//     external witness; it is evicted and treated as a miss.
//   - MissNotCached:        cacheable, but no tier-1/tier-3/tier-2 entry answered
//     (never filled, or stranded by a write that bumped its epoch).
const (
	MissDestructive      = "DESTRUCTIVE"
	MissMissingHints     = "MISSING_HINTS"
	MissResourceMisnamed = "RESOURCE_MISNAMED"
	MissWitnessRevoked   = "WITNESS_REVOKED"
	MissNotCached        = "NOT_CACHED"
)

// missed records a lookup miss by reason, emits the first-class cachemeta MISS event
// (§2.5; a no-op unless a cache sink is installed), and returns the (nil, false) a
// Lookup caller expects — so each early-return reads `return v.missed(c, MissX)`. It
// takes the consuming call so the emitted miss is attributed to its agent/turn,
// symmetric with the consumer attribution on a hit. Every call site is OUTSIDE v.mu.
func (v *VDSO) missed(c *abi.ToolCall, reason string) (*abi.Result, bool) {
	switch reason {
	case MissDestructive:
		atomic.AddInt64(&v.missCtr.destructive, 1)
	case MissMissingHints:
		atomic.AddInt64(&v.missCtr.missingHints, 1)
	case MissResourceMisnamed:
		atomic.AddInt64(&v.missCtr.resourceMisnamed, 1)
	case MissWitnessRevoked:
		atomic.AddInt64(&v.missCtr.witnessRevoked, 1)
	default:
		atomic.AddInt64(&v.missCtr.notCached, 1)
	}
	v.emitMiss(c, reason)
	return nil, false
}

// gateMiss attributes a miss reached without a cache hit: a write-shaped tool and
// a hint-less call are distinguished from a genuine not-cached miss, so the
// dominant cause of a low hit rate is legible.
func (v *VDSO) gateMiss(c *abi.ToolCall) (*abi.Result, bool) {
	switch {
	case destructive(c):
		return v.missed(c, MissDestructive)
	case !v.isReadOnly(c):
		return v.missed(c, MissMissingHints)
	case !toolCacheIdentityKnown(c):
		return v.missed(c, MissMissingHints)
	default:
		return v.missed(c, MissNotCached)
	}
}

// MissReasons returns a cumulative snapshot of vDSO lookup misses by reason — the
// WHY behind every ok=false, rendered as fak_vdso_misses_total{reason}.
func (v *VDSO) MissReasons() map[string]uint64 {
	return map[string]uint64{
		MissDestructive:      uint64(atomic.LoadInt64(&v.missCtr.destructive)),
		MissMissingHints:     uint64(atomic.LoadInt64(&v.missCtr.missingHints)),
		MissResourceMisnamed: uint64(atomic.LoadInt64(&v.missCtr.resourceMisnamed)),
		MissWitnessRevoked:   uint64(atomic.LoadInt64(&v.missCtr.witnessRevoked)),
		MissNotCached:        uint64(atomic.LoadInt64(&v.missCtr.notCached)),
	}
}

type entry struct {
	historicalEngineNS  int64 // trusted prior engine span; zero means unavailable, never persisted
	key                 string
	ref                 abi.Ref
	witness             string                  // external world-state witness this entry was admitted under ("" = none)
	filledAt            time.Time               // when this tier-2 entry was stored — surfaced as age_ms on a hit so the model can judge staleness
	replication         ResultReplicationStatus // resident-only by default; upgraded only after durable acknowledgement
	producerDiagnostics string                  // canonical replay-safe producer diagnostic receipt
	filePath            string                  // target path or directory
	fileMtime           int64                   // mtime unix nano when cached
	fileSize            int64                   // size in bytes when cached
	contentHash         string                  // content hash when cached
	isDir               bool                    // true for directory validation (Glob/Grep)
}

// clock reads the vDSO's time source (injectable for tests; time.Now in production).
func (v *VDSO) clock() time.Time {
	if v.now != nil {
		return v.now()
	}
	return time.Now()
}

// New builds a vDSO with the given tier-2 capacity.
func New(capacity int) *VDSO {
	if capacity <= 0 {
		capacity = DefaultCacheSize
	}
	return &VDSO{
		pure:          map[string]PureFunc{},
		static:        map[string][]byte{},
		shareable:     map[string]bool{},
		cap:           capacity,
		cache:         map[string]*list.Element{},
		lru:           list.New(),
		cacheGen:      1,
		nodes:         map[string]uint64{},
		nodeCap:       DefaultNodeEpochLimit,
		nodeLRU:       list.New(),
		nodeIndex:     map[string]*list.Element{},
		revoked:       map[string]uint64{},
		revokedCap:    DefaultRevokedWitnessLimit,
		revokedLRU:    list.New(),
		revokedIndex:  map[string]*list.Element{},
		fileWitnesses: map[string]map[string]struct{}{},
		searchCache:   NewSearchCache(capacity),
		promoted:      NewPromotedRegistry(),
	}
}

// SearchCache returns the tier-2 search result memoization cache.
func (v *VDSO) SearchCache() *SearchCache {
	return v.searchCache
}

// Tier2State returns one mutex-coherent snapshot of the live tier-2 budget and
// occupancy. It does not expose or mutate entry identities.
func (v *VDSO) Tier2State() Tier2CacheState {
	v.mu.Lock()
	defer v.mu.Unlock()
	return v.tier2StateLocked()
}

func (v *VDSO) tier2StateLocked() Tier2CacheState {
	return Tier2CacheState{
		Capacity:   v.cap,
		Occupancy:  v.lru.Len(),
		Evictions:  v.evictions,
		Generation: v.cacheGen,
	}
}

// ResizeTier2 changes the capacity of this live instance without rebuilding it.
// Grow preserves the entire cache. Shrink removes only LRU-tail entries, releasing
// each cache-owned CAS pin while the entry mutation is serialized under v.mu. The
// corresponding lifecycle events are dispatched after unlock so observers may
// safely re-enter the VDSO.
func (v *VDSO) ResizeTier2(req Tier2ResizeRequest) (Tier2ResizeReceipt, error) {
	if req.Capacity <= 0 {
		return Tier2ResizeReceipt{}, ErrInvalidTier2Capacity
	}

	v.mu.Lock()
	before := v.tier2StateLocked()
	receipt := Tier2ResizeReceipt{
		OldCapacity:   before.Capacity,
		NewCapacity:   before.Capacity,
		OldOccupancy:  before.Occupancy,
		NewOccupancy:  before.Occupancy,
		OldGeneration: before.Generation,
		NewGeneration: before.Generation,
		Reason:        req.Reason,
		Timestamp:     v.clock(),
	}
	if req.Capacity == v.cap {
		v.mu.Unlock()
		return receipt, nil
	}

	v.cap = req.Capacity
	if v.searchCache != nil {
		v.searchCache.Resize(req.Capacity)
	}
	v.cacheGen++
	receipt.Changed = true
	receipt.NewCapacity = v.cap
	receipt.NewGeneration = v.cacheGen
	var evicted []emitJob
	for v.lru.Len() > v.cap {
		back := v.lru.Back()
		if back == nil {
			break
		}
		e := back.Value.(*entry)
		v.lru.Remove(back)
		delete(v.cache, e.key)
		v.untrackFileWitnessLocked(e.filePath, e.witness)
		abi.UnpinResolved(e.ref)
		v.evictions++
		evicted = append(evicted, emitJob{key: e.key, ref: e.ref, witness: e.witness})
	}
	receipt.Evicted = len(evicted)
	receipt.NewOccupancy = v.lru.Len()
	v.mu.Unlock()

	for _, e := range evicted {
		v.emitCache(CacheEvict, e.key, e.ref, e.witness)
	}
	return receipt, nil
}

// RegisterPure adds a tier-1 pure tool.
func (v *VDSO) RegisterPure(tool string, f PureFunc) {
	v.mu.Lock()
	v.pure[tool] = f
	v.mu.Unlock()
}

// RegisterStatic adds a tier-3 static answer.
func (v *VDSO) RegisterStatic(tool string, answer []byte) {
	v.mu.Lock()
	v.static[tool] = append([]byte(nil), answer...)
	v.mu.Unlock()
}

// SetWriteThroughResultStore installs the optional durable result-store delegate.
// A nil store restores the resident-only default. The delegate runs after the
// current LRU insertion and outside v.mu.
func (v *VDSO) SetWriteThroughResultStore(store ResultStore) {
	v.regMu.Lock()
	v.resultStore = store
	v.regMu.Unlock()
}

// Caps advertises nothing special.
func (v *VDSO) Caps() []abi.Capability { return nil }

// argHash content-addresses args. It canonicalizes JSON first (json.Marshal of a
// decoded map emits sorted keys), so two orderings of the same object hash to the
// SAME key (unit 26). Non-JSON args fall back to a raw-bytes hash.
func argHash(b []byte) string {
	if canon, ok := canonicalJSON(b); ok {
		b = canon
	}
	return rawArgHash(b)
}

func rawArgHash(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])[:24]
}

// canonicalJSON re-encodes a JSON value with map keys sorted (encoding/json sorts
// object keys on marshal), giving an order-independent canonical form.
func canonicalJSON(b []byte) ([]byte, bool) {
	var v any
	if err := json.Unmarshal(b, &v); err != nil {
		return nil, false
	}
	out, err := json.Marshal(v)
	if err != nil {
		return nil, false
	}
	return out, true
}

func metaTrue(c *abi.ToolCall, k string) bool {
	if c.Meta == nil {
		return false
	}
	return c.Meta[k] == "true"
}

// writeShapeNeedles are the tool-NAME substrings that mark a call write-shaped
// regardless of its hints (unit 32). This is the kernel's authoritative heuristic
// for "a name that smells like it mutates the world"; it is the SINGLE definition
// reused by the runtime override below AND by the static tool linter
// (internal/toollint), so the call-time veto and the definition-time diagnostic
// can never drift. It is a deliberate over-approximation: a read-only tool whose
// name merely contains one of these (e.g. "rundown_report") is treated as
// write-shaped and excluded from the fast path — the linter exists to surface
// exactly that name/hint tension once, at definition time.
var writeShapeNeedles = []string{"write", "edit", "delete", "patch", "exec", "run", "book", "update", "cancel", "send"}

// IsWriteShaped reports whether a tool NAME is write-shaped by the kernel's
// authoritative heuristic. Exported so the static tool linter predicts the exact
// fast-path veto the runtime applies, from one shared rule.
func IsWriteShaped(tool string) bool {
	t := strings.ToLower(tool)
	for _, p := range writeShapeNeedles {
		if strings.Contains(t, p) {
			return true
		}
	}
	return false
}

// WriteShapeNeedles returns a copy of the write-shape name substrings (forensics /
// linter messages). The slice is a copy; mutating it does not affect the kernel.
func WriteShapeNeedles() []string { return append([]string(nil), writeShapeNeedles...) }

// destructive re-checks the routing input the model gave us (unit 32): an
// annotation routes a call to the vDSO, but a write-shaped name or an explicit
// destructive flag OVERRIDES the hint — we never trust the annotation alone.
func destructive(c *abi.ToolCall) bool {
	if c == nil {
		return false
	}
	if metaTrue(c, "destructive") {
		return true
	}
	if (c.Tool == "Bash" || c.Tool == "bash") && !isReadOnlyBashCall(c) {
		return true
	}
	return IsWriteShaped(c.Tool)
}

func (v *VDSO) bytes(ctx context.Context, r abi.Ref) []byte {
	if r.Kind == abi.RefInline {
		return r.Inline
	}
	if res := abi.ActiveResolver(); res != nil {
		if b, err := res.Resolve(ctx, r); err == nil {
			return b
		}
	}
	return nil
}

func (v *VDSO) put(ctx context.Context, b []byte, taint abi.TaintLabel) abi.Ref {
	if res := abi.ActiveResolver(); res != nil {
		if ref, err := res.Put(ctx, b); err == nil {
			ref.Taint = taint
			return ref
		}
	}
	return abi.Ref{Kind: abi.RefInline, Inline: b, Len: int64(len(b)), Taint: taint}
}

// servedTaint computes the taint of a LOCALLY-computed serve, closing the vDSO's
// one-hop taint-laundering hole (unit 32 dual). A tier-1 pure result is at most as
// trustworthy as its ARGS — a pure function cannot wash taint off its input. But
// abi.TaintTainted is the enum ZERO value, so an unstamped Ref is indistinguishable
// from a deliberately-tainted one; trusting Tainted-or-unstamped would over-taint the
// many internal pure calls. We therefore DOWNGRADE only on POSITIVE proof of sealed
// data — Quarantined args — exactly the discipline the IFC SinkGate uses (ifc.go). So
// calculate{<quarantined arg>} can no longer emerge Trusted in one hop, while an
// ordinary unstamped pure call stays adjudicated-safe. Tier-3 static answers are
// args-independent (canned, kernel-provided) and pass TaintTrusted explicitly; tier-2
// hits never reach here — they serve the stored producer taint (no laundering).
func servedTaint(c *abi.ToolCall) abi.TaintLabel {
	if c != nil && c.Args.Taint == abi.TaintQuarantined {
		return abi.TaintQuarantined
	}
	return abi.TaintTrusted
}

// Lookup is the FastPath entry (consulted after adjudication admits the call,
// #14514). It tries tier 1, then tier 3, then tier 2; a miss returns ok=false.
func (v *VDSO) Lookup(ctx context.Context, c *abi.ToolCall) (result *abi.Result, hit bool) {
	var historicalEngineNS int64
	if receipt := lookupReceiptFromContext(ctx); receipt != nil {
		receipt.snapshot.Store(nil)
		started := time.Now()
		defer func() {
			if hit && result != nil {
				receipt.snapshot.Store(&lookupObservation{result: result,
					historicalEngineNS: historicalEngineNS, lookupNS: time.Since(started).Nanoseconds()})
			}
		}()
	}
	atomic.AddInt64(&v.lookups, 1)
	if !toolCacheIdentityKnown(c) {
		return v.missed(c, MissMissingHints)
	}

	// tier 1: pure registry, gated on read-only+idempotent and not destructive.
	if v.isReadOnly(c) && !destructive(c) {
		v.mu.Lock()
		f, ok := v.pure[c.Tool]
		v.mu.Unlock()
		if ok {
			if out, served := f(v.bytes(ctx, c.Args)); served {
				return v.served(ctx, c, out, 1, servedTaint(c)), true
			}
		}
	}

	// tier 3: static table.
	v.mu.Lock()
	ans, ok := v.static[c.Tool]
	v.mu.Unlock()
	if ok {
		res := v.served(ctx, c, ans, 3, abi.TaintTrusted)
		// §2.5 tier-3 emission: a static-table serve is a first-class cachemeta hit,
		// attributed to the consuming agent/turn (consumerOpt is nil for an anonymous
		// call). Emitted OUTSIDE v.mu, after served() pinned the payload Ref.
		v.emitStaticHit(c, res.Payload, consumerOpt(c))
		return res, true
	}

	// tier 2: content-addressed cache, gated identically and world-versioned.
	if v.isReadOnly(c) && !destructive(c) {
		args := v.bytes(ctx, c.Args)
		// Resource-mode soundness gate: refuse to serve a read that can't name its
		// entity (it would be invalidated by no entity-fine write) — go to the engine.
		if v.resourceMisnamed(c, args) {
			return v.missed(c, MissResourceMisnamed)
		}
		// Tier-2 search cache memoization (#11492)
		if v.searchCache != nil && (IsSearchTool(c.Tool) || ExtractToolPattern(args) != "") {
			if res, ok := v.searchCache.Get(c, args); ok {
				atomic.AddInt64(&v.hits, 1)
				return res, true
			}
			return v.missed(c, MissNotCached)
		}
		v.mu.Lock()
		key := v.keyLocked(c, args)
		if el, ok := v.cache[key]; ok {
			e := el.Value.(*entry)
			// Integrity gate (revoke.go): an entry admitted under a now-REFUTED external
			// witness is evicted on the spot and treated as a miss — the durable CAS would
			// otherwise re-serve the same poisoned bytes the consistency key still matches.
			// Sound: this only ever turns a hit into a miss (-> engine, fresh).
			if v.revokedLocked(e.witness) {
				v.lru.Remove(el)
				delete(v.cache, e.key)
				v.untrackFileWitnessLocked(e.filePath, e.witness)
				abi.UnpinResolved(e.ref) // left the cache (under v.mu) -> release its CAS pin
				rk, rref, rwit := e.key, e.ref, e.witness
				v.mu.Unlock()
				v.emitCache(CacheRevoke, rk, rref, rwit)
				return v.missed(c, MissWitnessRevoked)
			}
			// Disk verification gate: verify file exists and read mtime / content hash so cache
			// is strictly invalidated if file changes on disk.
			if !v.checkDiskFreshnessLocked(e) {
				v.lru.Remove(el)
				delete(v.cache, e.key)
				v.untrackFileWitnessLocked(e.filePath, e.witness)
				abi.UnpinResolved(e.ref)
				rk, rref, rwit := e.key, e.ref, e.witness
				if rwit != "" {
					epoch := atomic.AddUint64(&v.trustEpoch, 1)
					v.rememberRevokedLocked(rwit, epoch)
				}
				v.mu.Unlock()
				if rwit != "" {
					v.emitCache(CacheRevoke, rk, rref, rwit)
				}
				return v.missed(c, MissWitnessRevoked)
			}
			v.lru.MoveToFront(el)
			ref := e.ref
			hk, href, hwit := e.key, e.ref, e.witness
			filledAt := e.filledAt
			replication := e.replication
			producerDiagnostics := e.producerDiagnostics
			historicalEngineNS = e.historicalEngineNS
			fPath := e.filePath
			cHash := e.contentHash
			v.mu.Unlock()

			// Fast-path freshness is verified under lock via mtime and size. If explicit
			// content-hash verification is requested, verify outside the critical section
			// without holding v.mu.
			if (metaTrue(c, "verify_content_hash") || metaTrue(c, "verifyContentHash")) && cHash != "" && fPath != "" {
				b, err := os.ReadFile(fPath)
				h := sha256.Sum256(b)
				if err != nil || hex.EncodeToString(h[:])[:24] != cHash {
					v.mu.Lock()
					if el2, ok := v.cache[hk]; ok {
						v.lru.Remove(el2)
						delete(v.cache, hk)
						v.untrackFileWitnessLocked(fPath, hwit)
						abi.UnpinResolved(href)
						if hwit != "" {
							epoch := atomic.AddUint64(&v.trustEpoch, 1)
							v.rememberRevokedLocked(hwit, epoch)
						}
					}
					v.mu.Unlock()
					if hwit != "" {
						v.emitCache(CacheRevoke, hk, href, hwit)
					}
					return v.missed(c, MissWitnessRevoked)
				}
			}
			atomic.AddInt64(&v.hits, 1)
			// §2.5 consumer tracking: a HIT names the agent/turn that reused the entry
			// (consumerOpt is nil for an anonymous call, so no empty consumer is recorded).
			v.emitCache(CacheHit, hk, href, hwit, consumerOpt(c))
			// age_ms lets a consumer (the served-inline renderer) tell the model how stale
			// this cached read is, so the model can force a fresh read if it matters. Computed
			// once at hit time off the injectable clock; clamped at 0 against a backwards clock.
			ageMs := v.clock().Sub(filledAt).Milliseconds()
			if ageMs < 0 {
				ageMs = 0
			}
			meta := map[string]string{"served_by": "vdso", "tier": "2",
				"age_ms":              strconv.FormatInt(ageMs, 10),
				MetaResultReplication: string(replication)}
			if producerDiagnostics != "" {
				meta[MetaProducerDiagnostics] = producerDiagnostics
			}
			return &abi.Result{Call: c, Payload: ref, Status: abi.StatusOK, Meta: meta}, true
		}
		v.mu.Unlock()
	}
	return v.gateMiss(c)
}

// served wraps a locally-computed tier-1/tier-3 answer. tierN tags which tier
// served it ("1" pure, "3" static) so a consumer (e.g. the turn-tax benchmark)
// can attribute a local serve to its tier from the result alone — the same
// "tier" key tier-2 already carries. taint is the label stamped on the served
// payload (servedTaint for tier-1; TaintTrusted for the args-independent tier-3).
func (v *VDSO) served(ctx context.Context, c *abi.ToolCall, out []byte, tierN int, taint abi.TaintLabel) *abi.Result {
	atomic.AddInt64(&v.hits, 1)
	return &abi.Result{Call: c, Payload: v.put(ctx, out, taint), Status: abi.StatusOK,
		Meta: map[string]string{"served_by": "vdso", "tier": strconv.Itoa(tierN)}}
}

// keyLocked builds the tier-2 cache key — tool : argHash : epoch-stamp — and MUST be
// called with v.mu held. Computing the key and touching the cache map under the same
// lock makes a hit airtight against a concurrent epoch bump: the bump either fully
// precedes the key build (a miss, correct) or follows the map check (it strands a key
// we already decided on, never the one we serve). Global stamps the root epoch only
// (v0.1 behavior — one scalar, any write strands every entry); finer modes stamp the
// epoch of every node on the read's root->leaf chain, joined with '.' so distinct
// chains can never alias (e.g. [1,2] -> "1.2" never collides with [12] -> "12").
func (v *VDSO) keyLocked(c *abi.ToolCall, args []byte) string {
	h := v.argHashFor(c.Tool, args)
	// Per-principal isolation (principal.go): scope the hash to the caller's principal
	// so a DIFFERENT principal can neither be served nor fill this entry — closing the
	// cross-tenant cache leak + the hit/miss timing oracle. A nil/empty principal or a
	// tool declared Shareable leaves h untouched, so the key is BYTE-IDENTICAL to the
	// single-tenant v0.1 key (default sharing and cross-tenant PUBLIC sharing both
	// preserved). v.shareable is read under v.mu, already held here — like v.pure.
	if p := principalOf(c); p != "" && !v.shareable[c.Tool] {
		h = scopeHash(p, h)
	}
	h = toolCacheIdentityHash(c, h)
	base := c.Tool + ":" + h
	if v.GranularityOf() == Global {
		return base + ":" + atou(atomic.LoadUint64(&v.worldVer))
	}
	chain := v.readChain(c, args)
	var sb strings.Builder
	sb.Grow(len(base) + 1 + 6*len(chain))
	sb.WriteString(base)
	sb.WriteByte(':')
	for i, tag := range chain {
		if i > 0 {
			sb.WriteByte('.')
		}
		sb.WriteString(atou(v.epochLocked(tag)))
	}
	return sb.String()
}

// Emit observes completions: it fills the tier-2 cache for read-only+idempotent
// calls and bumps the world-version on any write-shaped completion (cache
// invalidation, unit 28).
func (v *VDSO) Emit(ev abi.Event) {
	if ev.Kind != abi.EvComplete || ev.Call == nil || ev.Result == nil {
		return
	}
	c, r := ev.Call, ev.Result
	if isStateDriftOrMutation(c, r) {
		v.InvalidatePromoted(c.Tool)
	}
	if r.Status != abi.StatusOK {
		return
	}
	if destructive(c) {
		v.InvalidatePromoted(c.Tool)
		// The finer eraser: bump only the epoch(s) of the tag(s) this write touches,
		// then publish the mutation on the coherence bus. In Global mode writeTags is
		// always ["*"], so this reduces to the v0.1 worldVer++ full flush; in finer
		// modes it strands only the affected subtree and leaves siblings warm.
		var wargs []byte
		if v.GranularityOf() != Global {
			wargs = v.bytes(context.Background(), c.Args)
		} else if c != nil {
			wargs = v.bytes(context.Background(), c.Args)
		}
		tags := v.writeTags(c, wargs)
		v.bumpAndPublish(c, tags)
		v.revokeOnWrite(c, wargs)
		if v.searchCache != nil {
			if v.GranularityOf() == Global {
				v.searchCache.Clear()
			} else {
				wpath := ExtractToolPath(wargs)
				if wpath == "" {
					wpath = ExtractToolDirectory(wargs)
				}
				if wpath != "" && wpath != "." {
					v.searchCache.InvalidatePath(wpath)
				} else {
					v.searchCache.Clear()
				}
			}
		}
		return
	}
	engineNS, _ := kernel.CompletionTimingNanos(ev)
	_, _ = v.storeResult(context.Background(), c, r, engineNS)
}

// StoreResult inserts one eligible completed read into the current tier-2 store,
// then writes the identical Ref to the opt-in durable delegate. The returned
// receipt exposes partial replication; Emit uses this same seam but cannot return
// its receipt through the abi.Emitter interface.
func (v *VDSO) StoreResult(ctx context.Context, c *abi.ToolCall, r *abi.Result) (ResultStoreReceipt, error) {
	return v.storeResult(ctx, c, r, 0)
}

func (v *VDSO) storeResult(ctx context.Context, c *abi.ToolCall, r *abi.Result, historicalEngineNS int64) (ResultStoreReceipt, error) {
	if c == nil || r == nil || r.Status != abi.StatusOK || destructive(c) {
		return ResultStoreReceipt{}, nil
	}
	if isStateDriftOrMutation(c, r) {
		v.InvalidatePromoted(c.Tool)
		return ResultStoreReceipt{}, nil
	}
	readOnly := v.isReadOnly(c)
	if !readOnly && HasIdempotencyReceipt(r.Meta) {
		v.PromoteReadOnly(c.Tool)
		readOnly = true
	}
	if !readOnly {
		return ResultStoreReceipt{}, nil
	}
	if !toolCacheIdentityKnown(c) {
		return ResultStoreReceipt{}, nil
	}
	// already served by the vDSO? don't re-store.
	if r.Meta != nil && r.Meta["served_by"] == "vdso" {
		return ResultStoreReceipt{}, nil
	}
	args := v.bytes(ctx, c.Args)
	// Resource-mode soundness gate: a known-namespace read that can't name its entity
	// is not cacheable (an entity-fine write would miss it) — don't store it.
	if v.resourceMisnamed(c, args) {
		return ResultStoreReceipt{}, nil
	}
	// Temporal-cache negative-result guard (neardup.go): in near-dup mode a negative
	// answer ("not found" / empty) is never stored, so a formatting-variant query can
	// never be served a stale negative that has since flipped positive.
	if v.NearDupOf() && negativeResult(v.bytes(ctx, r.Payload)) {
		return ResultStoreReceipt{}, nil
	}
	wit := v.resolveWitness(c, r)
	if v.searchCache != nil && (IsSearchTool(c.Tool) || ExtractToolPattern(args) != "") {
		if v.searchCache.Put(c, args, r, wit) {
			atomic.AddInt64(&v.fills, 1)
		}
		producerDiagnostics, err := canonicalProducerDiagnostics(metaValue(r.Meta, MetaProducerDiagnostics))
		if err != nil {
			return ResultStoreReceipt{}, err
		}
		v.regMu.RLock()
		durable := v.resultStore
		v.regMu.RUnlock()
		if durable != nil {
			receipt, err := writeThroughResult(ctx, r.Payload, func(_ context.Context, ref abi.Ref) (bool, error) {
				return true, nil
			}, durable)
			receipt.Resident = true
			receipt.ProducerDiagnostics = producerDiagnostics
			return receipt, err
		}
		return ResultStoreReceipt{
			Ref:                 r.Payload,
			Resident:            true,
			Replication:         ResultResidentOnly,
			ProducerDiagnostics: producerDiagnostics,
		}, nil
	}
	producerDiagnostics, err := canonicalProducerDiagnostics(metaValue(r.Meta, MetaProducerDiagnostics))
	if err != nil {
		return ResultStoreReceipt{}, err
	}

	v.regMu.RLock()
	durable := v.resultStore
	v.regMu.RUnlock()

	var key string
	receipt, err := writeThroughResult(ctx, r.Payload, func(_ context.Context, ref abi.Ref) (bool, error) {
		var stored bool
		key, stored = v.storeResidentResultWithTiming(c, args, ref, wit, producerDiagnostics, historicalEngineNS)
		return stored, nil
	}, durable)
	receipt.ProducerDiagnostics = producerDiagnostics
	if !receipt.Resident {
		if status, ok := v.resultReplication(key, r.Payload); ok {
			receipt.Resident = true
			receipt.Durable = status == ResultFullyReplicated
			receipt.Replication = status
		}
		return receipt, err
	}
	if receipt.Replication != ResultResidentOnly {
		v.setResultReplication(key, r.Payload, receipt.Replication)
	}
	return receipt, err
}

// RestoreResult reopens a cached result from a previously persisted store receipt.
// The diagnostic receipt is revalidated and canonicalized before the entry becomes visible.
func (v *VDSO) RestoreResult(ctx context.Context, c *abi.ToolCall, receipt ResultStoreReceipt) error {
	if c == nil || !receipt.Resident || !toolCacheIdentityKnown(c) {
		return nil
	}
	diagnostics, err := canonicalProducerDiagnostics(receipt.ProducerDiagnostics)
	if err != nil {
		return err
	}
	args := v.bytes(ctx, c.Args)
	_, stored := v.storeResidentResult(c, args, receipt.Ref, v.resolveWitness(c, nil), diagnostics)
	if stored && receipt.Replication != "" {
		v.setResultReplication(v.keyFor(c, args), receipt.Ref, receipt.Replication)
	}
	return nil
}

func toolCacheIdentityKnown(c *abi.ToolCall) bool {
	if !metaTrue(c, MetaToolchainDependent) {
		return true
	}
	return metaValue(c.Meta, MetaBinaryIdentity) != "" && metaValue(c.Meta, MetaToolchainIdentity) != ""
}

// toolCacheIdentityHash binds a declared adapter's executable and compiler
// witnesses into the fixed-width args hash. Length framing keeps arbitrary
// identity strings injective before hashing; undeclared tools retain old keys.
func toolCacheIdentityHash(c *abi.ToolCall, base string) string {
	if !metaTrue(c, MetaToolchainDependent) {
		return base
	}
	var framed strings.Builder
	for _, part := range []string{metaValue(c.Meta, MetaBinaryIdentity), metaValue(c.Meta, MetaToolchainIdentity), base} {
		framed.WriteString(strconv.Itoa(len(part)))
		framed.WriteByte(':')
		framed.WriteString(part)
	}
	sum := sha256.Sum256([]byte(framed.String()))
	return hex.EncodeToString(sum[:])[:24]
}

func metaValue(meta map[string]string, key string) string {
	if meta == nil {
		return ""
	}
	return meta[key]
}

func (v *VDSO) keyFor(c *abi.ToolCall, args []byte) string {
	v.mu.Lock()
	defer v.mu.Unlock()
	return v.keyLocked(c, args)
}

type residentResultStore func(context.Context, abi.Ref) (bool, error)

func writeThroughResult(ctx context.Context, ref abi.Ref, current residentResultStore, durable ResultStore) (ResultStoreReceipt, error) {
	receipt := ResultStoreReceipt{Ref: ref}
	resident, err := current(ctx, ref)
	if err != nil || !resident {
		return receipt, err
	}
	receipt.Resident = true
	receipt.Replication = ResultResidentOnly
	if durable == nil {
		return receipt, nil
	}
	if err := durable.Store(ctx, ref); err != nil {
		receipt.Replication = ResultPartiallyReplicated
		return receipt, &PartialReplicationError{Receipt: receipt, Cause: err}
	}
	receipt.Durable = true
	receipt.Replication = ResultFullyReplicated
	return receipt, nil
}

func (v *VDSO) storeResidentResult(c *abi.ToolCall, args []byte, ref abi.Ref, witness, producerDiagnostics string) (string, bool) {
	return v.storeResidentResultWithTiming(c, args, ref, witness, producerDiagnostics, 0)
}

func (v *VDSO) storeResidentResultWithTiming(c *abi.ToolCall, args []byte, ref abi.Ref, witness, producerDiagnostics string, historicalEngineNS int64) (string, bool) {
	if !toolCacheIdentityKnown(c) {
		return "", false
	}
	// The fill + LRU-evict run under v.mu. Cachemeta jobs cross the lock boundary
	// because an observer may re-enter the vDSO.
	var key string
	fillJobs, evictJobs := func() (fill, evicted []emitJob) {
		v.mu.Lock()
		defer v.mu.Unlock()
		key = v.keyLocked(c, args)
		// Integrity gate (revoke.go): never RE-ADMIT under a witness a refutation retired —
		// the durable CAS makes the poisoned bytes content-stable, so without this an evicted
		// entry would silently repopulate on the next read.
		if v.revokedLocked(witness) {
			return nil, nil
		}
		if _, ok := v.cache[key]; ok {
			return nil, nil
		}
		fPath, fMtime, fSize, fHash, isDir, _ := extractFileValidation(c, args)
		e := &entry{
			historicalEngineNS:  historicalEngineNS,
			key:                 key,
			ref:                 ref,
			witness:             witness,
			filledAt:            v.clock(),
			replication:         ResultResidentOnly,
			producerDiagnostics: producerDiagnostics,
			filePath:            fPath,
			fileMtime:           fMtime,
			fileSize:            fSize,
			contentHash:         fHash,
			isDir:               isDir,
		}
		el := v.lru.PushFront(e)
		v.cache[key] = el
		if fPath != "" && witness != "" {
			v.recordFileWitnessLocked(fPath, witness)
		}
		atomic.AddInt64(&v.fills, 1)
		// Pin the CAS bytes UNDER v.mu, before the entry is reachable to any Lookup,
		// so a concurrent eviction on a bounded store cannot drop a digest this tier-2
		// entry will resolve on a later hit (the soundness race). The blob store is a
		// leaf — it never re-enters the vDSO — so this foreign call under v.mu cannot
		// deadlock, unlike emitCache (which a sink may re-enter, so that stays outside).
		abi.PinResolved(ref)
		fill = []emitJob{{key: key, ref: ref, witness: witness}}
		for v.lru.Len() > v.cap { // LRU eviction (unit 36)
			back := v.lru.Back()
			if back == nil {
				break
			}
			ce := back.Value.(*entry)
			v.lru.Remove(back)
			delete(v.cache, ce.key)
			v.untrackFileWitnessLocked(ce.filePath, ce.witness)
			abi.UnpinResolved(ce.ref) // left the cache -> release its CAS pin
			v.evictions++
			evicted = append(evicted, emitJob{key: ce.key, ref: ce.ref, witness: ce.witness})
		}
		return fill, evicted
	}()
	for _, j := range fillJobs {
		v.emitCache(CacheFill, j.key, j.ref, j.witness)
	}
	for _, j := range evictJobs {
		v.emitCache(CacheEvict, j.key, j.ref, j.witness)
	}
	return key, len(fillJobs) != 0
}

func (v *VDSO) resultReplication(key string, ref abi.Ref) (ResultReplicationStatus, bool) {
	v.mu.Lock()
	defer v.mu.Unlock()
	el, ok := v.cache[key]
	if !ok {
		return "", false
	}
	e := el.Value.(*entry)
	if !sameResultRef(e.ref, ref) {
		return "", false
	}
	return e.replication, true
}

func (v *VDSO) setResultReplication(key string, ref abi.Ref, status ResultReplicationStatus) {
	v.mu.Lock()
	if el, ok := v.cache[key]; ok {
		e := el.Value.(*entry)
		if sameResultRef(e.ref, ref) {
			e.replication = status
		}
	}
	v.mu.Unlock()
}

func sameResultRef(a, b abi.Ref) bool {
	return a.Kind == b.Kind &&
		a.Digest == b.Digest &&
		bytes.Equal(a.Inline, b.Inline) &&
		a.Handle == b.Handle &&
		a.Len == b.Len &&
		a.Taint == b.Taint &&
		a.Scope == b.Scope
}

// emitJob carries a tier-2 identity (key + payload ref + witness) from a locked
// cache mutation to the outside-the-lock emission path.
type emitJob struct {
	key     string
	ref     abi.Ref
	witness string
}

// BumpWorld manually advances the root ("*") epoch — the panic-button full flush and
// the per-epoch trial-isolation reset the fleet benchmark relies on. Every read binds
// the root, so this invalidates the whole cache at any granularity. It takes v.mu so a
// finer-mode keyLocked cannot tear the chain against it. It is an INTERNAL reset hook
// and deliberately does NOT publish on the coherence bus (it is not a real-world
// mutation); a genuine global-scope write reaches the bus through Emit -> bump(["*"]).
func (v *VDSO) BumpWorld() {
	v.mu.Lock()
	atomic.AddUint64(&v.worldVer, 1)
	v.mu.Unlock()
	// The search-result memoization cache (#11492) keys on tool/pattern/dir/principal
	// and does NOT bind the world epoch, so bumping the epoch alone would leave a
	// memoized search from a prior session visible to the next one. Flush it so
	// BumpWorld's documented whole-cache contract holds for search as well.
	if v.searchCache != nil {
		v.searchCache.Clear()
	}
}

// WorldVersion reports the current version.
func (v *VDSO) WorldVersion() uint64 { return atomic.LoadUint64(&v.worldVer) }

// Stats reports lookups, hits, fills, and the hit rate (unit 31, 33).
func (v *VDSO) Stats() (lookups, hits, fills int64, hitRate float64) {
	l := atomic.LoadInt64(&v.lookups)
	h := atomic.LoadInt64(&v.hits)
	f := atomic.LoadInt64(&v.fills)
	if l > 0 {
		hitRate = float64(h) / float64(l)
	}
	return l, h, f, hitRate
}

// PureTools returns the names of the registered tier-1 pure tools, sorted. The
// static tool linter enumerates this to check that each pure registration is
// actually REACHABLE under the tier-1 hint gate (a pure tool whose hints can never
// satisfy readOnly+idempotent+!destructive is dead code). Returns a fresh slice.
func (v *VDSO) PureTools() []string {
	v.mu.Lock()
	out := make([]string, 0, len(v.pure))
	for t := range v.pure {
		out = append(out, t)
	}
	v.mu.Unlock()
	sort.Strings(out)
	return out
}

// StaticTools returns the names of the registered tier-3 static tools, sorted. The
// linter enumerates this to flag a canned answer registered for a write-shaped name
// — tier-3 is served UNCONDITIONALLY (Lookup applies no destructive gate to it), so
// a static answer for a "send"/"delete" tool would silently swallow the write.
// Returns a fresh slice.
func (v *VDSO) StaticTools() []string {
	v.mu.Lock()
	out := make([]string, 0, len(v.static))
	for t := range v.static {
		out = append(out, t)
	}
	v.mu.Unlock()
	sort.Strings(out)
	return out
}

// checkDiskFreshnessLocked verifies that a file-backed or directory-backed entry
// is still bit-identical and fresh on disk using fast-path metadata (mtime and size).
// Called with v.mu held.
//
// When e.contentHash != "", it does NOT read the entire file from disk while holding
// v.mu.Lock(). Fast-path freshness verification checks:
//
//	st.ModTime().UnixNano() == e.fileMtime && (e.fileSize == 0 || st.Size() == e.fileSize)
//
// This eliminates global mutex serialization on disk I/O and hashing.
func (v *VDSO) checkDiskFreshnessLocked(e *entry) bool {
	if e.filePath == "" || e.fileMtime == 0 {
		return true // not disk-backed or synthetic test entry
	}
	if e.isDir {
		st, err := os.Stat(e.filePath)
		if err != nil || !st.IsDir() {
			return false
		}
		if st.ModTime().UnixNano() != e.fileMtime {
			return false
		}
		return true
	}
	st, err := os.Stat(e.filePath)
	if err != nil || st.IsDir() {
		return false
	}
	return st.ModTime().UnixNano() == e.fileMtime && (e.fileSize == 0 || st.Size() == e.fileSize)
}

func (v *VDSO) recordFileWitnessLocked(path, witness string) {
	if path == "" || witness == "" {
		return
	}
	if v.fileWitnesses == nil {
		v.fileWitnesses = make(map[string]map[string]struct{})
	}
	if v.fileWitnesses[path] == nil {
		v.fileWitnesses[path] = make(map[string]struct{})
	}
	v.fileWitnesses[path][witness] = struct{}{}
	// Only directory-level searches (Glob/Grep, whose witness starts with "dir:")
	// are indexed under parent directories. File reads are keyed specifically to their file.
	if strings.HasPrefix(witness, "dir:") {
		dir := filepath.ToSlash(filepath.Dir(path))
		if dir != "" {
			if v.fileWitnesses[dir] == nil {
				v.fileWitnesses[dir] = make(map[string]struct{})
			}
			v.fileWitnesses[dir][witness] = struct{}{}
		}
		if dir != "." && !filepath.IsAbs(path) {
			if v.fileWitnesses["."] == nil {
				v.fileWitnesses["."] = make(map[string]struct{})
			}
			v.fileWitnesses["."][witness] = struct{}{}
		}
	}
}

func deleteFileWitnessKey(m map[string]map[string]struct{}, key, witness string) {
	if inner := m[key]; inner != nil {
		delete(inner, witness)
		if len(inner) == 0 {
			delete(m, key)
		}
	}
}

func (v *VDSO) untrackFileWitnessLocked(path, witness string) {
	if path == "" || witness == "" || v.fileWitnesses == nil {
		return
	}
	var stillPath, stillDir, stillDot bool
	isDirWitness := strings.HasPrefix(witness, "dir:")
	dir := filepath.ToSlash(filepath.Dir(path))
	checkDot := isDirWitness && dir != "." && !filepath.IsAbs(path)
	if v.lru != nil {
		for el := v.lru.Front(); el != nil; el = el.Next() {
			e := el.Value.(*entry)
			if e.witness != witness {
				continue
			}
			if e.filePath == path {
				stillPath = true
				if !isDirWitness {
					break
				}
			}
			if isDirWitness && e.filePath != "" {
				eDir := filepath.ToSlash(filepath.Dir(e.filePath))
				if eDir == dir {
					stillDir = true
				}
				if checkDot && eDir != "." && !filepath.IsAbs(e.filePath) {
					stillDot = true
				}
			}
		}
	}
	if !stillPath {
		deleteFileWitnessKey(v.fileWitnesses, path, witness)
	}
	if isDirWitness {
		if dir != "" && !stillDir {
			deleteFileWitnessKey(v.fileWitnesses, dir, witness)
		}
		if checkDot && !stillDot {
			deleteFileWitnessKey(v.fileWitnesses, ".", witness)
		}
	}
}

func (v *VDSO) revokeOnWrite(c *abi.ToolCall, wargs []byte) int {
	var witnesses []string
	path := ExtractToolPath(wargs)
	v.mu.Lock()
	if path != "" && v.fileWitnesses != nil {
		seen := make(map[string]bool)
		// 1. Revoke all witnesses directly registered for this specific file path
		for w := range v.fileWitnesses[path] {
			if !seen[w] {
				seen[w] = true
				witnesses = append(witnesses, w)
			}
		}
		// 2. In parent directories, revoke only directory search witnesses (Glob/Grep),
		// NOT sibling file witnesses!
		for _, dir := range []string{filepath.ToSlash(filepath.Dir(path)), "."} {
			for w := range v.fileWitnesses[dir] {
				if strings.HasPrefix(w, "dir:") && !seen[w] {
					seen[w] = true
					witnesses = append(witnesses, w)
				}
			}
		}
	} else if path == "" && v.fileWitnesses != nil {
		// Untargeted write (e.g. mutating Bash command) — revoke all active file witnesses
		seen := make(map[string]bool)
		for _, set := range v.fileWitnesses {
			for w := range set {
				if !seen[w] {
					seen[w] = true
					witnesses = append(witnesses, w)
				}
			}
		}
	}
	if c != nil && c.Meta != nil {
		if w := c.Meta["witness"]; w != "" {
			witnesses = append(witnesses, w)
		}
	}
	v.mu.Unlock()

	evicted := 0
	for _, w := range witnesses {
		evicted += v.Revoke(w)
	}
	return evicted
}

// RevokePath causally revokes all cached entries associated with the given file path or directory.
func (v *VDSO) RevokePath(path string) (evicted int) {
	if v.searchCache != nil {
		evicted += v.searchCache.InvalidatePath(path)
	}
	canon := fileCanonPath(path)
	if canon == "" {
		canon = path
	}
	v.mu.Lock()
	var witnesses []string
	if v.fileWitnesses != nil {
		seen := make(map[string]bool)
		for w := range v.fileWitnesses[canon] {
			if !seen[w] {
				seen[w] = true
				witnesses = append(witnesses, w)
			}
		}
		for _, dir := range []string{filepath.ToSlash(filepath.Dir(canon)), "."} {
			for w := range v.fileWitnesses[dir] {
				if strings.HasPrefix(w, "dir:") && !seen[w] {
					seen[w] = true
					witnesses = append(witnesses, w)
				}
			}
		}
	}
	v.mu.Unlock()
	for _, w := range witnesses {
		evicted += v.Revoke(w)
	}
	return evicted
}

// InvalidatePath hierarchically invalidates all search cache entries and per-path cache
// entries overlapping with the given file path or directory.
func (v *VDSO) InvalidatePath(path string) int {
	evicted := v.RevokePath(path)

	v.mu.Lock()
	args := []byte(`{"path":"` + path + `"}`)
	tags := v.fileWriteTags(args)
	v.mu.Unlock()
	if len(tags) > 0 {
		v.bumpAndPublish(&abi.ToolCall{Tool: "InvalidatePath"}, tags)
	}
	return evicted
}

func atou(n uint64) string {
	if n == 0 {
		return "0"
	}
	var b [20]byte
	i := len(b)
	for n > 0 {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
	}
	return string(b[i:])
}

// ----------------------------------------------------------------------------
// Default instance + registration.
// ----------------------------------------------------------------------------

// Default is the registered vDSO.
var Default = New(DefaultCacheSize)

func init() {
	// Seed a tier-1 pure tool and a tier-3 static tool so v0.1 has a live fast path.
	Default.RegisterPure("calculate", calcSum)
	Default.RegisterStatic("list_all_airports", []byte(`{"airports":["SFO","JFK","LAX","ORD","SEA","BOS","ATL","DFW"]}`))

	registerFastPaths()
	abi.RegisterEmitter(Default)
	abi.RegisterCapability("vdso.v1")
}

func registerFastPaths() {
	abi.RegisterFastPath(1, tier{Default, 1}) // pure
	abi.RegisterFastPath(3, tier{Default, 3}) // static + cache (Lookup handles all)
}

// EnsureRegistered re-registers the default vDSO's registry wiring if it is
// missing. On every production path init() has already placed it and this is a
// no-op; it earns its keep only in a test binary, where a sibling's
// abi.ResetForTest() empties the registries and nothing restores them. A kernel
// booted after such a reset consults an EMPTY fast-path list, so a duplicate
// read-only call re-dispatches to the engine and VDSOHits stays 0 — a silent,
// order-dependent failure in whichever test runs after the resetter, with no
// signal pointing back at the reset.
//
// BOTH halves must be restored, and the emitter is the half that is easy to miss:
// the fast path is only the READ side. The cache it reads is filled from the
// result stream the vDSO observes as a registered abi.Emitter, so fast paths alone
// leave a live-but-permanently-empty cache — every lookup misses and VDSOHits
// still reads 0, which looks exactly like the bug not being fixed.
//
// Both restores are presence-checked, and checking rather than blindly
// re-registering is load-bearing rather than tidy: the fast-path and emitter lists
// are walked on EVERY Submit and every event, so re-appending on each call would
// grow them without bound and double-count the vDSO's own emissions.
func EnsureRegistered() {
	registered := false
	for _, fp := range abi.FastPaths() {
		if fp == abi.FastPath(tier{Default, 1}) {
			registered = true
			break
		}
	}
	if !registered {
		registerFastPaths()
	}
	for _, e := range abi.Emitters() {
		if e == abi.Emitter(Default) {
			return
		}
	}
	abi.RegisterEmitter(Default)
}

// tier wraps the VDSO so a single Lookup covers all three; registering twice at
// different tiers keeps the FastPath ordering contract honest without duplicating
// the lookup logic.
type tier struct {
	v *VDSO
	n int
}

// Caps delegates to the wrapped VDSO, advertising nothing special.
func (t tier) Caps() []abi.Capability { return t.v.Caps() }
func (t tier) Lookup(ctx context.Context, c *abi.ToolCall) (*abi.Result, bool) {
	// Only the first registered tier actually serves; the second registration is a
	// no-op so a single Lookup isn't run twice per call.
	if t.n != 1 {
		return nil, false
	}
	return t.v.Lookup(ctx, c)
}

// calcSum is a trivially-pure tool: {"a":num,"b":num} -> {"sum":num}. It proves
// the tier-1 path (a result computed locally, zero engine calls).
func calcSum(args []byte) ([]byte, bool) {
	var in struct {
		A float64 `json:"a"`
		B float64 `json:"b"`
	}
	if err := json.Unmarshal(args, &in); err != nil {
		return nil, false
	}
	return []byte(`{"sum":` + strconv.FormatFloat(in.A+in.B, 'g', -1, 64) + `}`), true
}
