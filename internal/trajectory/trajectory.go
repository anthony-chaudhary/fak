package trajectory

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"os"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/pathutil"
	"github.com/anthony-chaudhary/fak/internal/simhash"
)

// Turn is one analysis-shaped record of an agent action: the trace it belongs to,
// its order within the trace, the query that drove it, the tool and the kernel's
// verdict over it, the result taint, the digest identities, and the per-turn cost.
// QueryEmbedding is an optional deterministic simhash vector over Query — present
// only when the Recorder was built EmbedQueries(true) — so a downstream similarity
// query needs no second pass. The JSON tags are the stable export schema; new
// fields are additive (omitempty) so an older reader keeps parsing.
type Turn struct {
	TraceID        string            `json:"trace_id"`
	Seq            int               `json:"seq"`             // order within the trace, 1-based
	TSUnixNano     int64             `json:"ts_unix_nano"`    // wall-clock anchor (from Fields["ts_unix_nano"], else 0)
	Query          string            `json:"query,omitempty"` // the human-meaningful query/prompt that drove the turn
	Tool           string            `json:"tool,omitempty"`
	Verdict        string            `json:"verdict,omitempty"` // ALLOW | DENY | QUARANTINE | WITNESS | ...
	Reason         string            `json:"reason,omitempty"`
	Taint          string            `json:"taint,omitempty"`           // result provenance taint
	Materialized   string            `json:"materialized,omitempty"`    // HIT | FAULT | ... (Fields["materialized"])
	ArgsDigest     string            `json:"args_digest,omitempty"`     // content identity of the call args
	ResultDigest   string            `json:"result_digest,omitempty"`   // content identity of the result payload
	TokenEstimate  int               `json:"token_estimate,omitempty"`  // turn cost in tokens (Fields["tokens"])
	Bytes          int64             `json:"bytes,omitempty"`           // turn cost in bytes (Fields["bytes"])
	CacheHit       bool              `json:"cache_hit,omitempty"`       // served from the KV/view cache
	QueryEmbedding []float32         `json:"query_embedding,omitempty"` // deterministic simhash vector over Query
	Labels         map[string]string `json:"labels,omitempty"`          // OPEN: producer-stamped Meta carried through
}

// Recorder folds the kernel's adjudication stream into per-trace Turn rows. It is an
// abi.Emitter: register it once (Enable) and every audit-relevant lifecycle event
// becomes an analysis row. It never blocks the kernel and never panics — the fan-out
// contract is fire-and-forget. Safe for concurrent Emit; queries (Trace/Traces/
// Export) take a snapshot.
type Recorder struct {
	mu          sync.Mutex
	byID        map[string][]Turn // trace id -> ordered turns
	order       []string          // trace ids in first-seen order (stable export)
	embed       bool              // stamp QueryEmbedding from simhash
	clock       func() int64      // injectable wall clock (UnixNano); nil => Fields-only
	maxLen      int               // cap on retained turns per trace (0 = unbounded)
	maxTraces   int               // cap on retained distinct traces, oldest evicted (0 = unbounded)
	publisherMu sync.Mutex
	publisher   *tokenDestinationPublisher
}

// DefaultMaxTraces / DefaultMaxPerTrace are the in-memory bounds a fresh Recorder
// carries, mirroring journal's bounded recent tail (journal.defaultMaxRecent = 1024):
// the durable corpus is the file written by ExportTo, while the process retains only a
// bounded window. Without them a long-lived guard/gateway with FAK_TRAJECTORY on leaks
// one map entry + slice element per distinct TraceID forever (the trace axis) and grows
// a single long session's turn slice without end (the turn axis) — the exact leak the
// journal this package mirrors already avoids. Override per-recorder with MaxTraces /
// MaxPerTrace; passing 0 on either axis restores unbounded growth (e.g. a bulk import).
const (
	DefaultMaxTraces   = 1024
	DefaultMaxPerTrace = 1024
)

// New returns an empty Recorder bounded on both axes by DefaultMaxTraces /
// DefaultMaxPerTrace so a long-lived recorder cannot grow without bound. By default it
// does NOT stamp query embeddings (a large corpus stays lean) and reads timestamps only
// from Fields. Configure with the option setters before registering.
func New() *Recorder {
	return &Recorder{byID: map[string][]Turn{}, maxLen: DefaultMaxPerTrace, maxTraces: DefaultMaxTraces}
}

// EmbedQueries turns on per-turn simhash embedding of Query. A gardening skill that
// will run similarity queries wants this on; an audit-only consumer leaves it off to
// keep rows small. Returns the recorder for chaining.
func (r *Recorder) EmbedQueries(on bool) *Recorder {
	r.mu.Lock()
	r.embed = on
	r.mu.Unlock()
	return r
}

// MaxPerTrace caps the retained turns per trace (oldest dropped). 0 = unbounded.
// Bounds memory for a long-lived process recording many traces.
func (r *Recorder) MaxPerTrace(n int) *Recorder {
	r.mu.Lock()
	r.maxLen = n
	r.mu.Unlock()
	return r
}

// MaxTraces caps the number of retained distinct traces (oldest first-seen evicted).
// 0 = unbounded. This bounds the primary leak axis: a long-lived recorder sees a fresh
// TraceID per session, and without a cap every session's map entry + order slot is
// retained for the life of the process.
func (r *Recorder) MaxTraces(n int) *Recorder {
	r.mu.Lock()
	r.maxTraces = n
	r.mu.Unlock()
	return r
}

// Emit implements abi.Emitter. It records every decision-bearing lifecycle event
// (DECIDE/DENY/RESULT_DENY/QUARANTINE/VDSO_HIT) as a Turn appended to its trace. Operational-only
// kinds (Submit/Dispatch/Complete without a verdict) are skipped — Complete is folded
// in when it carries cost Fields, otherwise it is operational noise.
func (r *Recorder) Emit(ev abi.Event) {
	t, ok := turnFromEvent(ev)
	if !ok {
		return
	}
	if match := sourceMatch(ev); match.Refused {
		// Replace the whole analysis payload before it enters byID. In particular,
		// do not retain Query or producer labels: either can repeat the source bytes.
		t.Query = ""
		t.QueryEmbedding = nil
		t.Verdict = "DENY"
		t.Reason = match.Reason
		t.ResultDigest = ""
		t.Labels = map[string]string{
			"capture_refused":       "true",
			"capture_refusal_class": string(match.Class),
			"capture_source_digest": match.SourceDigest,
		}
	}
	r.mu.Lock()
	if r.embed && t.Query != "" {
		t.QueryEmbedding = simhash.Embed(t.Query)
	}
	if _, seen := r.byID[t.TraceID]; !seen {
		r.order = append(r.order, t.TraceID)
		// Bound the trace axis: a long-lived recorder sees a fresh TraceID per session,
		// so evict the oldest first-seen traces beyond the cap to stay O(maxTraces). The
		// id just appended is at the tail of order, so it is never the one evicted.
		for r.maxTraces > 0 && len(r.order) > r.maxTraces {
			evict := r.order[0]
			r.order = r.order[1:]
			delete(r.byID, evict)
		}
	}
	turns := append(r.byID[t.TraceID], t)
	if r.maxLen > 0 && len(turns) > r.maxLen {
		turns = turns[len(turns)-r.maxLen:]
	}
	// Renumber Seq so it stays 1-based and contiguous after any cap drop.
	for i := range turns {
		turns[i].Seq = i + 1
	}
	r.byID[t.TraceID] = turns
	r.mu.Unlock()

	// Publishing never runs on the kernel event path. A capacity-one signal marks
	// the snapshot dirty; the recorder-owned background publisher coalesces bursts
	// and performs the bounded transcript scan at its next cadence boundary.
	r.notifyTokenDestinationPublisher()
}

func sourceMatch(ev abi.Event) pathutil.CaptureSourceMatch {
	if ev.Call == nil {
		return pathutil.CaptureSourceMatch{}
	}
	var raw []byte
	if ev.Call.Args.Kind == abi.RefInline {
		raw = ev.Call.Args.Inline
	}
	return pathutil.CheckCaptureJSON(raw, ev.Call.Meta)
}

// Trace returns a snapshot of one trace's turns in order (nil if unknown).
func (r *Recorder) Trace(id string) []Turn {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]Turn(nil), r.byID[id]...)
}

// Traces returns all trace ids in first-seen order.
func (r *Recorder) Traces() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]string(nil), r.order...)
}

// Turns returns every recorded turn across all traces, trace-ordered then turn-
// ordered — the flat corpus a similarity index or scorer consumes.
func (r *Recorder) Turns() []Turn {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]Turn, 0)
	for _, id := range r.order {
		out = append(out, r.byID[id]...)
	}
	return out
}

// Len is the total number of recorded turns.
func (r *Recorder) Len() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	n := 0
	for _, ts := range r.byID {
		n += len(ts)
	}
	return n
}

// ExportTo writes every recorded turn as JSONL (one Turn per line), trace-ordered.
// This is the stable on-disk corpus a `fak traj` verb or an external trajectory
// analyzer reads. Returns the number of rows written.
func (r *Recorder) ExportTo(w io.Writer) (int, error) {
	turns := r.Turns()
	n := 0
	for _, t := range turns {
		b, err := json.Marshal(t)
		if err != nil {
			return n, err
		}
		if _, err := w.Write(append(b, '\n')); err != nil {
			return n, err
		}
		n++
	}
	return n, nil
}

// ImportFrom reads a JSONL corpus written by ExportTo back into a Recorder, grouping
// by TraceID in encounter order. It is the read side a stateless `fak traj` verb uses
// to load a corpus file produced by an earlier run. Malformed lines are skipped (a
// torn final line never aborts a load); returns the number of turns ingested.
func ImportFrom(rd io.Reader) (*Recorder, int, error) {
	r := New()
	dec := json.NewDecoder(rd)
	n := 0
	for {
		var t Turn
		if err := dec.Decode(&t); err != nil {
			if err == io.EOF {
				break
			}
			// Skip a malformed record but keep going to the next newline-delimited one.
			// json.Decoder advances past the bad token; if it can't, stop.
			if dec.More() {
				continue
			}
			break
		}
		if t.TraceID == "" {
			continue
		}
		if _, seen := r.byID[t.TraceID]; !seen {
			r.order = append(r.order, t.TraceID)
		}
		r.byID[t.TraceID] = append(r.byID[t.TraceID], t)
		n++
	}
	return r, n, nil
}

// Index builds a simhash.Index over the recorded turns' queries, keyed by
// "trace:seq", so a caller can ask "what past turns look like this query?". Turns
// with an empty query are skipped (nothing to embed). A turn that already carries a
// QueryEmbedding reuses it; otherwise it is embedded on the fly.
func (r *Recorder) Index() *simhash.Index {
	turns := r.Turns()
	ix := &simhash.Index{}
	for _, t := range turns {
		if t.Query == "" {
			continue
		}
		vec := t.QueryEmbedding
		if len(vec) == 0 {
			vec = simhash.Embed(t.Query)
		}
		ix.Add(turnKey(t), vec, t.Query)
	}
	return ix
}

// SimhashIndex builds a 64-bit multi-band simhash bucket index over the recorded
// turns' queries, keyed by "trace:seq", for sub-millisecond near-duplicate lookup.
func (r *Recorder) SimhashIndex() *SimhashBucketIndex {
	ix := NewSimhashBucketIndex()
	for _, t := range r.Turns() {
		if t.Query == "" {
			continue
		}
		ix.Add(turnKey(t), t.Query)
	}
	return ix
}

// SimhashMatch is one candidate returned by SimhashBucketIndex.Query.
type SimhashMatch struct {
	ID       string `json:"id"`
	Query    string `json:"query"`
	Hash     uint64 `json:"hash"`
	Distance int    `json:"distance"`
}

type simhashEntry struct {
	id    string
	query string
	hash  uint64
}

// SimhashBucketIndex indexes 64-bit simhash fingerprints across 8 8-bit bands so
// any pair within Hamming distance <= 7 is guaranteed to collide in at least one
// band, avoiding full linear scans on large trajectory corpora.
type SimhashBucketIndex struct {
	entries []simhashEntry
	byID    map[string]int
	bands   [8][256][]int
}

// NewSimhashBucketIndex returns an empty 64-bit simhash bucket index.
func NewSimhashBucketIndex() *SimhashBucketIndex {
	return &SimhashBucketIndex{
		byID: make(map[string]int),
	}
}

// Len returns the number of indexed turns.
func (ix *SimhashBucketIndex) Len() int { return len(ix.entries) }

// Add computes the 64-bit simhash of query and indexes it under id.
func (ix *SimhashBucketIndex) Add(id, query string) {
	h := Simhash64(query)
	if idx, exists := ix.byID[id]; exists {
		old := ix.entries[idx].hash
		ix.entries[idx] = simhashEntry{id: id, query: query, hash: h}
		if old != h {
			for band := 0; band < 8; band++ {
				bucket := uint8(h >> (band * 8))
				ix.bands[band][bucket] = append(ix.bands[band][bucket], idx)
			}
		}
		return
	}
	idx := len(ix.entries)
	ix.entries = append(ix.entries, simhashEntry{id: id, query: query, hash: h})
	ix.byID[id] = idx
	for band := 0; band < 8; band++ {
		bucket := uint8(h >> (band * 8))
		ix.bands[band][bucket] = append(ix.bands[band][bucket], idx)
	}
}

// Query returns all indexed entries within maxHamming bit distance of query,
// ordered by ascending Hamming distance then ID.
func (ix *SimhashBucketIndex) Query(query string, maxHamming int) []SimhashMatch {
	if maxHamming < 0 {
		maxHamming = 0
	}
	qh := Simhash64(query)
	seen := make([]uint64, (len(ix.entries)+63)/64)
	var out []SimhashMatch
	checkBucket := func(band int, bucket uint8) {
		for _, idx := range ix.bands[band][bucket] {
			word, bit := idx>>6, uint64(1)<<(uint(idx)&63)
			if seen[word]&bit != 0 {
				continue
			}
			seen[word] |= bit
			e := ix.entries[idx]
			if d := simhash.HammingDistance(qh, e.hash); d <= maxHamming {
				out = append(out, SimhashMatch{
					ID:       e.id,
					Query:    e.query,
					Hash:     e.hash,
					Distance: d,
				})
			}
		}
	}
	for band := 0; band < 8; band++ {
		bucket := uint8(qh >> (band * 8))
		checkBucket(band, bucket)
		if maxHamming > 7 {
			for bit := 0; bit < 8; bit++ {
				checkBucket(band, bucket^(1<<bit))
			}
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Distance != out[j].Distance {
			return out[i].Distance < out[j].Distance
		}
		return out[i].ID < out[j].ID
	})
	return out
}

// Simhash64 computes a deterministic 64-bit simhash fingerprint over normalized
// word unigrams, word bigrams, and character 3-grams.
func Simhash64(text string) uint64 {
	lower := strings.ToLower(text)
	words := strings.FieldsFunc(lower, func(r rune) bool {
		return !((r >= 'a' && r <= 'z') || (r >= '0' && r <= '9'))
	})
	if len(words) == 0 && strings.TrimSpace(lower) == "" {
		return 0
	}
	var weights [64]int
	add := func(feature string, w int) {
		h := fnv1a64(feature)
		for b := 0; b < 64; b++ {
			if (h>>b)&1 == 1 {
				weights[b] += w
			} else {
				weights[b] -= w
			}
		}
	}
	for i, w := range words {
		add("w1:"+w, 2)
		if i+1 < len(words) {
			add("w2:"+w+" "+words[i+1], 2)
		}
	}
	joined := strings.Join(words, " ")
	for i := 0; i+3 <= len(joined); i++ {
		add("c3:"+joined[i:i+3], 1)
	}
	var fp uint64
	for b := 0; b < 64; b++ {
		if weights[b] >= 0 {
			fp |= 1 << b
		}
	}
	return fp
}

func fnv1a64(s string) uint64 {
	const (
		offset64 = 14695981039346656037
		prime64  = 1099511628211
	)
	var h uint64 = offset64
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= prime64
	}
	return h
}

// turnKey is the stable id of a turn within a corpus index.
func turnKey(t Turn) string { return t.TraceID + ":" + itoa(t.Seq) }

// turnFromEvent projects a lifecycle Event into an analysis Turn, returning false for
// a kind that carries no analysis signal. It reads the human query and per-turn cost
// from the OPEN Event.Fields / ToolCall.Meta channels the producer stamps, defaulting
// cleanly when absent — so the same recorder works whether or not the producer
// enriches the stream.
func turnFromEvent(ev abi.Event) (Turn, bool) {
	// The kernel pairs a deny's EvDecide with a dedicated EvDeny (and a Submit-path
	// require-witness intermediate with its resolved event); recording a Turn for the
	// redundant re-emit would append two DENY turns for one denied call. Skip it so a
	// decision is one turn — the shared rule the decision-stream folders use.
	if abi.RedundantDecisionEvent(ev) {
		return Turn{}, false
	}
	switch ev.Kind {
	case abi.EvDecide, abi.EvDeny, abi.EvResultDeny, abi.EvQuarantine, abi.EvVDSOHit:
		// analysis-bearing kinds proceed
	default:
		return Turn{}, false
	}

	t := Turn{Labels: map[string]string{}}
	if c := ev.Call; c != nil {
		t.TraceID = c.TraceID
		t.Tool = c.Tool
		t.ArgsDigest = refDigest(c.Args)
		// Producer-stamped query/labels ride the call's OPEN Meta.
		if c.Meta != nil {
			if q, ok := c.Meta["query"]; ok {
				t.Query = q
			}
			for k, v := range c.Meta {
				if k == "query" {
					continue
				}
				t.Labels[k] = v
			}
		}
	}
	// Default the verdict label from the event kind so a kind without a Verdict
	// object (a VDSO hit) is still legible; a real Verdict overrides it.
	switch ev.Kind {
	case abi.EvDeny, abi.EvResultDeny:
		t.Verdict = "DENY"
	case abi.EvQuarantine:
		t.Verdict = "QUARANTINE"
	case abi.EvVDSOHit:
		t.Verdict = "VDSO_HIT"
	}
	if v := ev.Verdict; v != nil {
		t.Verdict = verdictName(v.Kind)
		t.Reason = abi.ReasonName(v.Reason)
	}
	if res := ev.Result; res != nil {
		t.ResultDigest = refDigest(res.Payload)
		t.Taint = taintName(res.Payload.Taint)
	}
	if ev.Kind == abi.EvVDSOHit {
		t.CacheHit = true
		t.Materialized = "HIT"
	}
	// OPEN telemetry: query text, cost, timestamp, materialization, cache-hit can all
	// ride Event.Fields (the producer's enrichment channel), overriding/augmenting Meta.
	applyFields(&t, ev.Fields)
	if len(t.Labels) == 0 {
		t.Labels = nil
	}
	// A turn with no trace id has no analysis home; drop it.
	if t.TraceID == "" {
		return Turn{}, false
	}
	return t, true
}

// applyFields folds the OPEN Event.Fields telemetry into the Turn. Each key is
// optional and typed defensively (a wrong-typed value is ignored, never panics).
func applyFields(t *Turn, f map[string]any) {
	if f == nil {
		return
	}
	if q, ok := f["query"].(string); ok && q != "" {
		t.Query = q
	}
	if ts, ok := asInt64(f["ts_unix_nano"]); ok {
		t.TSUnixNano = ts
	}
	if n, ok := asInt(f["tokens"]); ok {
		t.TokenEstimate = n
	}
	if b, ok := asInt64(f["bytes"]); ok {
		t.Bytes = b
	}
	if m, ok := f["materialized"].(string); ok && m != "" {
		t.Materialized = m
	}
	if hit, ok := f["cache_hit"].(bool); ok {
		t.CacheHit = hit
	}
}

func asInt(v any) (int, bool) {
	switch n := v.(type) {
	case int:
		return n, true
	case int64:
		return int(n), true
	case float64:
		return int(n), true
	}
	return 0, false
}

func asInt64(v any) (int64, bool) {
	switch n := v.(type) {
	case int64:
		return n, true
	case int:
		return int64(n), true
	case float64:
		return int64(n), true
	}
	return 0, false
}

func refDigest(r abi.Ref) string {
	if r.Digest != "" {
		return r.Digest
	}
	if r.Kind == abi.RefInline && len(r.Inline) > 0 {
		sum := sha256.Sum256(r.Inline)
		return "sha256:" + hex.EncodeToString(sum[:])
	}
	return ""
}

func verdictName(k abi.VerdictKind) string {
	switch k {
	case abi.VerdictAllow:
		return "ALLOW"
	case abi.VerdictDeny:
		return "DENY"
	case abi.VerdictTransform:
		return "TRANSFORM"
	case abi.VerdictQuarantine:
		return "QUARANTINE"
	case abi.VerdictRequireWitness:
		return "WITNESS"
	case abi.VerdictDefer:
		return "DEFER"
	case abi.VerdictIndeterminate:
		return "INDETERMINATE"
	}
	return "K" + itoa(int(k))
}

func taintName(t abi.TaintLabel) string {
	switch t {
	case abi.TaintTrusted:
		return "trusted"
	case abi.TaintTainted:
		return "tainted"
	case abi.TaintQuarantined:
		return "quarantined"
	}
	return ""
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	neg := n < 0
	if neg {
		n = -n
	}
	var b [20]byte
	i := len(b)
	for n > 0 {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
	}
	if neg {
		i--
		b[i] = '-'
	}
	return string(b[i:])
}

// ---------------------------------------------------------------------------
// Process-global registered instance — opt-in via Enable (mirrors journal).
// ---------------------------------------------------------------------------

var (
	activeMu sync.Mutex
	active   *Recorder
)

// Default returns the registered process-global Recorder, or nil if none was enabled.
// A front door (the gateway / fak guard) reads this to export the trajectory corpus.
func Default() *Recorder {
	activeMu.Lock()
	defer activeMu.Unlock()
	return active
}

// Enable turns trajectory recording ON: it builds a Recorder (EmbedQueries follows
// the argument), registers it as ONE emitter against the frozen ABI, and returns it.
// It is IDEMPOTENT — a second Enable returns the existing recorder without double-
// registering (the ABI has no unregister), so the first enablement wins.
func Enable(embedQueries bool) *Recorder {
	activeMu.Lock()
	defer activeMu.Unlock()
	if active != nil {
		return active
	}
	r := New().EmbedQueries(embedQueries)
	active = r
	abi.RegisterEmitter(r)
	return r
}

// sortedTraceIDs is a small helper for deterministic iteration when callers want
// traces in lexical (not encounter) order — used by report renderers/tests.
func sortedTraceIDs(r *Recorder) []string {
	ids := r.Traces()
	sort.Strings(ids)
	return ids
}

var _ = sortedTraceIDs // exported-equivalent helper retained for report use

// init wires the opt-in front door, mirroring the journal: trajectory recording is
// OFF unless FAK_TRAJECTORY is set to a truthy value, so a benchmark or a unit test
// never pays to record. FAK_TRAJECTORY_EMBED additionally turns on per-turn simhash
// embedding (a gardening deployment wants vectors; an audit-only one does not). The
// blank import of this package in internal/registrations is what makes this init
// fire before the kernel boots — the same enablement seam as FAK_AUDIT_JOURNAL.
func init() {
	if !truthy(os.Getenv("FAK_TRAJECTORY")) {
		return
	}
	r := Enable(truthy(os.Getenv("FAK_TRAJECTORY_EMBED")))
	if path := strings.TrimSpace(os.Getenv("FAK_INFO_TOKEN_DESTINATION_SNAPSHOT")); path != "" {
		interval := DefaultTokenDestinationRefreshInterval
		if configured, err := time.ParseDuration(strings.TrimSpace(os.Getenv("FAK_TRAJECTORY_TOKEN_DESTINATION_INTERVAL"))); err == nil && configured > 0 {
			interval = configured
		}
		_ = r.StartTokenDestinationPublisher(path, interval)
	}
}

// truthy reads an env toggle: "1", "true", "yes", "on" (case-insensitive) enable;
// everything else (including unset) is off.
func truthy(s string) bool {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "1", "true", "yes", "on":
		return true
	}
	return false
}
