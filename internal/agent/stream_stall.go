package agent

// stream_stall.go adds an IDLE-READ deadline to the streaming upstream paths
// (StreamAnthropicRaw, CompleteStream). The planner's *http.Client carries only a
// whole-request Timeout (plannerTimeout, raised to 600s by `fak guard` so a long but
// HEALTHY extended-thinking turn is not cut off mid-stream). That timeout cannot tell a
// long-but-progressing turn apart from one where the upstream API STALLED mid-stream —
// it sent headers and some frames, then went silent (a transient overload / "API
// issue"). With a 600s whole-request ceiling, that stall blocks the SSE scanner on
// resp.Body.Read for the full ten minutes, which the operator experiences as a hang.
//
// The fix is the shape the repo's own boundarylint rule documents for streamed bodies:
// an inter-byte (idle) deadline rather than a whole-request one. stallReader wraps the
// response body and arms a one-shot timer around each Read; any Read that returns bytes
// re-arms it, so a stream emitting steady deltas / `ping` events / SSE keepalives never
// trips. Only a window of true silence fires the timer, which closes the body to unblock
// the read, and the Read is then reported as ErrUpstreamStalled — distinct from a normal
// EOF or a client cancel so the gateway can log the cause and the test can assert it.
//
// That byte deadline alone answers "is the socket alive?", NOT "is the turn advancing?"
// (#5486). On the Anthropic wire a keepalive `ping` is bytes like any other, so an upstream
// that wedged the generation but still emits keepalives re-arms the idle window forever and
// is indistinguishable from a healthy stream — which is exactly the transient-overload shape
// the deadline was written to catch, and it blocks for the whole 600s ceiling instead. So
// stallReader carries TWO deadlines answering two different questions:
//
//   - LIVENESS (bytes) — the idle timer above. `ping` re-arms it, and should.
//   - PROGRESS (content) — a second, longer timer (the planner's StreamProgressTimeout config
//     field, resolved by streamProgressWindow) armed when the body is wrapped and re-armed
//     ONLY through noteProgress, which the SSE decode loops call for a
//     frame that advances the TURN (content_block_start/delta, message_delta, a finish reason,
//     a tool-call fragment) and deliberately NOT for `ping`/keepalive frames.
//
// Whichever fires first closes the body the same way; stallCause names which one, so the
// UpstreamStalledError the gateway logs says whether the socket died or the turn wedged.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// stallKindIdle, stallKindNoProgress, stallKindMaxDuration, and stallKindFirstToken name WHICH
// deadline tripped a stallReader, carried on UpstreamStalledError so the operator log separates
// "the upstream went silent on the wire" from "the upstream kept the socket warm with keepalives
// but never advanced the turn" from "the stream outlived its absolute max-duration budget" from
// "a BUFFERED completion produced no first token within the watchdog window". All four are stalls
// to the gateway (a 504 upstream_stalled); only the cause differs.
const (
	stallKindIdle        = "idle"
	stallKindNoProgress  = "no-progress"
	stallKindMaxDuration = "max-duration"
	stallKindFirstToken  = "first-token"
)

// ErrUpstreamStalled is the sentinel a streaming read returns when the upstream produced
// no bytes for a full idle window — the upstream went silent mid-stream. It is wrapped by
// UpstreamStalledError (which carries the window) so callers can match either form with
// errors.Is / errors.As. It is deliberately distinct from io.EOF (a clean close) and from
// a client context cancel, so a stall is never misreported as a normal end-of-stream.
var ErrUpstreamStalled = errors.New("agent: upstream stream stalled (no bytes within idle window)")

// UpstreamStalledError is returned by the streaming planner paths (CompleteStream,
// StreamAnthropicRaw) when the upstream SSE stream STALLED — it opened (headers + maybe
// some frames) but then emitted nothing for a full idle window. Unlike
// UpstreamUnreachableError (the upstream was never reached) or UpstreamStatusError (it
// answered with a non-200), this fires AFTER a healthy start, so the gateway has usually
// already begun streaming to the client; the gateway maps it to a terminal SSE error
// frame the same way it does any mid-stream upstream error. Idle carries the window that
// elapsed for the OPERATOR LOG; Err is the underlying ErrUpstreamStalled for errors.Is.
//
// Kind names WHICH deadline elapsed — stallKindIdle (no bytes at all) or stallKindNoProgress
// (keepalives kept arriving but no frame advanced the turn, #5486). The zero value reads as
// the idle case, so an existing keyed literal keeps its old meaning.
type UpstreamStalledError struct {
	Idle time.Duration
	Kind string
	Err  error
}

// Error formats the elapsed window, naming the no-progress and max-duration cases distinctly
// so an operator reading the log is not told "silent" about an upstream that was in fact
// still pinging, or "idle" about a stream that was ended by its absolute budget.
func (e *UpstreamStalledError) Error() string {
	switch e.Kind {
	case stallKindNoProgress:
		return fmt.Sprintf("planner: upstream stalled after %s with no content progress (keepalives only)", e.Idle)
	case stallKindMaxDuration:
		return fmt.Sprintf("planner: upstream stream ended by max-duration bound after %s", e.Idle)
	case stallKindFirstToken:
		return fmt.Sprintf("planner: no first token within %s (buffered first-token watchdog)", e.Idle)
	default:
		return fmt.Sprintf("planner: upstream stalled after %s idle", e.Idle)
	}
}

// Unwrap returns the underlying ErrUpstreamStalled sentinel for errors.Is/As.
func (e *UpstreamStalledError) Unwrap() error { return e.Err }

// NewFirstTokenStalledError builds the typed first-token watchdog error emitted when a
// BUFFERED planner call produces no completion (no first token) within the watchdog window.
func NewFirstTokenStalledError(window time.Duration) *UpstreamStalledError {
	return &UpstreamStalledError{Idle: window, Kind: stallKindFirstToken, Err: ErrUpstreamStalled}
}

// IsFirstTokenStall reports whether err is (or wraps) the buffered first-token watchdog error.
func IsFirstTokenStall(err error) bool {
	var e *UpstreamStalledError
	return errors.As(err, &e) && e.Kind == stallKindFirstToken
}

// FirstTokenWatchdogTimeout is the backend-blind first-token window for the buffered
// completion path (DefaultStreamStallTimeout, 60s). A server that knows its chat backend or
// carries an explicit override resolves its effective window and source through
// ResolveFirstTokenWatchdog or ResolveFirstTokenWatchdogExplicitHostBound instead (#13608).
func FirstTokenWatchdogTimeout() time.Duration {
	d, _ := ResolveFirstTokenWatchdog(0, false)
	return d
}

// CPUBackendFirstTokenWatchdogTimeout is the buffered first-token window a server defaults to
// when its in-kernel chat decodes on the CPU backend. A cold or long prompt against a large
// model on a CPU backend (for example a ~30 GiB resident Q4K model on an integrated-APU host)
// legitimately needs minutes of prefill before its first token, so the 60s backend-blind
// default aborted the very first real request as upstream_stalled. It is pinned to the top of
// the [StreamStallMinTimeout, StreamStallMaxTimeout] band (streamStallMaxS): the largest window
// an explicit override itself could ask for, so the default never exceeds it.
const CPUBackendFirstTokenWatchdogTimeout = streamStallMaxS * time.Second

// FirstTokenWatchdogSource names where an effective first-token window came from, so a
// server can print the window together with the reason it has that value.
type FirstTokenWatchdogSource string

const (
	// FirstTokenWatchdogSourceExplicit: an explicit in-band [5s, 600s] duration override
	// (replaces the retired FAK_STREAM_STALL_TIMEOUT_S environment input, #13608).
	FirstTokenWatchdogSourceExplicit FirstTokenWatchdogSource = "explicit"
	// FirstTokenWatchdogSourceCPUBackend: no override; the chat decodes on the CPU backend.
	FirstTokenWatchdogSourceCPUBackend FirstTokenWatchdogSource = "cpu-backend default"
	// FirstTokenWatchdogSourceCPUOffloadExperts: no override; a device-backend chat whose routed
	// experts are CPU-offloaded or streamed from the host, so prefill is host-bound.
	FirstTokenWatchdogSourceCPUOffloadExperts FirstTokenWatchdogSource = "cpu-offload-experts default"
	// FirstTokenWatchdogSourceProxyUpstream: no override; the chat proxies an upstream engine. A
	// buffered proxied turn has no first token before the whole upstream completion, so the
	// window bounds the entire agent turn, which a local engine can take minutes to produce.
	FirstTokenWatchdogSourceProxyUpstream FirstTokenWatchdogSource = "proxy-upstream default"
	// FirstTokenWatchdogSourceMetalContext: no override; a Metal Inkling-2 serve whose context
	// is long enough that a cold full-context prefill outlasts the idle default.
	FirstTokenWatchdogSourceMetalContext FirstTokenWatchdogSource = "metal-context default"
	// FirstTokenWatchdogSourceDefault: no override; the backend-blind stream idle default.
	FirstTokenWatchdogSourceDefault FirstTokenWatchdogSource = "default"
)

// ResolveFirstTokenWatchdog resolves the buffered first-token window and its source from an
// explicit duration input (replacing the retired FAK_STREAM_STALL_TIMEOUT_S read, #13608).
// An explicit duration in [StreamStallMinTimeout, StreamStallMaxTimeout] ([5s, 600s]) wins with
// FirstTokenWatchdogSourceExplicit; zero, negative, or out-of-band values fall back to
// CPUBackendFirstTokenWatchdogTimeout (600s) when cpuBackend is true and
// DefaultStreamStallTimeout (60s) otherwise.
//
// Only the FIRST-TOKEN window is backend-aware. The inter-byte stall deadline
// (ResolveStreamStallTimeout / HTTPPlanner.StreamStallTimeout) guards HTTP upstream reads, never
// the in-kernel CPU decode, so it keeps its 60s default and upstream stall detection is unchanged.
func ResolveFirstTokenWatchdog(explicit time.Duration, cpuBackend bool) (time.Duration, FirstTokenWatchdogSource) {
	return ResolveFirstTokenWatchdogExplicitHostBound(explicit, cpuBackend, false)
}

// ResolveFirstTokenWatchdogHostBound resolves the backend-default first-token window and source
// without an explicit override for a chat whose prefill may be host-bound via cpuBackend or
// cpuOffloadExperts. Callers carrying an explicit duration use
// ResolveFirstTokenWatchdogExplicitHostBound (#13608).
func ResolveFirstTokenWatchdogHostBound(cpuBackend, cpuOffloadExperts bool) (time.Duration, FirstTokenWatchdogSource) {
	return ResolveFirstTokenWatchdogExplicitHostBound(0, cpuBackend, cpuOffloadExperts)
}

// ResolveFirstTokenWatchdogExplicitHostBound resolves the buffered first-token window and its
// source from an explicit duration override plus host-bound backend flags (#13608). Explicit
// durations in [5s, 600s] win under FirstTokenWatchdogSourceExplicit; otherwise cpuBackend
// selects 600s (FirstTokenWatchdogSourceCPUBackend), cpuOffloadExperts selects 600s
// (FirstTokenWatchdogSourceCPUOffloadExperts), and all other deployments take 60s
// (FirstTokenWatchdogSourceDefault).
func ResolveFirstTokenWatchdogExplicitHostBound(explicit time.Duration, cpuBackend, cpuOffloadExperts bool) (time.Duration, FirstTokenWatchdogSource) {
	if explicit >= StreamStallMinTimeout && explicit <= StreamStallMaxTimeout {
		return explicit, FirstTokenWatchdogSourceExplicit
	}
	if cpuBackend {
		return CPUBackendFirstTokenWatchdogTimeout, FirstTokenWatchdogSourceCPUBackend
	}
	if cpuOffloadExperts {
		return CPUBackendFirstTokenWatchdogTimeout, FirstTokenWatchdogSourceCPUOffloadExperts
	}
	return DefaultStreamStallTimeout, FirstTokenWatchdogSourceDefault
}

// ResolveFirstTokenWatchdog resolves this planner's FirstTokenTimeout field against cpuBackend.
func (p *HTTPPlanner) ResolveFirstTokenWatchdog(cpuBackend bool) (time.Duration, FirstTokenWatchdogSource) {
	var explicit time.Duration
	if p != nil {
		explicit = p.FirstTokenTimeout
	}
	return ResolveFirstTokenWatchdog(explicit, cpuBackend)
}

// SoftProgressStall is the evidence a soft no-progress deadline hands to its observer BEFORE
// any destructive recovery (#10638). It mirrors the sanitized facts the offline audit consumes
// (#10634): how long the TURN has been silent (ElapsedSinceProgress), the soft window that
// elapsed, and how many retry attempts the upstream is on — so an operator can see a
// stalled-but-alive turn, and its place in the retry budget, WITHOUT the gateway having killed
// it. It carries counts and durations only: no prompt or output content ever appears in one.
type SoftProgressStall struct {
	ElapsedSinceProgress time.Duration
	Window               time.Duration
	RetryAttempt         int
}

// stallReader wraps a streaming response body with an inter-byte (idle) deadline. A
// single time.AfterFunc timer is re-armed before each Read and stopped after it returns;
// a Read that delivers bytes therefore resets the window, while a Read that blocks longer
// than the window lets the timer fire. The timer callback closes the wrapped body (the
// only way to unblock a Read parked in the transport) and records that the close was a
// stall, so the now-returning Read can be reported as ErrUpstreamStalled rather than the
// raw "use of closed connection" the close produces. A normal io.EOF or a client cancel
// (which closes the body from elsewhere with tripped still false) passes through verbatim.
//
// The reader carries up to THREE deadlines answering different questions:
//   - LIVENESS (bytes) — the idle timer above. `ping` re-arms it, and should.
//   - PROGRESS (content) — a second, longer timer (the planner's StreamProgressTimeout config
//     field, resolved by streamProgressWindow) armed when the body is wrapped and re-armed
//     ONLY through noteProgress, which the SSE decode loops call for a
//     frame that advances the TURN (content_block_start/delta, message_delta, a finish reason,
//     a tool-call fragment) and deliberately NOT for `ping`/keepalive frames.
//   - MAX-DURATION (absolute budget) — a third timer armed once when the stream opens, never
//     re-armed by bytes or progress, that ends a stream outliving its configured total budget.
//     Default OFF (zero window). When armed, it fires exactly once at the configured deadline.
type stallReader struct {
	rc     io.ReadCloser
	window time.Duration
	timer  *time.Timer

	// progressWindow/progressTimer are the SECOND deadline (#5486): it runs continuously
	// from the moment the body is wrapped and is reset only by noteProgress, never by a
	// mere Read. A keepalive-only upstream therefore trips it even though every byte it
	// sends keeps re-arming the idle timer above.
	progressWindow time.Duration
	progressTimer  *time.Timer

	// maxDurationWindow/maxDurationTimer are the THIRD deadline (#10672): armed once at
	// stream open with the absolute total-duration budget (FAK_STREAM_MAX_DURATION_S).
	// Never re-armed by bytes or progress — it is the hard ceiling a HEALTHY stream cannot
	// outlive. Zero means OFF (the default, preserving all existing behavior).
	maxDurationWindow time.Duration
	maxDurationTimer  *time.Timer

	// softProgressWindow/softProgressTimer are the SOFT, NON-TERMINAL twin of the progress
	// deadline (#10638). It is armed and re-armed exactly like progressTimer, but its
	// callback does NOT close the body: it captures a diagnostic/receipt (elapsed since the
	// last progress, retry attempt) FIRST, then lets the stream keep running so the hard
	// progressWindow remains the only thing that ends a healthy-but-slow turn. softFired
	// makes it strike at most once per silent interval, so a minutes-long silence produces one
	// checkpoint rather than a ticker storm; noteProgress clears it. Zero means OFF.
	softProgressWindow time.Duration
	softProgressTimer  *time.Timer
	softFired          bool
	onSoftStall        func(SoftProgressStall)

	// computeHB optionally decouples stall checks from wall-clock elapsed time by tracking
	// owner-side compute forward ticks (prefill/decode steps). When nil, behavior is
	// byte-for-byte identical to wall-clock/byte timers.
	computeHB          *ComputeProgressHeartbeat
	lastIdleComputeSeq uint64
	lastProgComputeSeq uint64

	mu            sync.Mutex
	tripped       bool          // a timer fired and closed rc — the next Read error is a stall
	kind          string        // which deadline fired: stallKindIdle, stallKindNoProgress, or stallKindMaxDuration
	trippedWindow time.Duration // effective window that tripped (for diagnostic reporting)
	closed        bool          // rc has been closed (by Close or a timer) — close exactly once
	sawByte       bool          // the upstream delivered at least one body byte; before that, prefill is still running
}

// ComputeProgressHeartbeat tracks owner-side compute forward progress (such as
// prefill/decode steps or forward layer ticks) independently of wire bytes or
// elapsed wall-clock time. A watchdog attached to this heartbeat stalls only
// after a full window with zero compute forward ticks.
type ComputeProgressHeartbeat struct {
	seq      atomic.Uint64
	lastNano atomic.Int64
}

// NewComputeProgressHeartbeat creates a heartbeat anchored at the current time.
func NewComputeProgressHeartbeat() *ComputeProgressHeartbeat {
	hb := &ComputeProgressHeartbeat{}
	hb.lastNano.Store(time.Now().UnixNano())
	return hb
}

// Tick records one forward compute step and refreshes the heartbeat timestamp.
func (h *ComputeProgressHeartbeat) Tick() {
	if h == nil {
		return
	}
	now := time.Now().UnixNano()
	for {
		prev := h.lastNano.Load()
		target := now
		if target < prev {
			target = prev
		}
		if h.lastNano.CompareAndSwap(prev, target) {
			break
		}
	}
	h.seq.Add(1)
}

// Seq returns the monotonic count of recorded compute forward ticks.
func (h *ComputeProgressHeartbeat) Seq() uint64 {
	if h == nil {
		return 0
	}
	return h.seq.Load()
}

// LastTickAt returns the timestamp of the most recent Tick (or creation time if none).
func (h *ComputeProgressHeartbeat) LastTickAt() time.Time {
	if h == nil {
		return time.Time{}
	}
	ns := h.lastNano.Load()
	if ns == 0 {
		return time.Time{}
	}
	return time.Unix(0, ns)
}

type computeProgressHeartbeatKey struct{}

// WithComputeProgressHeartbeat attaches hb to ctx so streaming wrappers can
// decouple stall detection from elapsed wall time while compute ticks advance.
func WithComputeProgressHeartbeat(ctx context.Context, hb *ComputeProgressHeartbeat) context.Context {
	if ctx == nil || hb == nil {
		return ctx
	}
	return context.WithValue(ctx, computeProgressHeartbeatKey{}, hb)
}

func computeProgressHeartbeatFromContext(ctx context.Context) *ComputeProgressHeartbeat {
	if ctx == nil {
		return nil
	}
	hb, _ := ctx.Value(computeProgressHeartbeatKey{}).(*ComputeProgressHeartbeat)
	return hb
}

// newStallReader wraps rc with an idle (inter-byte) deadline of window, a content
// PROGRESS deadline of progressWindow, and an absolute MAX-DURATION deadline of
// maxDurationWindow. A non-positive window disables the corresponding deadline (that
// half of the reader is a transparent pass-through), so a caller can opt out without a
// branch at the call site. A progressWindow shorter than window is raised to window: the
// progress deadline is by construction the outer, more forgiving one, and letting it
// undercut the byte deadline would only mislabel a plain dead socket.
func newStallReader(rc io.ReadCloser, window, progressWindow, maxDurationWindow time.Duration) *stallReader {
	return newStallReaderWithHeartbeat(rc, window, progressWindow, maxDurationWindow, nil)
}

func newStallReaderWithHeartbeat(rc io.ReadCloser, window, progressWindow, maxDurationWindow time.Duration, hb *ComputeProgressHeartbeat) *stallReader {
	if progressWindow > 0 && progressWindow < window {
		progressWindow = window
	}
	s := &stallReader{
		rc:                 rc,
		window:             window,
		progressWindow:     progressWindow,
		maxDurationWindow:  maxDurationWindow,
		computeHB:          hb,
		lastIdleComputeSeq: hb.Seq(),
		lastProgComputeSeq: hb.Seq(),
	}
	if window > 0 {
		// Create the timer already stopped; Read arms it per call. AfterFunc has no
		// channel to drain, so Stop/Reset alone manage its lifecycle cleanly.
		s.timer = time.AfterFunc(window, func() { s.onDeadline(stallKindIdle) })
		s.timer.Stop()
	}
	if progressWindow > 0 {
		// Armed immediately and left running: the turn has made no progress yet, and the
		// clock on "no content since the stream opened" starts when the stream opens.
		s.progressTimer = time.AfterFunc(progressWindow, func() { s.onDeadline(stallKindNoProgress) })
	}
	if maxDurationWindow > 0 {
		// Armed once at stream open, never re-armed. This is the absolute budget ceiling.
		s.maxDurationTimer = time.AfterFunc(maxDurationWindow, func() { s.onDeadline(stallKindMaxDuration) })
	}
	return s
}

// onDeadline handles timer expiration for idle, content-progress, and max-duration
// deadlines. When a ComputeProgressHeartbeat is attached to idle/progress checks and
// ticks have advanced within the last window, it re-arms the timer for the remaining
// budget rather than closing rc — stalling only on zero compute progress.
func (s *stallReader) onDeadline(kind string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return
	}
	window := s.windowForKindLocked(kind)
	if s.computeHB != nil && kind != stallKindMaxDuration && window > 0 {
		curSeq := s.computeHB.Seq()
		lastTick := s.computeHB.LastTickAt()
		sinceTick := time.Since(lastTick)
		var prevSeq *uint64
		var timer *time.Timer
		switch kind {
		case stallKindIdle:
			prevSeq = &s.lastIdleComputeSeq
			timer = s.timer
		case stallKindNoProgress:
			prevSeq = &s.lastProgComputeSeq
			timer = s.progressTimer
		}
		if prevSeq != nil && timer != nil && curSeq > *prevSeq && sinceTick < window {
			*prevSeq = curSeq
			remaining := window - sinceTick
			if remaining > 0 {
				timer.Reset(remaining)
				return
			}
		}
	}
	s.tripLocked(kind, window)
}

func (s *stallReader) windowForKindLocked(kind string) time.Duration {
	switch kind {
	case stallKindNoProgress:
		return s.progressWindow
	case stallKindMaxDuration:
		return s.maxDurationWindow
	default:
		return s.idleWindowLocked()
	}
}

// trip is the timer callback for direct callers: record the stall kind and close rc.
func (s *stallReader) trip(kind string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.tripLocked(kind, s.windowForKindLocked(kind))
}

func (s *stallReader) tripLocked(kind string, window time.Duration) {
	if s.closed {
		return
	}
	s.tripped = true
	s.kind = kind
	s.trippedWindow = window
	s.closed = true
	_ = s.rc.Close()
}

// noteProgress records that the stream advanced the TURN and re-arms the progress deadline.
// Callers MUST NOT call it for a `ping`/keepalive frame: re-arming on a frame that carries
// no content is precisely the defect this deadline closes (#5486) — an upstream warm enough
// to ping while producing nothing is the stalled-but-warm case worth catching. Safe to call
// from the decode loop while a Read is parked; a no-op once the reader is closed.
func (s *stallReader) noteProgress() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return
	}
	if s.progressTimer != nil {
		s.progressTimer.Reset(s.progressWindow)
	}
	// A real progress frame resets the SOFT diagnostic interval too, and re-arms it for the
	// next silence: progress is exactly the event that means "the last checkpoint is stale".
	if s.softProgressTimer != nil {
		s.softFired = false
		s.softProgressTimer.Reset(s.softProgressWindow)
	}
}

// stallCause names the deadline that tripped this reader and the window it enforced, so the
// caller can build an UpstreamStalledError that reports the real cause and a TRUTHFUL
// elapsed window rather than assuming the idle one. A reader that has not tripped reports
// the idle deadline, the one that would fire next.
func (s *stallReader) stallCause() (string, time.Duration) {
	s.mu.Lock()
	defer s.mu.Unlock()
	switch s.kind {
	case stallKindNoProgress:
		return stallKindNoProgress, s.progressWindow
	case stallKindMaxDuration:
		return stallKindMaxDuration, s.maxDurationWindow
	default:
		return stallKindIdle, s.idleWindowLocked()
	}
}

// idleWindowLocked is the idle deadline the next Read arms. Before the first body byte the
// upstream may still be prefilling, and llama.cpp-style servers emit nothing during prefill:
// a 45k-token prompt at ~150 tok/s is ~300s of legitimate silence, so the 60s inter-byte
// window cancelled it and the retry repeated the prefill. Until a byte arrives the idle
// deadline is therefore the (longer) content-progress window; after it, the inter-byte window.
// Callers hold s.mu.
func (s *stallReader) idleWindowLocked() time.Duration {
	if !s.sawByte && s.progressWindow > s.window {
		return s.progressWindow
	}
	return s.window
}

// armSoftProgress attaches the SOFT, NON-TERMINAL no-progress deadline (#10638): after
// softWindow without a turn-advancing frame, onStall is invoked ONCE with the elapsed silence
// and the current retry attempt, and the stream is left RUNNING. It is the diagnostic rung
// that must precede the destructive progress deadline: an operator gets a checkpoint and a
// receipt while a slow-but-alive turn still has every chance to finish, instead of only a
// terminal 5xx after the fact. A non-positive softWindow (or a nil callback) leaves the soft
// deadline disabled, preserving the prior behavior byte-for-byte. retryAttempt reads the
// per-call attempt count so the receipt names which attempt the silence fell on.
func (s *stallReader) armSoftProgress(softWindow time.Duration, retryAttempt func() int, onStall func(SoftProgressStall)) {
	if softWindow <= 0 || onStall == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return
	}
	s.softProgressWindow = softWindow
	s.onSoftStall = onStall
	// Armed immediately: the clock on "no progress since the stream opened" starts at open,
	// exactly like the hard progress deadline.
	s.softProgressTimer = time.AfterFunc(softWindow, func() { s.softStrike(retryAttempt) })
}

// softStrike is the soft deadline's callback: it records the diagnostic ONCE per silent
// interval and NEVER closes the body. It runs the observer OUTSIDE the mutex (the observer
// writes a durable receipt and may block on IO) and re-arms only when the reader is still
// open. Once the hard deadline later fires, trip() closes the body and any queued soft strike
// sees closed and returns without a duplicate.
func (s *stallReader) softStrike(retryAttempt func() int) {
	s.mu.Lock()
	if s.closed || s.softProgressTimer == nil || s.softFired {
		s.mu.Unlock()
		return
	}
	s.softFired = true
	window := s.softProgressWindow
	observer := s.onSoftStall
	s.mu.Unlock()
	if observer == nil {
		return
	}
	attempt := 0
	if retryAttempt != nil {
		attempt = retryAttempt()
	}
	observer(SoftProgressStall{ElapsedSinceProgress: window, Window: window, RetryAttempt: attempt})
}

// Read arms the idle timer for window, performs one underlying Read, then stops the timer.
// The mutex is never held across the blocking rc.Read — only around the small tripped/closed
// bookkeeping — so the timer callback can fire and close the body WHILE this Read is parked,
// which is exactly how the parked Read gets unblocked. A post-trip error is mapped to
// ErrUpstreamStalled; any other error (including io.EOF and a context cancel) is returned
// unchanged.
// Note: the max-duration timer is armed ONCE at stream open (in newStallReader) and is
// never re-armed by Read — it is the absolute budget ceiling.
func (s *stallReader) Read(p []byte) (int, error) {
	if s.timer != nil {
		s.mu.Lock()
		window := s.idleWindowLocked()
		if s.computeHB != nil {
			s.lastIdleComputeSeq = s.computeHB.Seq()
		}
		closed := s.closed
		s.mu.Unlock()
		if !closed {
			s.timer.Reset(window)
		}
	}
	n, err := s.rc.Read(p)
	if s.timer != nil {
		s.timer.Stop()
	}
	s.mu.Lock()
	if n > 0 {
		s.sawByte = true
	}
	tripped := s.tripped
	s.mu.Unlock()
	if err != nil && tripped {
		return n, ErrUpstreamStalled
	}
	return n, err
}

// Close stops all deadlines and closes the wrapped body, idempotently — an explicit defer
// and any timer callback may reach it, so the underlying body is closed exactly once.
func (s *stallReader) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil
	}
	s.closed = true
	if s.timer != nil {
		s.timer.Stop()
	}
	if s.progressTimer != nil {
		s.progressTimer.Stop()
	}
	if s.maxDurationTimer != nil {
		s.maxDurationTimer.Stop()
	}
	if s.softProgressTimer != nil {
		s.softProgressTimer.Stop()
	}
	return s.rc.Close()
}

// ComputeProgressWatchdog wraps an io.ReadCloser with stall detection whose
// idle and content-progress deadlines track a ComputeProgressHeartbeat rather
// than wall-clock duration alone. Advancing compute ticks keep the stream
// open past the wall-clock/idle horizon; zero compute progress for a full
// window fails with *UpstreamStalledError wrapping ErrUpstreamStalled.
type ComputeProgressWatchdog struct {
	reader *stallReader
}

// NewComputeProgressWatchdog wraps rc with idle and progress stall windows
// gated on hb. Passing nil hb uses pure wire-idle/content-progress timers.
func NewComputeProgressWatchdog(rc io.ReadCloser, stallWindow, progressWindow time.Duration, hb *ComputeProgressHeartbeat) *ComputeProgressWatchdog {
	return &ComputeProgressWatchdog{
		reader: newStallReaderWithHeartbeat(rc, stallWindow, progressWindow, 0, hb),
	}
}

// Read reads from the watched stream, preserving ErrUpstreamStalled and
// *UpstreamStalledError failure semantics if a watchdog deadline trips.
func (w *ComputeProgressWatchdog) Read(p []byte) (int, error) {
	n, err := w.reader.Read(p)
	if err != nil && errors.Is(err, ErrUpstreamStalled) {
		w.reader.mu.Lock()
		kind := w.reader.kind
		idle := w.reader.trippedWindow
		if idle <= 0 {
			idle = w.reader.windowForKindLocked(kind)
		}
		w.reader.mu.Unlock()
		return n, &UpstreamStalledError{
			Idle: idle,
			Kind: kind,
			Err:  ErrUpstreamStalled,
		}
	}
	return n, err
}

// NoteProgress records a wire turn-advancing frame on the underlying reader.
func (w *ComputeProgressWatchdog) NoteProgress() {
	if w != nil && w.reader != nil {
		w.reader.noteProgress()
	}
}

// Close stops all watchdog timers and closes the underlying stream.
func (w *ComputeProgressWatchdog) Close() error {
	if w == nil || w.reader == nil {
		return nil
	}
	return w.reader.Close()
}

// DefaultStreamStallTimeout and [StreamStallMinTimeout, StreamStallMaxTimeout] define the
// inter-byte idle-read deadline and buffered first-token override band (#13608, replacing
// the retired FAK_STREAM_STALL_TIMEOUT_S ambient input). 60s sits comfortably above
// Anthropic's few-second ping/keepalive cadence and normal cached-prompt prefill gaps while
// staying an order of magnitude under the 600s whole-request ceiling `fak guard` sets.
const (
	DefaultStreamStallTimeout = 60 * time.Second
	StreamStallMinTimeout     = streamStallMinS * time.Second
	StreamStallMaxTimeout     = streamStallMaxS * time.Second

	defaultStreamStallTimeout = DefaultStreamStallTimeout
	streamStallMinS           = 5
	streamStallMaxS           = 600
)

// ResolveStreamStallTimeout resolves an explicit inter-byte idle-stall duration into the
// effective window newStallReader arms. Zero, negative, or out-of-band values outside
// [StreamStallMinTimeout, StreamStallMaxTimeout] ([5s, 600s]) fall back to
// DefaultStreamStallTimeout (60s).
func ResolveStreamStallTimeout(explicit time.Duration) time.Duration {
	if explicit >= StreamStallMinTimeout && explicit <= StreamStallMaxTimeout {
		return explicit
	}
	return DefaultStreamStallTimeout
}

// streamStallWindow resolves this planner's configured StreamStallTimeout field.
func (p *HTTPPlanner) streamStallWindow() time.Duration {
	if p == nil {
		return DefaultStreamStallTimeout
	}
	return ResolveStreamStallTimeout(p.StreamStallTimeout)
}

// streamMaxDuration is the absolute total-duration deadline for a streamed turn.
// Default OFF (0 = no deadline). When set via FAK_STREAM_MAX_DURATION_S, it is clamped
// to a sane [5s, 3600s] band (1 hour ceiling — a window longer than the whole-request
// timeout could never fire, and 600s is the current whole-request floor). A stream that
// outlives this budget is ended with UpstreamStalledError{Kind: "max-duration"} so the
// gateway maps, logs, and receipts it identically to the other stall causes.
func streamMaxDuration() time.Duration {
	return envClampedTimeout("FAK_STREAM_MAX_DURATION_S", 0, 5, 3600)
}

// DefaultStreamProgressTimeout is the CONTENT-progress deadline a planner uses when its
// HTTPPlanner.StreamProgressTimeout config field is left at zero. It is the SINGLE SOURCE OF
// TRUTH for that default — the DefaultCtxViewBudget idiom — so a front door that grows a
// flag for the window defaults it to this constant rather than a bare literal and the two
// can never drift. 300s sits well above the worst prefill-to-first-token gap on a large
// cached prompt and above any extended-thinking pause (thinking streams content_block_deltas,
// which count as progress), yet under the 600s whole-request ceiling `fak guard` sets — a
// window past that ceiling could never fire.
//
// This deliberately is NOT an environment read. A behavioral deadline is configuration, not a
// credential, so it lives on the config surface (internal/envconfiglint's CONFIG_NOT_ENV
// rule); the environment is for declared secrets.
const DefaultStreamProgressTimeout = 300 * time.Second

// streamProgressMinWindow / streamProgressMaxWindow bound a configured content-progress
// deadline. Below the floor the window would undercut the idle deadline and mislabel a plain
// dead socket; above the ceiling it outlasts the 600s whole-request timeout and could never
// fire. A configured value outside the band is not honored — the default is used instead.
const (
	streamProgressMinWindow = 5 * time.Second
	streamProgressMaxWindow = 600 * time.Second
)

// streamProgressWindow resolves the planner's configured content-progress deadline into the
// window newStallReader arms. Zero (unconfigured) is DefaultStreamProgressTimeout; a NEGATIVE
// value is the explicit off switch and disables the deadline; an out-of-band positive value
// falls back to the default rather than being clamped, so a typo'd window never silently
// becomes a different real deadline.
func (p *HTTPPlanner) streamProgressWindow() time.Duration {
	switch {
	case p.StreamProgressTimeout < 0:
		return 0
	case p.StreamProgressTimeout >= streamProgressMinWindow && p.StreamProgressTimeout <= streamProgressMaxWindow:
		return p.StreamProgressTimeout
	default:
		return DefaultStreamProgressTimeout
	}
}

// DefaultStreamSoftProgressRatio derives the soft no-progress diagnostic deadline from the
// hard content-progress window when an operator has not set one: the soft strike lands at
// this fraction of the hard window, so it always fires WELL BEFORE the destructive deadline
// that ends the turn. A third of the hard window is late enough that normal long
// prefills/thinking pauses never trip it, early enough that the diagnostic has real lead time.
const DefaultStreamSoftProgressRatio = 3

// streamSoftProgressWindow resolves the planner's configured soft no-progress deadline. Zero
// (unconfigured) derives it from the hard window (hard/DefaultStreamSoftProgressRatio); a
// NEGATIVE value is the explicit off switch; an in-band positive value is honored verbatim;
// an out-of-band value falls back to the derived default. A soft window is never allowed to
// reach or exceed the hard window — a soft deadline that fires no earlier than the hard one
// would be a diagnostic with no lead time, so it is clamped to just under the hard window.
func (p *HTTPPlanner) streamSoftProgressWindow(hard time.Duration) time.Duration {
	if hard <= 0 {
		return 0
	}
	switch {
	case p.StreamSoftProgressTimeout < 0:
		return 0
	case p.StreamSoftProgressTimeout >= streamProgressMinWindow && p.StreamSoftProgressTimeout < hard:
		return p.StreamSoftProgressTimeout
	default:
		derived := hard / DefaultStreamSoftProgressRatio
		if derived <= 0 || derived >= hard {
			derived = hard / 2
		}
		return derived
	}
}

// anthropicFrameAdvancesTurn reports whether an Anthropic SSE frame moved the TURN forward
// (message_start, content_block_start/delta/stop, message_delta/stop, error) rather than
// merely proving the socket is warm. Only `ping` is excluded — it is the wire's keepalive
// and carries nothing about the generation, so counting it as progress would re-arm the
// deadline that exists to catch a pinging-but-wedged upstream (#5486). Frames that omit the
// `event:` line fall back to the payload's own "type", which is where a bare `data:` ping
// still names itself; an undecodable payload counts as progress (it is not a keepalive, and
// the byte deadline still covers the socket).
func anthropicFrameAdvancesTurn(ev AnthropicSSEEvent) bool {
	name := strings.TrimSpace(ev.Event)
	if name == "" {
		var probe struct {
			Type string `json:"type"`
		}
		if json.Unmarshal(ev.Data, &probe) == nil {
			name = strings.TrimSpace(probe.Type)
		}
	}
	return name != "ping"
}

// openAIChunkAdvancesTurn is the OpenAI-wire twin: a decoded stream chunk advances the turn
// when it carries assistant content, reasoning content, a tool-call fragment, or a finish
// reason. A role-only opener, an empty-delta keepalive chunk, or a usage-only trailer does
// not — nor do the SSE comment / non-JSON heartbeat lines the decode loop drops before ever
// reaching here, which is the OpenAI-shaped upstream's equivalent of a `ping`.
func openAIChunkAdvancesTurn(c openAIStreamChunk) bool {
	for _, ch := range c.Choices {
		d := ch.Delta
		if ch.FinishReason != "" || d.Content != "" || d.ReasoningContent != "" || len(d.ToolCalls) > 0 {
			return true
		}
	}
	return false
}

// envClampedTimeout reads a whole-second duration from env key, falling back to def when
// unset/unparseable, and accepting the override only when it lands in [minS, maxS] seconds.
// Shared by the planner whole-request timeout and the stream idle-read deadline.
func envClampedTimeout(key string, def time.Duration, minS, maxS int) time.Duration {
	if d, ok := parseBandedSeconds(os.Getenv(key), minS, maxS); ok {
		return d
	}
	return def
}

// parseBandedSeconds parses a whole-second value and reports whether it is set, parseable,
// and inside [minS, maxS]. Anything else reports false so the caller keeps its default.
func parseBandedSeconds(v string, minS, maxS int) (time.Duration, bool) {
	if v == "" {
		return 0, false
	}
	n, err := strconv.Atoi(v)
	if err != nil || n < minS || n > maxS {
		return 0, false
	}
	return time.Duration(n) * time.Second, true
}
