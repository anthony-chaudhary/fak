package agent

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"sort"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/httptrust"
)

// StreamSink receives incremental assistant CONTENT fragments as they arrive from
// the upstream model. It is the live half of a streamed turn: each call carries the
// next chunk of natural-language output the moment the provider emits it, so a
// downstream client sees a real time-to-first-token instead of waiting for the whole
// turn to finish.
//
// Tool-call deltas are deliberately NOT delivered here — they are buffered inside
// CompleteStream and returned in the final Completion, so the caller (the gateway)
// can route every proposed call through the kernel's adjudication BEFORE the client
// ever sees it. Streaming a tool call live would bypass that gate; streaming content
// does not, because content is the model's own prose, which the buffered path
// forwards verbatim too. A non-nil error returned by the sink aborts the stream
// (e.g. the client disconnected) and surfaces from CompleteStream.
//
// InKernelPlanner.CompleteStream forwards one delta per committed token ONLY when
// FAK_STREAM_INKERNEL_PER_TOKEN is enabled (default off); otherwise it degrades to a
// single post-hoc content delta after the buffered Complete finishes, byte-identical
// to the pre-seam trunk. The interface below is unchanged by that switch.
type StreamSink func(contentDelta string) error

type streamHeldActivityKey struct{}

// WithStreamHeldActivity attaches a callback CompleteStream invokes on every upstream
// delta it HOLDS off the sink (tool-call fragments, reasoning), and qualified
// opt-in prompt-processing progress. The payload stays held; the caller learns
// only that the turn is advancing, so it can commit its response and keep the
// socket warm while prefill or a long tool call is processed.
func WithStreamHeldActivity(ctx context.Context, f func()) context.Context {
	if f == nil {
		return ctx
	}
	return context.WithValue(ctx, streamHeldActivityKey{}, f)
}

func streamHeldActivity(ctx context.Context) func() {
	f, _ := ctx.Value(streamHeldActivityKey{}).(func())
	return f
}

type streamReasoningSinkKey struct{}

// WithStreamReasoningSink attaches a live channel for the reasoning text a
// streamed turn would otherwise hold until its Completion. It never carries
// content or tool-call bytes. A planner that cannot split reasoning live leaves
// it unused, so the caller still emits whatever StreamReasoningRemainder reports.
func WithStreamReasoningSink(ctx context.Context, sink StreamSink) context.Context {
	if sink == nil {
		return ctx
	}
	return context.WithValue(ctx, streamReasoningSinkKey{}, sink)
}

func streamReasoningSink(ctx context.Context) StreamSink {
	sink, _ := ctx.Value(streamReasoningSinkKey{}).(StreamSink)
	return sink
}

// StreamReasoningRemainder returns the suffix of final that a live reasoning sink
// has not delivered, given everything it did deliver. A live prefix that diverged
// from the final split cannot be retracted, so it returns "" rather than repeat it.
func StreamReasoningRemainder(streamed, final string) string {
	if !strings.HasPrefix(final, streamed) {
		return ""
	}
	return final[len(streamed):]
}

// StreamingPlanner is the optional capability a Planner advertises when it can
// stream the upstream completion token-by-token. It is a strict superset of Planner:
// CompleteStream behaves exactly like Complete (same sampling, same quarantine, same
// adjudication-relevant return shape) but invokes sink for each content fragment as
// it arrives, then returns the fully-accumulated Completion (content + buffered tool
// calls + usage + finish reason). A Planner that cannot stream simply does not
// implement this interface, and the gateway falls back to its buffered path.
type StreamingPlanner interface {
	Planner
	// StreamingSupported reports whether a live token stream is available for the
	// planner's CURRENT configuration (e.g. the OpenAI-compatible chat wire), so the
	// gateway can decide to take the streaming path WITHOUT committing to a request
	// it would have to unwind. False means callers must use Complete.
	StreamingSupported() bool
	// CompleteStream is Complete with a live content sink. On a planner whose wire
	// does not support streaming it returns ErrStreamingUnsupported without touching
	// the network, so the caller can fall back having written nothing.
	CompleteStream(ctx context.Context, sink StreamSink, messages []Message, tools []ToolDef, opts ...SampleOpt) (*Completion, error)
}

// ErrStreamingUnsupported is returned by CompleteStream when the planner's wire
// cannot stream (every non-OpenAI-compatible provider, for now). It is a sentinel so
// the gateway can distinguish "this wire can't stream, fall back cleanly" from a real
// upstream failure.
var ErrStreamingUnsupported = errors.New("agent: streaming not supported for this provider wire")

// ErrUpstreamIncompleteStream means EOF arrived without a terminal marker or
// completion of every requested choice. Content already sent to the sink remains
// partial output; held tool calls are not returned as an executable Completion.
var ErrUpstreamIncompleteStream = errors.New("agent: upstream stream ended before completion")

// ErrUpstreamStreamError is the sentinel a streaming read returns when the upstream
// (typically a routing proxy) reports a failure IN-BAND as an SSE `data:` frame carrying
// an `error` object, e.g. {"error":{"code":"upstream_truncated",...}} followed by
// `data: [DONE]`. Such a turn did not finish: treating the trailing [DONE] as a clean
// end would report a truncated turn as finish=stop.
var ErrUpstreamStreamError = errors.New("agent: upstream reported an in-band stream error")

// UpstreamStreamError carries the in-band error frame's fields. Code is normalized to a
// string whether the upstream sent it as a string or a number. Message is upstream text
// for the OPERATOR LOG only. It unwraps to ErrUpstreamStreamError for errors.Is.
type UpstreamStreamError struct {
	Type    string
	Code    string
	Message string
}

// Error formats the in-band error as "planner: upstream stream error <code>: <message>".
func (e *UpstreamStreamError) Error() string {
	code := e.Code
	if code == "" {
		code = e.Type
	}
	return fmt.Sprintf("planner: upstream stream error %s: %s", code, e.Message)
}

// Unwrap returns ErrUpstreamStreamError for errors.Is.
func (e *UpstreamStreamError) Unwrap() error { return ErrUpstreamStreamError }

// parseStreamErrorFrame decodes a chunk's `error` member, accepting an object (with a
// string or numeric code) or a bare string. It returns nil when the member is absent or null.
func parseStreamErrorFrame(raw json.RawMessage) *UpstreamStreamError {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || bytes.Equal(raw, []byte("null")) {
		return nil
	}
	var msg string
	if json.Unmarshal(raw, &msg) == nil {
		return &UpstreamStreamError{Message: msg}
	}
	var obj struct {
		Type    string          `json:"type"`
		Code    json.RawMessage `json:"code"`
		Message json.RawMessage `json:"message"`
	}
	if json.Unmarshal(raw, &obj) != nil {
		return &UpstreamStreamError{Message: truncate(raw, 400)}
	}
	return &UpstreamStreamError{Type: obj.Type, Code: jsonScalarString(obj.Code), Message: jsonScalarString(obj.Message)}
}

func jsonScalarString(raw json.RawMessage) string {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || bytes.Equal(raw, []byte("null")) {
		return ""
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}
	return truncate(raw, 400)
}

// upstreamCall is the fully-resolved input to one upstream round-trip — the shared
// product of the buffered Complete and the streaming CompleteStream. Extracting it
// guarantees both paths apply the SAME pre-send quarantine, coherence shaping,
// sampling resolution, request-model + credential pass-through, and (Anthropic)
// raw-body passthrough, so a streamed request differs from a buffered one ONLY by the
// `stream` flag in the body.
type upstreamCall struct {
	adapter      TranscriptAdapter
	url          string
	body         []byte
	apiKey       string
	upstreamBeta string
	extraHeaders map[string]string
	quarantined  int
	redacted     int                   // rung 5 (#572): messages whose content was span-redacted pre-send
	redactions   []TranscriptRedaction // the full reversible records (CAS Original) behind that count (#882)
	cacheHint    CacheHintResult
	// responsesStreamed marks a buffered caller that had to ask an OpenAI Responses
	// upstream for SSE anyway. Codex's ChatGPT-subscription backend requires stream=true,
	// but the gateway still buffers, adjudicates, and returns the client's requested shape.
	responsesStreamed bool
	// attemptsUsed is the number of upstream attempts this call consumed before a 200
	// opened the stream (set on the success path of streamConnect). It is per-call, so
	// concurrent turns on one planner never race, and it lets the soft no-progress
	// diagnostic (#10638) report which retry attempt a silent turn fell on.
	attemptsUsed int
	// slotRelease frees the soft llama-server slot pin (llama_soft_slot.go) when the
	// upstream request ends; nil when no slot was pinned.
	slotRelease   func()
	slotResidency *llamaPreparedSlot
	sampleParams  SampleParams
	// authRefreshable marks the pinned/rotating-credential path — no per-request
	// UpstreamAPIKey (the transparent passthrough hop authenticates with the client's
	// OWN key, which we must not second-guess) AND a live APIKeyFunc on the planner. On
	// this path a single upstream 401 is recoverable: the on-disk subscription token may
	// have rotated mid-flight (Claude Code rewrites .credentials.json ~hourly) or been
	// briefly torn by that rewrite, so re-resolving the credential FRESH and retrying once
	// turns an intermittent 401 into a self-healed turn. False everywhere else, so the
	// static-key and passthrough paths are byte-for-byte unchanged.
	authRefreshable bool
	// maxAttempts, when > 0, caps streamConnect retries per call (from SampleParams.MaxAttempts).
	maxAttempts int
}

// releaseSlot frees the soft llama-server slot pin, if any. Safe on a nil call.
func (c *upstreamCall) releaseSlot() {
	if c != nil && c.slotRelease != nil {
		c.slotRelease()
	}
}

// Auth-refresh outcomes reported to HTTPPlanner.AuthRefreshNotify. A 401 on the rotating-
// subscription path either RECOVERED (a fresh token was adopted and the call re-sent in place,
// so the live session healed across a re-login) or was EXHAUSTED (no fresher token appeared
// within the grace window, so the 401 is about to surface and the agent drops into its own
// /login). The two are counted apart so an operator can tell a self-healed blip from a session
// about to die.
const (
	AuthRefreshRecovered = "recovered"
	AuthRefreshExhausted = "exhausted"
)

// notifyAuthRefresh fires the planner's AuthRefreshNotify hook if set. Centralized so the three
// 401 self-heal sites (Complete, CompleteStream, StreamAnthropicRaw) report identically.
func notifyAuthRefresh(p *HTTPPlanner, outcome string, attempt int) {
	if p != nil && p.AuthRefreshNotify != nil {
		p.AuthRefreshNotify(outcome, attempt)
	}
}

// Forbidden-retry outcomes reported to HTTPPlanner.ForbiddenRetryNotify. A 403's bounded
// recovery arm either RECOVERED (a retry within the short window returned 200, so a transient
// abuse/capacity gate cleared and the live session healed in place instead of dropping into a
// spurious /login) or was EXHAUSTED (the window/attempts elapsed still 403ing, so the denial
// is the permanent entitlement kind and now surfaces with the actionable answer). Counted
// apart so an operator can tell a self-healed 403 flap from a session dying on a real
// permission denial — the same recovered/exhausted split the 401 self-heal already draws.
const (
	ForbiddenRetryRecovered = "recovered"
	ForbiddenRetryExhausted = "exhausted"
)

// notifyForbiddenRetry fires the planner's ForbiddenRetryNotify hook if set. Centralized so the
// three 403 recovery sites (Complete, CompleteStream, StreamAnthropicRaw) report identically,
// mirroring notifyAuthRefresh.
func notifyForbiddenRetry(p *HTTPPlanner, outcome string, attempt int) {
	if p != nil && p.ForbiddenRetryNotify != nil {
		p.ForbiddenRetryNotify(outcome, attempt)
	}
}

// Account-failover outcomes reported to HTTPPlanner.AccountFailoverNotify. When a 403 names an
// ACCOUNT-SCOPED wall (org/region/billing — classifyUpstream -> RemedyFailoverAccount), the arm
// either RECOVERED (a permitted sibling account's credential was adopted and the call re-sent in
// place, so a walled session healed onto a working account instead of dropping into a futile
// /login) or was EXHAUSTED (no failover target existed — every sibling walled/absent — so the
// account-scoped 403 surfaces terminally). Counted apart from the transient-403 flap because the
// cause is different (a permanent per-credential wall, not a clearing capacity gate) and so is the
// fix (swap accounts, not wait).
const (
	AccountFailoverRecovered = "recovered"
	AccountFailoverExhausted = "exhausted"
)

// Seat-rehome outcomes reported to HTTPPlanner.AccountFailoverNotify when the arm fired for a
// 429 ACCOUNT CAP (session/weekly/usage — isAccountCap429) rather than a 403 org wall. A 429
// account cap can hold for the full 5h/7d reset window (and is frequently a multi-account or
// billing condition longer than it looks), so instead of sleeping on the capped seat toward its
// named reset, the arm rehomes to a permitted sibling seat that can serve the turn now. It shares
// AccountFailoverNotify (same swap mechanism, same telemetry family) but reports a DISTINCT
// outcome so a cap-driven rehome is never conflated with an org-wall failover: RehomedSeat when a
// sibling seat was adopted and the call re-sent in place, or RehomeSeatUnavailable when no sibling
// seat was free (every one walled/capped/absent), leaving the cap-aware backoff to ride it out.
const (
	RehomedSeat           = "rehomed_seat"
	RehomeSeatUnavailable = "rehome_seat_unavailable"
)

// notifyAccountFailover fires the planner's AccountFailoverNotify hook if set. Centralized so the
// three account-failover sites (Complete, CompleteStream, StreamAnthropicRaw) report identically,
// mirroring notifyForbiddenRetry.
func notifyAccountFailover(p *HTTPPlanner, outcome string, attempt int) {
	if p != nil && outcome == AccountFailoverExhausted {
		p.failoverExhausted = true
	}
	if p != nil && p.AccountFailoverNotify != nil {
		p.AccountFailoverNotify(outcome, attempt)
	}
}

// failoverAccountCred asks the planner's AccountFailoverFunc for a REPLACEMENT credential from a
// permitted sibling account, adopting it onto this call in place. Unlike refreshAPIKeyWait — which
// polls for a FRESHER token of the SAME (walled) account and so can never escape an org-scoped
// wall — this rotates to a DIFFERENT account whose org still permits the request. reason is the
// classified remedy label (never the raw upstream body). It returns true and mutates c.apiKey when
// a failover target was found (the caller re-sends the same attempt with the new credential), or
// false when there is none — leaving the 403 to surface terminally. A nil AccountFailoverFunc (no
// sibling roster wired) makes this a no-op false, so the historical terminal-on-org-403 behavior is
// exactly preserved when failover is not configured.
func (c *upstreamCall) failoverAccountCred(p *HTTPPlanner, reason string) bool {
	if p == nil || p.AccountFailoverFunc == nil {
		return false
	}
	if newCred, ok := p.AccountFailoverFunc(reason); ok && newCred != "" && newCred != c.apiKey {
		c.apiKey = newCred
		c.extraHeaders = p.effectiveExtraHeaders()
		return true
	}
	return false
}

// failoverTransientTarget adopts a configured alternate for a transient 5xx/529
// without invoking the permanent account-wall callback.
func (c *upstreamCall) failoverTransientTarget(p *HTTPPlanner, status int) bool {
	if p == nil || p.TransientTargetFunc == nil {
		return false
	}
	if newCred, ok := p.TransientTargetFunc(status); ok && newCred != "" && newCred != c.apiKey {
		c.apiKey = newCred
		return true
	}
	return false
}

// rehomeToSiblingSeat runs the shared account-cap rehome arm behind Complete's and
// CompleteStream's 429-account-cap and 403/402-usage-overage branches: on a successful
// swap it flips triedRehome/rehomePending and clears the cap-wait so the caller re-sends
// immediately, returning true (the caller should rewind attempt and resend); on no free
// seat it reports the spent-but-fruitless rehome once and returns false so the caller
// falls through to the existing cap-aware backoff. triedRehome caps this at a single swap
// attempt per call, mirroring the 403 org-wall failover arm.
func rehomeToSiblingSeat(p *HTTPPlanner, call *upstreamCall, rs *retryState, triedRehome, rehomePending *bool, attempt int) bool {
	if *triedRehome || p == nil || p.AccountFailoverFunc == nil {
		return false
	}
	if call.failoverAccountCred(p, RehomedSeat) {
		*triedRehome = true
		*rehomePending = true
		rs.lastRetryAfter = "" // re-send immediately on the sibling seat; do not wait out the cap
		rs.lastCapWait = ""
		return true
	}
	// No free sibling seat — every one capped/walled/absent. Report the spent-but-fruitless
	// rehome so the cap-driven give-up is visible, then let the caller ride the backoff.
	notifyAccountFailover(p, RehomeSeatUnavailable, attempt)
	*triedRehome = true // one report; do not re-notify every capped attempt
	return false
}

// notifyRehomeRecovered reports, at most once, that a prior seat-rehome swap was CONFIRMED
// by this 200: the capped session adopted a permitted sibling seat and completed the turn
// in place instead of sleeping toward an hours-away reset. Shared by Complete,
// CompleteStream, and StreamAnthropicRaw, mirroring forbiddenRetryState.noteRecovered.
func notifyRehomeRecovered(p *HTTPPlanner, rehomePending *bool, attempt int) {
	if *rehomePending {
		notifyAccountFailover(p, RehomedSeat, attempt)
		*rehomePending = false
	}
}

// capRehomeAction is what a retry loop must do after the shared cap-rehome seam has recorded a
// retryable cap status and decided whether a seat swap is possible. It collapses the identical
// "rewind attempt / plain continue" tail every loop previously hand-wrote into one verdict, so
// the three loops (Complete, CompleteStream, StreamAnthropicRaw) share one decision instead of
// three copies that can drift.
type capRehomeAction int

const (
	// capRehomeResend — a sibling seat was adopted; re-send THIS attempt immediately on the new
	// credential (the caller rewinds attempt-- and continues, uncounted against the backoff budget).
	capRehomeResend capRehomeAction = iota
	// capRehomeBackoff — no swap happened (not a cap, or no free seat); ride the cap-aware backoff
	// the noted status set up (the caller plain-continues without rewinding).
	capRehomeBackoff
)

// noteRetryableCapMaybeRehome is the ONE shared seam behind every 429/403/402 cap-retry arm.
// It records the retryable status on rs (so the loop's cap-aware backoff toward the reset is
// primed either way) and then, when the status is a rehome-worthy account cap, tries ONCE to
// adopt a permitted sibling seat in place. mustRehome selects the gate:
//
//   - false (the retryable-status arm): rehome only if this is truly an ACCOUNT cap
//     (isAccountCap429 — a session/weekly/usage limit, or a generic 429 whose relayed wait is
//     longer than the client can survive). A plain transient throttle keeps its seat.
//   - true (the 403/402 usage-overage arm): the unified/overage headers ALREADY proved it a
//     recovering cap, so skip the re-test and go straight to the swap.
//
// It returns capRehomeResend when a seat was adopted (caller: attempt--; continue) or
// capRehomeBackoff otherwise (caller: continue). bodyStatus is the classification-truncation
// bound noteRetryableStatus records (200 for the OpenAI wire, 400 for the Anthropic wire),
// preserved per-call so no site changes behavior. triedRehome caps this at one swap per call.
func (c *upstreamCall) noteRetryableCapMaybeRehome(p *HTTPPlanner, rs *retryState, status int, body []byte, h http.Header, bodyStatus int, mustRehome bool, triedRehome, rehomePending *bool, attempt int) capRehomeAction {
	rs.noteRetryableStatus(status, body, h, bodyStatus)
	if (mustRehome || isAccountCap429(status, body, h, time.Now())) &&
		rehomeToSiblingSeat(p, c, rs, triedRehome, rehomePending, attempt) {
		return capRehomeResend
	}
	return capRehomeBackoff
}

// refreshAPIKeyWait is refreshAPIKey with a bounded grace window for the RE-LOGIN race.
// A 401 on the rotating-subscription path means the token fak just sent is dead; the fix
// is to send the rotated-in replacement. But when the token expired, the upstream 401s the
// instant it dies while the credential file is only rewritten a beat later — by Claude Code
// refreshing it, or by a user running `claude` / `claude /login` in another terminal to log
// back in. A single read at the 401 instant therefore usually still sees the SAME stale
// token, so refreshAPIKey gives up and the 401 surfaces to the wrapped agent, which then
// drops into its own /login and the live guarded session is lost — the exact "logging in
// again does not revive the session" failure. So here we POLL effectiveAPIKey across a
// short window (authRefreshWindow, default 3s) until a different non-empty token appears,
// adopt it, and report success so the caller re-sends in place. The common case — the token
// already rotated on disk — is caught by the first read with zero added latency. A
// genuinely-dead credential with no re-login coming polls out the window and returns false
// (fail fast, as before, just after the grace period). The context cancels the wait
// promptly, so a disconnected client or a cancelled turn never blocks here. A zero window
// (FAK_AUTH_REFRESH_WINDOW=0) collapses this to the historical single read.
func (c *upstreamCall) refreshAPIKeyWait(ctx context.Context, p *HTTPPlanner) bool {
	if !c.authRefreshable {
		return false
	}
	if fresh, ok := waitForFreshAPIKey(ctx, p, c.apiKey); ok {
		c.apiKey = fresh
		c.extraHeaders = p.effectiveExtraHeaders()
		return true
	}
	return false
}

// waitForFreshAPIKey polls the planner's live APIKeyFunc for a non-empty token DIFFERENT
// from current, across the bounded re-login grace window (authRefreshWindow). It returns
// the fresh token the first time one appears, or ("", false) if the window elapses, the
// context is cancelled, or the planner has no APIKeyFunc. The first read is free (zero
// latency when the rotated token is already on disk); a zero window collapses to that
// single read. Shared by the buffered (refreshAPIKeyWait) and streaming (CompleteStream /
// StreamAnthropicRaw) 401 self-heal paths so all recover an in-session re-login identically.
func waitForFreshAPIKey(ctx context.Context, p *HTTPPlanner, current string) (string, bool) {
	if p == nil || p.APIKeyFunc == nil {
		return "", false
	}
	if fresh := p.effectiveAPIKey(); fresh != "" && fresh != current {
		return fresh, true
	}
	window := authRefreshWindow()
	if window <= 0 {
		return "", false
	}
	deadline := time.Now().Add(window)
	for {
		wait := authRefreshPollInterval
		if rem := time.Until(deadline); rem < wait {
			wait = rem
		}
		if wait <= 0 {
			return "", false
		}
		if err := sleepCtx(ctx, wait); err != nil {
			// Context cancelled/expired: do not keep an agent waiting on a re-login the
			// caller has already abandoned. The 401 will surface, correct for an aborted turn.
			return "", false
		}
		if fresh := p.effectiveAPIKey(); fresh != "" && fresh != current {
			return fresh, true
		}
	}
}

// headers builds the per-request header set, applying the Anthropic-wire beta union
// (the inbound client's negotiated betas merged with any the auth scheme required).
// It mirrors the header logic Complete ran inline before the extraction.
func (c *upstreamCall) headers() map[string]string {
	h := c.adapter.Headers(c.apiKey)
	for k, v := range c.extraHeaders {
		if strings.TrimSpace(k) != "" {
			h[k] = v
		}
	}
	if c.upstreamBeta != "" && c.adapter.Provider() == ProviderAnthropic {
		h["anthropic-beta"] = mergeBeta(h["anthropic-beta"], c.upstreamBeta)
	}
	return h
}

// applyHeaders sets every non-empty resolved header onto req, the shared pre-send step
// for both the buffered (Complete) and streaming (CompleteStream) round-trips.
func (c *upstreamCall) applyHeaders(req *http.Request) {
	for k, v := range c.headers() {
		if v != "" {
			req.Header.Set(k, v)
		}
	}
}

// prepareUpstream resolves messages+tools+opts into a single upstreamCall. stream
// selects whether the marshaled body asks the provider to deliver an SSE token
// stream (honored only by the OpenAI-compatible chat wire; other adapters ignore the
// flag, so an unsupported-wire body is byte-for-byte the non-stream one).
func (p *HTTPPlanner) prepareUpstream(messages []Message, tools []ToolDef, stream bool, opts ...SampleOpt) (*upstreamCall, error) {
	return p.prepareUpstreamContext(context.Background(), messages, tools, stream, opts...)
}

// ValidateSamplingSeed reports whether this planner's provider can honor an
// explicit request seed. It is pure request preflight: no transcript shaping,
// marshaling, raw passthrough, or network I/O occurs.
func (p *HTTPPlanner) ValidateSamplingSeed(seed *int64) error {
	if seed == nil {
		return nil
	}
	adapter, err := p.transcriptAdapter()
	if err != nil {
		return err
	}
	return validateProviderSamplingSeed(adapter.Provider(), seed)
}

func validateProviderSamplingSeed(provider Provider, seed *int64) error {
	if seed == nil {
		return nil
	}
	switch provider {
	case ProviderAnthropic, ProviderGemini, ProviderOpenAIResponses:
		return fmt.Errorf("planner: %s: %w", provider, ErrSeedUnsupported)
	default:
		return nil
	}
}

func (p *HTTPPlanner) prepareUpstreamContext(ctx context.Context, messages []Message, tools []ToolDef, stream bool, opts ...SampleOpt) (_ *upstreamCall, retErr error) {
	var slotRelease func()
	var slotLease *llamaSoftSlotLease
	defer func() {
		if retErr != nil && slotRelease != nil {
			slotRelease()
		}
	}()
	adapter, err := p.transcriptAdapter()
	if err != nil {
		return nil, err
	}
	sp := applySampleOpts(opts...)
	if sp.NativeBeamSearch != nil {
		return nil, ErrNativeBeamSearchUnsupported
	}
	if err := validateProviderSamplingSeed(adapter.Provider(), sp.Seed); err != nil {
		return nil, err
	}
	forceResponsesStream := p.ForceResponsesStream && adapter.Provider() == ProviderOpenAIResponses
	safeMessages := messages
	var quarantines []TranscriptQuarantine
	if p.QuarantineTranscript {
		safeMessages, quarantines = quarantineOutboundMessages(messages, sp.OversizePagingSuppressed)
	}
	if p.localFitActive() {
		safeMessages = p.fitLocalRequest(ctx, safeMessages, tools)
	}
	// §A4 coherence shaping: after the safety quarantine, give the coherence layer a
	// chance to break the provider prefix when a world witness has been refuted. nil
	// hook = unchanged path; applied copy-on-shape so the caller's slice is untouched.
	if p.CoherenceShaper != nil {
		safeMessages = p.CoherenceShaper(safeMessages)
	}
	if stabilized, ok := StabilizePromptPrefix(safeMessages); ok {
		safeMessages = stabilized
	}
	// Request-model pass-through (#82): a client-supplied model wins for THIS turn.
	modelID := p.ModelID
	if sp.Model != "" {
		modelID = sp.Model
	}
	maxTokens := p.MaxTokens
	if sp.MaxTokens != nil && *sp.MaxTokens > 0 {
		maxTokens = *sp.MaxTokens
	}
	if p.MaxTokensCap > 0 && maxTokens > p.MaxTokensCap {
		maxTokens = p.MaxTokensCap
	}
	// Window choke point (max_tokens_clamp.go): every outbound output ceiling is bounded
	// by window - prompt here, so no adapter or builder clamps on its own.
	promptTokens := EstimateMessagesTokens(safeMessages)
	requestedMaxTokens := maxTokens
	clampedMaxTokens, clampSource, clampErr := clampOutputTokensToWindow(maxTokens, p.ContextWindow, promptTokens)
	if clampErr != nil {
		return nil, clampErr
	}
	maxTokens = clampedMaxTokens
	logMaxTokensClamp(clampSource, requestedMaxTokens, maxTokens, p.ContextWindow, promptTokens)
	temperature := p.Temperature
	if sp.Temperature != nil {
		temperature = *sp.Temperature
	}
	// Passthrough: forward the client's ORIGINAL bytes so its prompt-cache prefix
	// survives (a real upstream cache hit). The provider gate is load-bearing:
	// RawRequestBody is Anthropic-shaped, so it must never reach an OpenAI/Gemini/xAI
	// endpoint — only the anthropic→anthropic proxy forwards it. The upstream hop is
	// non-streaming (the gateway re-synthesizes the SSE), so stream:true in the raw
	// body is forced off or the buffered ParseResponse chokes on the SSE reply — the
	// same fix Complete applied inline before the extraction.
	var reqBody []byte
	redactedN := 0
	var redactions []TranscriptRedaction
	cacheHint, err := negotiateCacheIntent(adapter.Provider(), modelID, p.CacheIntent)
	if err != nil {
		return nil, err
	}
	if len(sp.RawRequestBody) > 0 && adapter.Provider() == ProviderAnthropic {
		reqBody = forceAnthropicNonStreaming(sp.RawRequestBody)
	} else {
		// Rung 5 (#572): span-level PII/secret redaction on the non-passthrough
		// re-marshal path. The Anthropic passthrough above forwards req.Raw verbatim
		// and never serializes these messages, so redaction runs ONLY here, where the
		// re-marshal can carry it to the wire. Default-inert: with FAK_WIRE_REDACT
		// unset, RedactOutboundMessages returns safeMessages unchanged at zero cost.
		safeMessages, redactions = RedactOutboundMessages(safeMessages)
		redactedN = len(redactions)
		extraBody, err := mergeGuidedDecodeExtraBody(p.ExtraBody, sp.GuidedDecode)
		if err != nil {
			return nil, err
		}
		// Advisory llama-server hint (llama_slot_affinity.go): cache_prompt=true, no id_slot,
		// so the upstream picks the slot. No-op for non-llama upstreams.
		extraBody = p.withLlamaSlotAffinity(extraBody)
		// Streamed llama-server turns ask for prefill reports (llama_prompt_progress.go, #13781).
		extraBody = p.withLlamaPromptProgress(extraBody, stream)
		extraBody, slotLease = p.withLlamaSoftSlot(extraBody, safeMessages)
		if slotLease != nil {
			slotRelease = slotLease.release
		}
		reqBody, err = adapter.MarshalRequest(adapterRequest{
			Model:                    modelID,
			ServiceTier:              sp.ServiceTier,
			Messages:                 safeMessages,
			Tools:                    tools,
			Temperature:              temperature,
			Seed:                     sp.Seed,
			OmitTemperature:          forceResponsesStream || (sp.Temperature == nil && sp.InheritUpstreamTemperature),
			OmitMaxOutputTokens:      forceResponsesStream,
			MaxTokens:                maxTokens,
			CompletionTokenField:     p.CompletionTokenField,
			ToolChoice:               sp.ToolChoice,
			TopP:                     sp.TopP,
			TopK:                     sp.TopK,
			FrequencyPenalty:         sp.FrequencyPenalty,
			PresencePenalty:          sp.PresencePenalty,
			ChatWireTopK:             chatWireTopK(sp),
			MinP:                     sp.MinP,
			ChatTemplateKwargs:       sp.ChatTemplateKwargs,
			SpeculativeNMax:          sp.SpeculativeNMax,
			Loops:                    sp.Loops,
			Stop:                     sp.Stop,
			ResponseFormat:           sp.ResponseFormat,
			LogitBias:                sp.LogitBias,
			ExtraBody:                extraBody,
			Stream:                   stream || forceResponsesStream,
			OpenAIToolMessagesAsText: p.OpenAIToolMessagesAsText,
			ReasoningEffort:          sp.ReasoningEffort,
			ThinkingBudget:           sp.ThinkingBudget,
			LocalEndpoint:            IsLocalEndpoint(p.BaseURL),
		})
		if err != nil {
			return nil, err
		}
		if adapter.Provider() == ProviderOpenAI && (isKimiK3Model(modelID) || isKimiK31Model(modelID)) {
			// Moonshot fixes K3/K3.1 sampling server-side and accepts native effort only.
			reqBody, err = normalizeKimiK3Request(modelID, reqBody)
			if err != nil {
				return nil, err
			}
		}
	}
	reqBody, err = applyCacheHintToJSON(reqBody, cacheHint)
	if err != nil {
		return nil, err
	}
	// Transparent hop: when the inbound client supplied its own upstream credential
	// (passthrough), authenticate with THAT key rather than the planner's. Otherwise use
	// the planner's EFFECTIVE key, which re-resolves a rotating subscription token per
	// request (effectiveAPIKey) instead of a frozen boot-time string.
	apiKey := p.effectiveAPIKey()
	extraHeaders := p.effectiveExtraHeaders()
	authRefreshable := sp.UpstreamAPIKey == "" && p.APIKeyFunc != nil
	if sp.UpstreamAPIKey != "" {
		apiKey = sp.UpstreamAPIKey
	}
	call := &upstreamCall{
		adapter:           adapter,
		url:               adapter.Endpoint(p.BaseURL, modelID),
		body:              reqBody,
		apiKey:            apiKey,
		upstreamBeta:      sp.UpstreamBeta,
		extraHeaders:      extraHeaders,
		quarantined:       len(quarantines),
		redacted:          redactedN,
		redactions:        redactions,
		cacheHint:         cacheHint,
		responsesStreamed: forceResponsesStream,
		authRefreshable:   authRefreshable,
		maxAttempts:       sp.MaxAttempts,
		sampleParams:      sp,
		slotRelease:       slotRelease,
	}
	call.bindSoftResidency(ctx, p, slotLease)
	return call, nil
}

// StreamingSupported reports whether the planner's configured wire can stream. Only
// the OpenAI-compatible chat wire (OpenAI and the xAI/vLLM/SGLang-compatible servers
// that share its SSE delta format) is wired today; every other provider returns false
// so the gateway keeps its buffered path for them. The fact lives once, in the
// WireProfile capability table (wireprofile.go), so this and the adapter dispatch read
// the same descriptor instead of each carrying its own provider switch. An unregistered
// wire is not streamable (fail-closed to the buffered path).
func (p *HTTPPlanner) StreamingSupported() bool {
	prof, ok := WireProfileFor(p.Provider)
	return ok && prof.HonorsStreaming
}

// openAIStreamChunk is one OpenAI-compatible `chat.completion.chunk` SSE event. Each
// `data:` line carries one of these; the terminal `data: [DONE]` carries none. The
// delta fields are all optional and additive across chunks: content fragments
// concatenate into the final text, and tool-call fragments accumulate by index (id +
// name on first sight, arguments concatenated). Usage rides the final chunk only when
// the request asked for it (stream_options.include_usage).
type openAIStreamChunk struct {
	Model   string `json:"model"`
	Choices []struct {
		Index *int `json:"index"`
		Delta struct {
			Role             string `json:"role"`
			Content          string `json:"content"`
			ReasoningContent string `json:"reasoning_content"`
			ToolCalls        []struct {
				Index    int    `json:"index"`
				ID       string `json:"id"`
				Type     string `json:"type"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"delta"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage          *Usage          `json:"usage"`
	Timings        json.RawMessage `json:"timings,omitempty"`
	Error          json.RawMessage `json:"error,omitempty"`
	PromptProgress json.RawMessage `json:"prompt_progress,omitempty"`
}

// streamCompletionProof tracks only observed finish indices, never allocating
// from the operator-supplied n. Unknown request cardinality needs explicit DONE.
type streamCompletionProof struct {
	choices  int
	finished map[int]struct{}
	done     bool
}

func newStreamCompletionProof(request []byte) streamCompletionProof {
	var body struct {
		N json.RawMessage `json:"n"`
	}
	proof := streamCompletionProof{choices: 1}
	if json.Unmarshal(request, &body) != nil {
		proof.choices = 0
	} else if len(body.N) != 0 {
		proof.choices = 0
		if json.Unmarshal(body.N, &proof.choices) != nil || proof.choices <= 0 {
			proof.choices = 0
		}
	}
	return proof
}

func (p *streamCompletionProof) finish(index *int) {
	i := 0
	if index != nil {
		i = *index
	} else if p.choices != 1 {
		return // Omitted indices are compatible only with a single-choice stream.
	}
	if i < 0 || i >= p.choices {
		return
	}
	if p.finished == nil {
		p.finished = make(map[int]struct{})
	}
	p.finished[i] = struct{}{}
}

func (p *streamCompletionProof) complete() bool {
	return p.done || (p.choices > 0 && len(p.finished) == p.choices)
}

// CompleteStream performs one streamed chat-completions round-trip on the
// OpenAI-compatible wire: it forwards each content fragment to sink as it arrives and
// returns the fully-assembled Completion (content + buffered tool calls + usage +
// finish) once the upstream closes the stream. Tool calls are accumulated, NEVER
// streamed, so the caller can adjudicate them before exposing them.
//
// Like Complete it retries a transient transport error or a retryable status (429/503/
// 529/…) with backoff — but ONLY before the first byte reaches the sink, where a retry is
// invisible to the client and the caller can still choose an HTTP status. It NEVER retries
// mid-stream: once bytes have flowed a read error is returned as-is. A non-OpenAI wire
// returns ErrStreamingUnsupported without a network call.

// streamingClient returns a client for a STREAMED upstream request: the planner's
// configured client with its TOTAL deadline (Client.Timeout) cleared. A single
// http.Client{Timeout: T} applies T as a deadline over the ENTIRE exchange —
// dial, response headers, AND reading the streamed body — so a slow-but-live
// generation that legitimately runs past T is severed mid-stream with a
// "context canceled" transport error even while tokens are still flowing. That
// is exactly wrong for SSE: the turn's real bound is (a) the request context,
// cancelled when the client disconnects, plus (b) the idle/progress/max-duration
// watchdog in relayAnthropicStream / the planner read loop, which fails a
// GENUINELY stalled stream with the typed UpstreamStalledError. Non-streaming
// callers keep the bounded p.Client so a dead gateway still cannot hang them.
// The shallow copy preserves Transport (the declared trust source / corporate CA
// bundle), Jar, and CheckRedirect — only the total deadline is dropped. Mirrors
// the identical rule pkg/fakclient/stream.go already enforces on the SDK side.
func (p *HTTPPlanner) streamingClient() *http.Client {
	if p.Client == nil {
		return httptrust.Client(0)
	}
	hc := *p.Client
	hc.Timeout = 0
	return &hc
}

// streamConnect dials the upstream with the same retry/backoff/Retry-After policy as
// Complete, but ONLY before the first byte is streamed: a pre-stream failure has emitted
// nothing to the sink, so the retry is safe and invisible to the client. A deterministic
// dial failure fails fast; a 401 on the rotating-credential path self-heals once via a
// fresh-token re-send. It returns a live 200 response (body still open — the caller closes
// it) or, after exhausting attempts, the true upstream status error (never a later glitch).
func (p *HTTPPlanner) streamConnect(ctx context.Context, call *upstreamCall) (*http.Response, []byte, error) {
	maxAttempts, deadline, budgetOn := retryBounds(time.Now())
	_, attemptsPinned := plannerMaxAttemptsPinned()
	if call != nil && call.maxAttempts > 0 {
		maxAttempts = call.maxAttempts
		attemptsPinned = true
		budgetOn = false
		deadline = time.Time{}
	}
	var rs retryState // shared between-attempt truth (#1358, #1362) — see retry_state.go
	triedAuthRefresh := false
	var fbState forbiddenRetryState // bounded transient-403 recovery arm (see retry.go), mirrors Complete
	// 429-account-cap seat rehome, one swap max (see Complete). Safe on this pre-stream retry loop:
	// a retryable status here has emitted nothing to the sink yet, so swapping seats and re-sending
	// is invisible to the client. rehomePending defers the confirmed-rehome notify to the 200.
	triedRehome := false
	rehomePending := false
	triedTransientRetry := false
	triedTransientTarget := false
	var resp *http.Response
	for attempt := 0; attempt < maxAttempts; attempt++ {
		stop, err := p.waitBeforeAttempt(ctx, attempt, &rs, deadline, budgetOn)
		if err != nil {
			return nil, nil, err
		}
		if stop {
			break
		}
		if err := call.admitSoftResidency(ctx, p); err != nil {
			return nil, nil, err
		}
		req, err := http.NewRequestWithContext(ctx, "POST", call.url, bytes.NewReader(call.body))
		if err != nil {
			return nil, nil, err
		}
		call.applyHeaders(req)
		finishProvider := BeginProviderCall(req)
		req.Header.Set("Accept", "text/event-stream")
		rs.markAttemptStart()
		r, err := p.streamingClient().Do(req)
		finishProvider(providerResponseStatus(r), err)
		if err != nil {
			if ctxErr := ctx.Err(); ctxErr != nil && errors.Is(ctxErr, context.Canceled) {
				if rs.lastStatusErr != nil {
					return nil, nil, &RetryInterruptedError{Cause: rs.lastStatusErr, Err: ctxErr}
				}
				return nil, nil, ctxErr
			}
			if uerr := classifyDoError(err, &rs); uerr != nil {
				return nil, nil, uerr
			}
			if ierr := rs.noteIdenticalFailure(ctx, p, call.body, 0, err); ierr != nil {
				return nil, nil, ierr
			}
			continue
		}
		if r.StatusCode == http.StatusOK {
			if !upstreamStreamsSSE(r) {
				raw, readErr := readBufferedResponseBody(r.Body, p.maxBufferedResponseBytes(), call.adapter.Provider(), r.StatusCode)
				r.Body.Close()
				if readErr != nil {
					if errors.Is(readErr, context.Canceled) {
						return nil, nil, readErr
					}
					if ctxErr := ctx.Err(); ctxErr != nil && errors.Is(ctxErr, context.Canceled) {
						return nil, nil, ctxErr
					}
					if errors.Is(readErr, ErrUpstreamResponseTooLarge) {
						return nil, nil, readErr
					}
					// This fallback has emitted nothing to the sink, so a 200 body
					// read failure is retryable within this loop's existing shared
					// budget. A final read failure must remain the terminal cause,
					// rather than an older retryable status from another attempt.
					rs.noteTransportGlitch(fmt.Errorf("planner: %s: read body: %w", call.adapter.Provider(), readErr))
					rs.lastStatusErr = nil
					if ierr := rs.noteIdenticalFailure(ctx, p, call.body, 0, rs.lastErr); ierr != nil {
						return nil, nil, ierr
					}
					continue
				}
				fbState.noteRecovered(p, attempt)
				notifyRehomeRecovered(p, &rehomePending, attempt)
				return r, raw, nil
			}
			// A 200 after the 403 arm fired is a CONFIRMED transient-403 self-heal (see Complete).
			fbState.noteRecovered(p, attempt)
			// A 200 after a 429-account-cap seat rehome is a CONFIRMED rehome (see Complete).
			notifyRehomeRecovered(p, &rehomePending, attempt)
			resp = r
			call.attemptsUsed = attempt + 1
			break
		}
		raw, _ := io.ReadAll(io.LimitReader(r.Body, p.maxRejectedResponseBytes()))
		r.Body.Close()
		transientRetryTried := triedTransientRetry
		transientTargetTried := triedTransientTarget
		retry, rewind, statusErr := call.handleRejectedResponse(ctx, p, &rs, r, raw, attempt, rejectedResponseRetry{
			triedAuthRefresh: &triedAuthRefresh, forbidden: &fbState,
			triedRehome: &triedRehome, rehomePending: &rehomePending,
			triedTransientRetry: &triedTransientRetry, triedTransientTarget: &triedTransientTarget,
			recordRefreshState: true, bodyCap: 400,
		})
		if statusErr != nil {
			return nil, nil, statusErr
		}
		if rewind && (!attemptsPinned || (p.TransientTargetFunc != nil && (!transientRetryTried || !transientTargetTried))) {
			attempt--
		}
		if retry {
			continue
		}
	}
	if resp == nil {
		return nil, nil, rs.exhausted("planner: streaming failed after retries")
	}
	return resp, nil, nil
}

// upstreamStreamsSSE reports whether an opened upstream response is actually framed as an
// event stream. Some "OpenAI-compatible" servers — and any upstream that ignores
// stream:true — answer with a single buffered JSON body, which no SSE parser can frame; a
// caller must know that BEFORE it emits a first event. Only the FACT is shared: the two
// streaming callers remedy it differently (the Anthropic passthrough surfaces
// ErrStreamingUnsupported so the gateway falls back to its buffered path; the OpenAI
// planner parses the buffered body in place and delivers it as one fragment). An ABSENT
// Content-Type counts as a stream — some servers omit it on a genuine SSE response, and
// refusing those would break upstreams that work today.
func upstreamStreamsSSE(resp *http.Response) bool {
	ct := resp.Header.Get("Content-Type")
	return ct == "" || strings.Contains(ct, "event-stream")
}

func (p *HTTPPlanner) CompleteStream(ctx context.Context, sink StreamSink, messages []Message, tools []ToolDef, opts ...SampleOpt) (*Completion, error) {
	comp, err := p.completeStreamOnce(ctx, sink, messages, tools, opts...)
	if p.localContextRetry(ctx, err) {
		return p.completeStreamOnce(withLocalCompact(ctx), sink, messages, tools, opts...)
	}
	return comp, err
}

func (p *HTTPPlanner) completeStreamOnce(ctx context.Context, sink StreamSink, messages []Message, tools []ToolDef, opts ...SampleOpt) (*Completion, error) {
	offered := offeredToolsFor(ctx, tools)
	if !p.StreamingSupported() {
		return nil, ErrStreamingUnsupported
	}
	call, err := p.prepareUpstreamContext(ctx, messages, tools, true, opts...)
	if err != nil {
		return nil, err
	}
	defer call.releaseSlot()
	// Retry a transient transport error OR a retryable status (429/503/529/…) with the
	// SAME backoff+jitter+Retry-After policy as Complete — but ONLY here, before the first
	// byte is streamed. A pre-stream failure has emitted nothing to the sink, so the retry
	// is safe and invisible to the client. A deterministic dial failure fails fast (no
	// backoff). A 401 on the rotating-credential path self-heals once via a fresh-token
	// re-send (a no-op on the static-key/passthrough paths). Each non-200 response body is
	// drained+closed in the loop; only the successful 200 escapes to the streaming reader.
	resp, bufferedRaw, err := p.streamConnect(ctx, call)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	// Some "OpenAI-compatible" servers ignore stream:true and answer with a single
	// buffered JSON body. Detect that by content-type and fall back to the buffered
	// parser — deliver the whole content as one fragment — so the client gets the
	// correct (if not incremental) turn instead of an empty stream.
	if !upstreamStreamsSSE(resp) {
		raw := bufferedRaw
		comp, perr := call.adapter.ParseResponse(raw)
		if perr != nil {
			return nil, fmt.Errorf("planner: %s: %w", call.adapter.Provider(), perr)
		}
		comp = normalizeCompletionToolCalls(comp, offered)
		attachProviderReportedCost(comp, raw)
		if sink != nil && comp.Message.Content != "" {
			if serr := sink(comp.Message.Content); serr != nil {
				return nil, serr
			}
		}
		p.attachProviderCacheTelemetry(comp, call.body, call.adapter.Provider())
		comp.Raw = raw
		comp.PreSendQuarantines = call.quarantined
		comp.PreSendRedactions = call.redacted
		comp.PreSendRedactionRecords = call.redactions
		return comp, nil
	}

	var (
		content   strings.Builder
		reasoning strings.Builder
		rawBuf    bytes.Buffer // reconstructs the wire transcript for Completion.Raw
		toolAcc   = map[int]*streamToolCallAcc{}
		usage     Usage
		timings   *Timings
		model     string
		finish    string
		selected  bool
		choiceErr error
	)
	// Idle-read deadline: an upstream that opens the stream then goes silent (a transient
	// overload / "API issue") fails in ≤p.streamStallWindow() rather than blocking the
	// scanner on resp.Body.Read until the whole-request Client.Timeout (600s under guard)
	// fires. A healthy stream's steady deltas reset the window; only true silence trips it.
	// The second window (the planner's StreamProgressTimeout config field) catches the
	// upstream that stays WARM without advancing — keepalive comments and empty-delta chunks
	// re-arm the byte deadline but are not progress, so only a real delta below calls
	// sr.noteProgress (#5486).
	progressWindow := p.streamProgressWindow()
	var sr *stallReader
	var sc *bufio.Scanner
	if os.Getenv("FAK_AGENT_STALL_WATCHDOG") == "1" {
		wd := NewComputeProgressWatchdog(resp.Body, p.streamStallWindow(), progressWindow, nil)
		sr = wd.reader
		defer wd.Close()
		sc = bufio.NewScanner(wd)
	} else {
		sr = newStallReader(resp.Body, p.streamStallWindow(), progressWindow, streamMaxDuration())
		defer sr.Close()
		sc = bufio.NewScanner(sr)
	}
	// Arm the SOFT no-progress diagnostic (#10638): it fires WELL BEFORE the hard progress
	// deadline above, hands the gateway an elapsed-since-progress + retry-attempt receipt, and
	// leaves the stream RUNNING — a slow-but-alive turn still gets every chance to finish.
	sr.armSoftProgress(p.streamSoftProgressWindow(progressWindow), func() int { return call.attemptsUsed }, p.SoftStallNotify)
	held := streamHeldActivity(ctx)
	reasoningSink := streamReasoningSink(ctx)
	completionProof := newStreamCompletionProof(call.body)
	promptProgress := newStreamPromptProgress(call.body)
	// A single SSE data line can carry a large tool-call argument fragment; raise the
	// scanner ceiling well past the 64 KiB default so a big chunk is never truncated.
	sc.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	for sc.Scan() {
		// Keep the raw frames so the streamed Completion carries the same Raw transcript
		// witness the buffered path does (the bytes are otherwise consumed line-by-line).
		rawBuf.Write(sc.Bytes())
		rawBuf.WriteByte('\n')
		data, ok := strings.CutPrefix(sc.Text(), "data:")
		if !ok {
			continue // SSE comments / event: lines / blank separators
		}
		data = strings.TrimSpace(data)
		if data == "" {
			continue
		}
		if data == "[DONE]" {
			completionProof.done = true
			break
		}
		var chunk openAIStreamChunk
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			// Keep heartbeat tolerance, but a valid choice envelope with an invalid
			// index must not disappear and let a later DONE certify partial output.
			var envelope struct {
				Choices []struct {
					Index json.RawMessage `json:"index"`
				} `json:"choices"`
			}
			if json.Unmarshal([]byte(data), &envelope) == nil {
				for _, ch := range envelope.Choices {
					var index *int
					if len(ch.Index) > 0 && json.Unmarshal(ch.Index, &index) != nil && choiceErr == nil {
						choiceErr = fmt.Errorf("planner: %s: %w: invalid choice index", call.adapter.Provider(), ErrUpstreamIncompleteStream)
					}
				}
			}
			continue // tolerate a keep-alive or non-JSON heartbeat line
		}
		if serr := parseStreamErrorFrame(chunk.Error); serr != nil {
			return nil, serr
		}
		// A Completion represents choice zero, never a concatenation of alternatives.
		// Validate the entire frame before releasing any selected fragment. Keep a
		// schema refusal latched while retaining provider/read error precedence.
		seen := make(map[int]bool, len(chunk.Choices))
		for _, ch := range chunk.Choices {
			i := 0 // Legacy singleton chunks may omit the index.
			if ch.Index != nil {
				i = *ch.Index
			}
			if i < 0 || (completionProof.choices > 0 && i >= completionProof.choices) || seen[i] || (ch.Index == nil && len(chunk.Choices) > 1) {
				if choiceErr == nil {
					choiceErr = fmt.Errorf("planner: %s: %w: invalid or ambiguous choice index", call.adapter.Provider(), ErrUpstreamIncompleteStream)
				}
			}
			seen[i] = true
		}
		if choiceErr != nil {
			continue
		}
		if openAIChunkAdvancesTurn(chunk) {
			promptProgress.enabled = false // prefill evidence cannot extend generation
			sr.noteProgress()              // real content/tool/finish — the TURN moved, not just the socket
		} else if promptProgress.advance(chunk.PromptProgress) {
			sr.noteProgress() // configured upstream reports newly processed prompt tokens
			if held != nil {
				held()
			}
		}
		if chunk.Model != "" {
			model = chunk.Model
		}
		if chunk.Usage != nil {
			usage = *chunk.Usage
		}
		if parsed := parseOptionalTimings(chunk.Timings); parsed != nil {
			timings = parsed
		}
		for _, ch := range chunk.Choices {
			if ch.FinishReason != "" {
				completionProof.finish(ch.Index)
			}
			if ch.Index != nil && *ch.Index != 0 {
				continue
			}
			selected = true
			if ch.FinishReason != "" {
				finish = ch.FinishReason
			}
			if ch.Delta.Content != "" {
				content.WriteString(ch.Delta.Content)
				if sink != nil {
					if err := sink(ch.Delta.Content); err != nil {
						return nil, err
					}
				}
			}
			if ch.Delta.ReasoningContent != "" {
				reasoning.WriteString(ch.Delta.ReasoningContent)
			}
			if held != nil && (ch.Delta.ReasoningContent != "" || len(ch.Delta.ToolCalls) > 0) {
				held()
			}
			// After held(): the caller's irreversible-emission boundary must be set
			// before reasoning bytes reach its wire.
			if reasoningSink != nil && ch.Delta.ReasoningContent != "" {
				if err := reasoningSink(ch.Delta.ReasoningContent); err != nil {
					return nil, err
				}
			}
			for _, tcd := range ch.Delta.ToolCalls {
				acc := toolAcc[tcd.Index]
				if acc == nil {
					acc = &streamToolCallAcc{callType: "function"}
					toolAcc[tcd.Index] = acc
				}
				if tcd.ID != "" {
					acc.id = tcd.ID
				}
				if tcd.Type != "" {
					acc.callType = tcd.Type
				}
				if tcd.Function.Name != "" {
					acc.name = tcd.Function.Name
				}
				acc.arguments.WriteString(tcd.Function.Arguments)
			}
		}
	}
	if err := sc.Err(); err != nil {
		if errors.Is(err, ErrUpstreamStalled) {
			kind, window := sr.stallCause()
			return nil, &UpstreamStalledError{Idle: window, Kind: kind, Err: err}
		}
		return nil, fmt.Errorf("planner: %s: stream read: %w", call.adapter.Provider(), err)
	}

	if choiceErr != nil {
		return nil, choiceErr
	}
	if !selected || !completionProof.complete() {
		return nil, fmt.Errorf("planner: %s: %w", call.adapter.Provider(), ErrUpstreamIncompleteStream)
	}

	calls := make([]ToolCall, 0, len(toolAcc))
	for _, idx := range sortedIndices(toolAcc) {
		calls = append(calls, toolAcc[idx].toolCall())
	}
	comp := normalizeCompletionToolCalls(&Completion{
		Message:      Message{Role: RoleAssistant, Content: content.String(), ReasoningContent: reasoning.String(), ToolCalls: calls},
		FinishReason: finish,
		Usage:        usage,
		Model:        model,
	}, offered)
	comp.Timings = timings
	attachProviderReportedCost(comp, rawBuf.Bytes())
	p.attachProviderCacheTelemetry(comp, call.body, call.adapter.Provider())
	comp.Raw = rawBuf.Bytes()
	comp.PreSendQuarantines = call.quarantined
	comp.PreSendRedactions = call.redacted
	comp.PreSendRedactionRecords = call.redactions
	return comp, nil
}

type streamToolCallAcc struct {
	id        string
	callType  string
	name      string
	arguments strings.Builder
}

func (a *streamToolCallAcc) toolCall() ToolCall {
	return ToolCall{
		ID:   a.id,
		Type: a.callType,
		Function: Func{
			Name:      a.name,
			Arguments: a.arguments.String(),
		},
	}
}

func sortedIndices[T any](m map[int]T) []int {
	idx := make([]int, 0, len(m))
	for k := range m {
		idx = append(idx, k)
	}
	sort.Ints(idx)
	return idx
}
