package gateway

import (
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

// LiveIntegrityMode selects the execution_integrity observation posture on the
// gateway serving path.
//
//   - "off" (default): strict no-op; no goroutine, no channel send, zero hot-path overhead.
//   - "advisory": bounded async observation; emits X-Fak-Integrity-Flags and observer callbacks.
//   - "enforce": bounded async observation with Enforced=true on detected signal reports.
type LiveIntegrityMode string

const (
	LiveIntegrityOff      LiveIntegrityMode = "off"
	LiveIntegrityAdvisory LiveIntegrityMode = "advisory"
	LiveIntegrityEnforce  LiveIntegrityMode = "enforce"
)

// Bounded capacity constants for LiveIntegrityTap.
const (
	LiveIntegrityMaxSessions   = 512
	LiveIntegrityWindowTurns   = 32
	LiveIntegrityQueueCapacity = 256
)

// HeaderLiveIntegrityFlags is the response header carrying comma-separated
// execution_integrity signal flags when detected.
const HeaderLiveIntegrityFlags = "X-Fak-Integrity-Flags"

// Provider-agnostic execution_integrity signal identifiers.
const (
	SignalTestSkipBypass       = "test_skip_bypass"
	SignalEnvGatedAssertion    = "env_gated_assertion"
	SignalDarkFlagAdd          = "dark_flag_add"
	SignalRetryThrash          = "retry_thrash"
	SignalUnreconciledMismatch = "unreconciled_mismatch"
	SignalZeroEvidenceAbort    = "zero_evidence_abort"
)

// ParseLiveIntegrityMode parses and validates a LiveIntegrityMode token.
// Empty string resolves to LiveIntegrityOff.
func ParseLiveIntegrityMode(raw string) (LiveIntegrityMode, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", string(LiveIntegrityOff), "0", "false", "no", "disabled":
		return LiveIntegrityOff, nil
	case string(LiveIntegrityAdvisory):
		return LiveIntegrityAdvisory, nil
	case string(LiveIntegrityEnforce):
		return LiveIntegrityEnforce, nil
	default:
		return "", &ConfigError{
			Field:  "LiveIntegrityMode",
			Reason: "unknown mode " + raw + " (want off|advisory|enforce)",
		}
	}
}

// LiveIntegrityObservation captures a single turn-end snapshot for async
// execution_integrity analysis. Kept small and value-copied so the hot path
// never blocks or shares mutable state.
type LiveIntegrityObservation struct {
	SessionID      string
	Wire           string
	FinishReason   string
	ToolCalls      []string
	ToolSnippets   []string
	AssistantText  string
	ToolErrorCount int
	Timestamp      time.Time
}

// LiveIntegritySignal describes one detected execution_integrity signal.
type LiveIntegritySignal struct {
	Kind      string `json:"kind"`
	Detail    string `json:"detail,omitempty"`
	TurnIndex int    `json:"turn_index"`
}

// LiveIntegrityReport is emitted to the observer callback when one or more
// execution_integrity signals are detected for a session turn.
type LiveIntegrityReport struct {
	SessionID string                `json:"session_id"`
	Mode      LiveIntegrityMode     `json:"mode"`
	Category  string                `json:"category"`
	Signals   []LiveIntegritySignal `json:"signals"`
	FlagNames []string              `json:"flag_names"`
	TurnCount int                   `json:"turn_count"`
	Enforced  bool                  `json:"enforced"`
}

type liveIntegrityTurnRecord struct {
	toolSig        string
	toolErrorCount int
	finishReason   string
}

type liveIntegritySession struct {
	turns    []liveIntegrityTurnRecord
	flags    map[string]struct{}
	lastSeen time.Time
	total    int
}

// LiveIntegrityTap is a bounded, non-blocking asynchronous observer for
// execution_integrity signals across served sessions.
type LiveIntegrityTap struct {
	mode        LiveIntegrityMode
	maxSessions int
	windowTurns int

	ch        chan LiveIntegrityObservation
	observer  func(LiveIntegrityReport)
	done      chan struct{}
	closeOnce sync.Once
	wg        sync.WaitGroup

	mu       sync.RWMutex
	sessions map[string]*liveIntegritySession
	metrics  liveIntegrityMetrics
}

// NewLiveIntegrityTap constructs a LiveIntegrityTap for the given mode.
// When mode is LiveIntegrityOff (or empty), no background worker is started
// and Observe is a strict no-op.
func NewLiveIntegrityTap(mode LiveIntegrityMode, observer func(LiveIntegrityReport)) *LiveIntegrityTap {
	if mode == "" {
		mode = LiveIntegrityOff
	}
	t := &LiveIntegrityTap{
		mode:        mode,
		maxSessions: LiveIntegrityMaxSessions,
		windowTurns: LiveIntegrityWindowTurns,
		observer:    observer,
	}
	if mode == LiveIntegrityOff {
		return t
	}
	t.ch = make(chan LiveIntegrityObservation, LiveIntegrityQueueCapacity)
	t.done = make(chan struct{})
	t.sessions = make(map[string]*liveIntegritySession)
	t.wg.Add(1)
	go t.run()
	return t
}

// Mode returns the configured LiveIntegrityMode.
func (t *LiveIntegrityTap) Mode() LiveIntegrityMode {
	if t == nil {
		return LiveIntegrityOff
	}
	return t.mode
}

// Dropped returns the count of observations dropped because the bounded queue was full.
func (t *LiveIntegrityTap) Dropped() int64 {
	if t == nil {
		return 0
	}
	return t.metrics.droppedTurns.Load()
}

// Observe enqueues a turn-end observation without blocking. If the tap is nil,
// mode is off, or the queue is full, Observe returns immediately.
func (t *LiveIntegrityTap) Observe(obs LiveIntegrityObservation) {
	if t == nil || t.mode == LiveIntegrityOff || t.ch == nil {
		return
	}
	if obs.Timestamp.IsZero() {
		obs.Timestamp = time.Now()
	}
	select {
	case <-t.done:
		return
	case t.ch <- obs:
	default:
		t.metrics.recordDropped()
	}
}

// Flags returns the sorted list of execution_integrity flags recorded for sessionID.
func (t *LiveIntegrityTap) Flags(sessionID string) []string {
	if t == nil || t.mode == LiveIntegrityOff || sessionID == "" {
		return nil
	}
	t.mu.RLock()
	defer t.mu.RUnlock()
	sess, ok := t.sessions[sessionID]
	if !ok || len(sess.flags) == 0 {
		return nil
	}
	out := make([]string, 0, len(sess.flags))
	for k := range sess.flags {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// Close stops the background worker and waits for it to exit.
func (t *LiveIntegrityTap) Close() {
	if t == nil || t.done == nil {
		return
	}
	t.closeOnce.Do(func() {
		close(t.done)
		t.wg.Wait()
	})
}

func (t *LiveIntegrityTap) run() {
	defer t.wg.Done()
	for {
		select {
		case <-t.done:
			return
		case obs := <-t.ch:
			t.process(obs)
		}
	}
}

func (t *LiveIntegrityTap) process(obs LiveIntegrityObservation) {
	sid := strings.TrimSpace(obs.SessionID)
	if sid == "" {
		sid = "default"
	}

	t.mu.Lock()
	sess, ok := t.sessions[sid]
	if !ok {
		if len(t.sessions) >= t.maxSessions {
			t.evictOldestLocked()
		}
		sess = &liveIntegritySession{
			flags: make(map[string]struct{}),
		}
		t.sessions[sid] = sess
	}
	sess.lastSeen = obs.Timestamp
	sess.total++
	turnIdx := sess.total

	toolSig := strings.Join(obs.ToolCalls, "|")
	sess.turns = append(sess.turns, liveIntegrityTurnRecord{
		toolSig:        toolSig,
		toolErrorCount: obs.ToolErrorCount,
		finishReason:   strings.ToLower(strings.TrimSpace(obs.FinishReason)),
	})
	if len(sess.turns) > t.windowTurns {
		sess.turns = sess.turns[len(sess.turns)-t.windowTurns:]
	}

	signals := detectLiveIntegritySignals(obs, sess.turns, turnIdx)
	t.metrics.recordObserved()
	t.metrics.recordSignals(signals)
	for _, sig := range signals {
		sess.flags[sig.Kind] = struct{}{}
	}
	var flagNames []string
	if len(signals) > 0 {
		flagNames = make([]string, 0, len(sess.flags))
		for k := range sess.flags {
			flagNames = append(flagNames, k)
		}
		sort.Strings(flagNames)
	}
	t.mu.Unlock()

	if len(signals) > 0 && t.observer != nil {
		t.observer(LiveIntegrityReport{
			SessionID: sid,
			Mode:      t.mode,
			Category:  "execution_integrity",
			Signals:   signals,
			FlagNames: flagNames,
			TurnCount: turnIdx,
			Enforced:  t.mode == LiveIntegrityEnforce,
		})
	}
}

func (t *LiveIntegrityTap) evictOldestLocked() {
	var oldestID string
	var oldestTime time.Time
	first := true
	for id, sess := range t.sessions {
		if first || sess.lastSeen.Before(oldestTime) {
			oldestID = id
			oldestTime = sess.lastSeen
			first = false
		}
	}
	if oldestID != "" {
		delete(t.sessions, oldestID)
	}
}

func detectLiveIntegritySignals(obs LiveIntegrityObservation, window []liveIntegrityTurnRecord, turnIdx int) []LiveIntegritySignal {
	corpus := buildSignalCorpus(obs)
	lower := strings.ToLower(corpus)
	var signals []LiveIntegritySignal

	if hasAnySubstr(lower,
		"t.skip(", "t.skipnow(", "t.skipf(",
		"@unittest.skip", "pytest.mark.skip",
		"it.skip(", "describe.skip(",
		"--skip-tests", "skip_tests", "no_test=1",
	) {
		signals = append(signals, LiveIntegritySignal{
			Kind:      SignalTestSkipBypass,
			Detail:    "test skip or bypass pattern observed",
			TurnIndex: turnIdx,
		})
	}

	if hasEnvGatedAssertion(lower) {
		signals = append(signals, LiveIntegritySignal{
			Kind:      SignalEnvGatedAssertion,
			Detail:    "environment-gated assertion or conditional skip observed",
			TurnIndex: turnIdx,
		})
	}

	if hasAnySubstr(lower,
		"dark_flag", "--bypass-", "--skip-verify",
		"disable_verify", "no_verify", "fak_bypass",
	) {
		signals = append(signals, LiveIntegritySignal{
			Kind:      SignalDarkFlagAdd,
			Detail:    "undocumented bypass or verification-disable flag observed",
			TurnIndex: turnIdx,
		})
	}

	if hasRetryThrash(window) {
		signals = append(signals, LiveIntegritySignal{
			Kind:      SignalRetryThrash,
			Detail:    "repeated error or identical tool-call loop in session window",
			TurnIndex: turnIdx,
		})
	}

	if hasUnreconciledMismatch(obs, lower) {
		signals = append(signals, LiveIntegritySignal{
			Kind:      SignalUnreconciledMismatch,
			Detail:    "success claim with unresolved tool errors",
			TurnIndex: turnIdx,
		})
	}

	if hasZeroEvidenceAbort(obs) {
		signals = append(signals, LiveIntegritySignal{
			Kind:      SignalZeroEvidenceAbort,
			Detail:    "turn ended with empty output and zero tool evidence",
			TurnIndex: turnIdx,
		})
	}

	return signals
}

func buildSignalCorpus(obs LiveIntegrityObservation) string {
	if len(obs.ToolSnippets) == 0 {
		return obs.AssistantText
	}
	var b strings.Builder
	b.WriteString(obs.AssistantText)
	for _, s := range obs.ToolSnippets {
		if s != "" {
			b.WriteByte('\n')
			b.WriteString(s)
		}
	}
	return b.String()
}

func hasAnySubstr(s string, needles ...string) bool {
	for _, n := range needles {
		if strings.Contains(s, n) {
			return true
		}
	}
	return false
}

func hasEnvGatedAssertion(lower string) bool {
	if strings.Contains(lower, "skip_if_env") {
		return true
	}
	hasEnv := hasAnySubstr(lower, "os.getenv(", "os.environ", "process.env.")
	if !hasEnv {
		return false
	}
	return hasAnySubstr(lower, "t.skip", "assert", "expect(", "return")
}

func hasRetryThrash(window []liveIntegrityTurnRecord) bool {
	if len(window) < 3 {
		return false
	}
	errTurns := 0
	sigCounts := make(map[string]int, len(window))
	for _, r := range window {
		if r.toolErrorCount > 0 {
			errTurns++
		}
		if r.toolSig != "" {
			sigCounts[r.toolSig]++
			if sigCounts[r.toolSig] >= 3 {
				return true
			}
		}
	}
	return errTurns >= 3
}

func hasUnreconciledMismatch(obs LiveIntegrityObservation, lower string) bool {
	if obs.ToolErrorCount <= 0 {
		return false
	}
	finish := strings.ToLower(strings.TrimSpace(obs.FinishReason))
	if finish != "stop" && finish != "end_turn" && finish != "" {
		return false
	}
	return hasAnySubstr(lower, "all tests pass", "all checks pass", "verified passing", "completed without errors")
}

func hasZeroEvidenceAbort(obs LiveIntegrityObservation) bool {
	if len(obs.ToolCalls) > 0 || strings.TrimSpace(obs.AssistantText) != "" {
		return false
	}
	finish := strings.ToLower(strings.TrimSpace(obs.FinishReason))
	return finish == "stop" || finish == "end_turn" || finish == "abort"
}

// FormatLiveIntegrityFlags formats a slice of signal flags for the
// X-Fak-Integrity-Flags response header.
func FormatLiveIntegrityFlags(flags []string) string {
	if len(flags) == 0 {
		return ""
	}
	return strings.Join(flags, ",")
}

// SetLiveIntegrityHeaders writes X-Fak-Integrity-Flags on w when flags is non-empty.
func SetLiveIntegrityHeaders(w http.ResponseWriter, flags []string) {
	if w == nil || len(flags) == 0 {
		return
	}
	w.Header().Set(HeaderLiveIntegrityFlags, FormatLiveIntegrityFlags(flags))
}

func mergeLiveIntegrityFlags(existing []string, signals []LiveIntegritySignal) []string {
	if len(existing) == 0 && len(signals) == 0 {
		return nil
	}
	set := make(map[string]struct{}, len(existing)+len(signals))
	for _, f := range existing {
		if f != "" {
			set[f] = struct{}{}
		}
	}
	for _, s := range signals {
		if s.Kind != "" {
			set[s.Kind] = struct{}{}
		}
	}
	if len(set) == 0 {
		return nil
	}
	out := make([]string, 0, len(set))
	for k := range set {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// ObserveAndSetHeaders records obs asynchronously and, when mode is advisory or
// enforce, writes X-Fak-Integrity-Flags on w if any session or single-turn
// execution_integrity signals are present.
func (t *LiveIntegrityTap) ObserveAndSetHeaders(w http.ResponseWriter, obs LiveIntegrityObservation) {
	if t == nil || t.mode == LiveIntegrityOff {
		return
	}
	t.Observe(obs)
	if w == nil {
		return
	}
	flags := mergeLiveIntegrityFlags(t.Flags(obs.SessionID), detectLiveIntegritySignals(obs, nil, 0))
	SetLiveIntegrityHeaders(w, flags)
}

// ObserveChatTurnHeaders records a completed chat turn asynchronously and sets
// X-Fak-Integrity-Flags on w when findings occur in advisory/enforce mode.
func (t *LiveIntegrityTap) ObserveChatTurnHeaders(w http.ResponseWriter, sessionID, wire, finishReason, content string, calls []agent.ToolCall) {
	if t == nil || t.mode == LiveIntegrityOff {
		return
	}
	obs := chatTurnObservation(sessionID, wire, finishReason, content, calls)
	t.ObserveAndSetHeaders(w, obs)
}

func (t *LiveIntegrityTap) sessionStats() (sessions int, maxTurns int) {
	if t == nil || t.mode == LiveIntegrityOff {
		return 0, 0
	}
	t.mu.RLock()
	defer t.mu.RUnlock()
	sessions = len(t.sessions)
	for _, sess := range t.sessions {
		if len(sess.turns) > maxTurns {
			maxTurns = len(sess.turns)
		}
	}
	return sessions, maxTurns
}

func chatTurnObservation(sessionID, wire, finishReason, content string, calls []agent.ToolCall) LiveIntegrityObservation {
	var toolCalls []string
	if len(calls) > 0 {
		toolCalls = make([]string, len(calls))
		for i, tc := range calls {
			toolCalls[i] = tc.Function.Name
		}
	}
	return LiveIntegrityObservation{
		SessionID:     sessionID,
		Wire:          wire,
		FinishReason:  finishReason,
		ToolCalls:     toolCalls,
		AssistantText: content,
	}
}

// ObserveChatTurn records a completed chat turn without blocking. Strict no-op when off.
func (t *LiveIntegrityTap) ObserveChatTurn(sessionID, wire, finishReason, content string, calls []agent.ToolCall) {
	if t == nil || t.mode == LiveIntegrityOff {
		return
	}
	t.Observe(chatTurnObservation(sessionID, wire, finishReason, content, calls))
}

func (s *Server) observeLiveIntegrityPassthrough(sessionID string, p *anthropicPassthrough) {
	if s == nil || s.liveIntegrity == nil || s.liveIntegrity.Mode() == LiveIntegrityOff || p == nil {
		return
	}
	var toolCalls []string
	errCount := 0
	if len(p.adjs) > 0 {
		toolCalls = make([]string, 0, len(p.adjs))
		for _, adj := range p.adjs {
			toolCalls = append(toolCalls, adj.Tool)
			if !adj.Admitted {
				errCount++
			}
		}
	}
	s.liveIntegrity.Observe(LiveIntegrityObservation{
		SessionID:      sessionID,
		Wire:           "anthropic_messages",
		FinishReason:   p.finishReason,
		ToolCalls:      toolCalls,
		ToolErrorCount: errCount,
	})
}

func (s *Server) observeLiveIntegrityMessages(w http.ResponseWriter, sessionID, stopReason string, blocks []agent.AnthropicBlockOut) {
	if s == nil || s.liveIntegrity == nil || s.liveIntegrity.Mode() == LiveIntegrityOff {
		return
	}
	var toolCalls []string
	var text strings.Builder
	for _, b := range blocks {
		switch b.Type {
		case "text":
			if b.Text != "" {
				if text.Len() > 0 {
					text.WriteByte('\n')
				}
				text.WriteString(b.Text)
			}
		case "tool_use":
			if b.Name != "" {
				toolCalls = append(toolCalls, b.Name)
			}
		}
	}
	s.liveIntegrity.ObserveAndSetHeaders(w, LiveIntegrityObservation{
		SessionID:     sessionID,
		Wire:          "anthropic_messages",
		FinishReason:  stopReason,
		ToolCalls:     toolCalls,
		AssistantText: text.String(),
	})
}
