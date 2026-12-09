package harnessweb

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	defaultGatewaySessionPollInterval = time.Second
	defaultGatewaySessionMaxEntries   = 256
	maxGatewaySessionResponseBytes    = 4 << 20
)

type gatewaySessionSnapshot struct {
	TraceID          string `json:"trace_id"`
	Run              string `json:"run"`
	TokensUsed       int    `json:"tokens_used,omitempty"`
	TokenUsage       int    `json:"token_usage,omitempty"`
	Priority         int    `json:"priority"`
	Reason           string `json:"reason,omitempty"`
	ParentTrace      string `json:"parent_trace,omitempty"`
	Rev              uint64 `json:"rev"`
	ProviderBoundary struct {
		Provider string `json:"provider,omitempty"`
	} `json:"provider_boundary,omitempty"`
}

type gatewaySessionListPayload struct {
	Sessions []gatewaySessionSnapshot `json:"sessions"`
	Count    int                      `json:"count"`
}

type gatewaySessionChangeEvent struct {
	Seq uint64 `json:"seq"`
	gatewaySessionSnapshot
}

type gatewaySessionChangesPayload struct {
	Events []gatewaySessionChangeEvent `json:"events"`
	Cursor uint64                      `json:"cursor"`
}

type gatewaySessionRecord struct {
	state    gatewaySessionSnapshot
	lastSeen time.Time
}

type GatewaySessionSourceOption func(*GatewaySessionSource)

func WithGatewayHTTPClient(client *http.Client) GatewaySessionSourceOption {
	return func(g *GatewaySessionSource) {
		if client != nil {
			g.client = client
		}
	}
}

func WithGatewayBearerToken(token string) GatewaySessionSourceOption {
	return func(g *GatewaySessionSource) {
		g.bearerToken = strings.TrimSpace(token)
	}
}

func WithGatewayPollInterval(d time.Duration) GatewaySessionSourceOption {
	return func(g *GatewaySessionSource) {
		if d > 0 {
			g.pollInterval = d
		}
	}
}

func WithGatewayMaxSessions(limit int) GatewaySessionSourceOption {
	return func(g *GatewaySessionSource) {
		if limit > 0 {
			g.maxSessions = limit
		}
	}
}

func WithGatewayOfflineFallback(enabled bool) GatewaySessionSourceOption {
	return func(g *GatewaySessionSource) {
		g.offlineFallback = enabled
	}
}

func WithGatewaySessionHub(hub *sessionHub) GatewaySessionSourceOption {
	return func(g *GatewaySessionSource) {
		if hub != nil {
			g.hub = hub
		}
	}
}

type GatewaySessionSource struct {
	baseURL         string
	bearerToken     string
	client          *http.Client
	pollInterval    time.Duration
	maxSessions     int
	offlineFallback bool
	hub             *sessionHub
	now             func() time.Time

	mu        sync.RWMutex
	snapshots map[string]gatewaySessionRecord
	cursor    uint64
	seeded    bool
}

func NewGatewaySessionSource(baseURL string, opts ...GatewaySessionSourceOption) *GatewaySessionSource {
	g := &GatewaySessionSource{
		baseURL:      strings.TrimRight(strings.TrimSpace(baseURL), "/"),
		client:       &http.Client{Timeout: 5 * time.Second},
		pollInterval: defaultGatewaySessionPollInterval,
		maxSessions:  defaultGatewaySessionMaxEntries,
		hub:          defaultSessionHub,
		now:          time.Now,
		snapshots:    make(map[string]gatewaySessionRecord),
	}
	for _, opt := range opts {
		if opt != nil {
			opt(g)
		}
	}
	return g
}

func (g *GatewaySessionSource) Start(ctx context.Context) {
	if g == nil || g.baseURL == "" {
		return
	}
	if changed, err := g.PollOnce(ctx); err == nil && changed && g.hub != nil {
		g.hub.broadcastCards(g)
	}
	ticker := time.NewTicker(g.pollInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			if changed, err := g.PollOnce(ctx); err == nil && changed && g.hub != nil {
				g.hub.broadcastCards(g)
			}
		}
	}
}

func (g *GatewaySessionSource) PollOnce(ctx context.Context) (bool, error) {
	if g == nil || g.baseURL == "" {
		return false, fmt.Errorf("gateway session source: empty base url")
	}
	g.mu.RLock()
	seeded := g.seeded
	cursor := g.cursor
	g.mu.RUnlock()

	if !seeded {
		var list gatewaySessionListPayload
		if err := g.getJSON(ctx, "/v1/fak/sessions", &list); err != nil {
			return false, err
		}
		var delta gatewaySessionChangesPayload
		deltaErr := g.getJSON(ctx, "/v1/fak/session/changes?since=0", &delta)

		now := g.now()
		g.mu.Lock()
		changed := false
		for _, st := range list.Sessions {
			if g.upsertLocked(st, now) {
				changed = true
			}
		}
		if deltaErr == nil {
			for _, ev := range delta.Events {
				if g.upsertLocked(ev.gatewaySessionSnapshot, now) {
					changed = true
				}
			}
			if delta.Cursor > g.cursor {
				g.cursor = delta.Cursor
			}
		}
		g.seeded = true
		g.mu.Unlock()
		return changed, nil
	}

	var delta gatewaySessionChangesPayload
	if err := g.getJSON(ctx, "/v1/fak/session/changes?since="+strconv.FormatUint(cursor, 10), &delta); err != nil {
		return false, err
	}
	now := g.now()
	g.mu.Lock()
	changed := false
	for _, ev := range delta.Events {
		if g.upsertLocked(ev.gatewaySessionSnapshot, now) {
			changed = true
		}
	}
	if delta.Cursor > g.cursor {
		g.cursor = delta.Cursor
	}
	g.mu.Unlock()
	return changed, nil
}

func (g *GatewaySessionSource) Sessions(ctx context.Context) ([]SessionCard, error) {
	if g == nil {
		return nil, fmt.Errorf("gateway session source: nil")
	}
	g.mu.RLock()
	seeded := g.seeded
	g.mu.RUnlock()
	if !seeded {
		if _, err := g.PollOnce(ctx); err != nil {
			if g.offlineFallback {
				return []SessionCard{}, nil
			}
			return nil, err
		}
	}
	g.mu.RLock()
	defer g.mu.RUnlock()
	cards := make([]SessionCard, 0, len(g.snapshots))
	for _, rec := range g.snapshots {
		cards = append(cards, g.projectCard(rec))
	}
	sort.Slice(cards, func(i, j int) bool { return cards[i].ID < cards[j].ID })
	return cards, nil
}

func (g *GatewaySessionSource) Control(ctx context.Context, req SessionControlRequest) error {
	if g == nil || g.baseURL == "" {
		return fmt.Errorf("gateway session source: not configured")
	}
	id := strings.TrimSpace(req.SessionID)
	if id == "" {
		return fmt.Errorf("gateway session source: empty session id")
	}
	switch req.Action {
	case "open":
		var st gatewaySessionSnapshot
		if err := g.getJSON(ctx, "/v1/fak/session/"+url.PathEscape(id), &st); err != nil {
			return err
		}
		g.mu.Lock()
		g.upsertLocked(st, g.now())
		g.mu.Unlock()
		return nil
	case "resume", "interrupt", "cancel":
		verb := "resume"
		if req.Action == "interrupt" {
			verb = "pause"
		} else if req.Action == "cancel" {
			verb = "stop"
		}
		var st gatewaySessionSnapshot
		if err := g.postJSON(ctx, "/v1/fak/session/"+url.PathEscape(id)+"/"+verb, map[string]any{}, &st); err != nil {
			return err
		}
		g.mu.Lock()
		g.upsertLocked(st, g.now())
		g.mu.Unlock()
		return nil
	case "archive":
		g.mu.Lock()
		defer g.mu.Unlock()
		rec, ok := g.snapshots[id]
		if !ok {
			return fmt.Errorf("session %q not found", id)
		}
		if !isTerminalGatewayRun(rec.state.Run) {
			return fmt.Errorf("session %q is not terminal", id)
		}
		delete(g.snapshots, id)
		return nil
	default:
		return fmt.Errorf("unsupported control action %q", req.Action)
	}
}

func (g *GatewaySessionSource) ResolveApproval(ctx context.Context, req SessionApprovalRequest) error {
	if g == nil || g.baseURL == "" {
		return fmt.Errorf("gateway session source: not configured")
	}
	id := strings.TrimSpace(req.SessionID)
	if id == "" {
		return fmt.Errorf("gateway session source: empty session id")
	}
	verb := "resume"
	if strings.EqualFold(strings.TrimSpace(req.Resolution), "decline") {
		verb = "stop"
	}
	var st gatewaySessionSnapshot
	if err := g.postJSON(ctx, "/v1/fak/session/"+url.PathEscape(id)+"/"+verb, map[string]any{"reason": req.Reason}, &st); err != nil {
		return err
	}
	g.mu.Lock()
	g.upsertLocked(st, g.now())
	g.mu.Unlock()
	return nil
}

func (g *GatewaySessionSource) Cursor() uint64 {
	g.mu.RLock()
	defer g.mu.RUnlock()
	return g.cursor
}

func (g *GatewaySessionSource) SnapshotCount() int {
	g.mu.RLock()
	defer g.mu.RUnlock()
	return len(g.snapshots)
}

func (g *GatewaySessionSource) upsertLocked(st gatewaySessionSnapshot, now time.Time) bool {
	id := strings.TrimSpace(st.TraceID)
	if id == "" {
		return false
	}
	st.TraceID = id
	if existing, ok := g.snapshots[id]; ok {
		if st.Rev < existing.state.Rev {
			return false
		}
		changed := existing.state != st
		g.snapshots[id] = gatewaySessionRecord{state: st, lastSeen: now}
		return changed
	}
	if len(g.snapshots) >= g.maxSessions {
		g.evictOneLocked()
	}
	g.snapshots[id] = gatewaySessionRecord{state: st, lastSeen: now}
	return true
}

func (g *GatewaySessionSource) evictOneLocked() {
	var victimID string
	var victimTime time.Time
	victimTerminal := false
	for id, rec := range g.snapshots {
		terminal := isTerminalGatewayRun(rec.state.Run)
		if victimID == "" ||
			(terminal && !victimTerminal) ||
			(terminal == victimTerminal && rec.lastSeen.Before(victimTime)) ||
			(terminal == victimTerminal && rec.lastSeen.Equal(victimTime) && id < victimID) {
			victimID = id
			victimTime = rec.lastSeen
			victimTerminal = terminal
		}
	}
	if victimID != "" {
		delete(g.snapshots, victimID)
	}
}

func (g *GatewaySessionSource) projectCard(rec gatewaySessionRecord) SessionCard {
	st := rec.state
	provider := strings.TrimSpace(st.ProviderBoundary.Provider)
	if provider == "" {
		provider = "fak-gateway"
	}
	workspace := strings.TrimSpace(st.ParentTrace)
	if workspace == "" {
		workspace = publicGatewayURL(g.baseURL)
	}
	state := mapGatewayRunState(st.Run)
	var usage *SessionUsage
	tokens := st.TokensUsed
	if tokens == 0 {
		tokens = st.TokenUsage
	}
	if tokens > 0 {
		usage = &SessionUsage{OutputTokens: int64(tokens)}
	}
	pending := ""
	if state == sessionAwaitingInput || state == sessionCancelled {
		pending = strings.TrimSpace(st.Reason)
	}
	return SessionCard{
		ID:                 st.TraceID,
		Provider:           provider,
		Workspace:          workspace,
		ExecutionEpoch:     st.Rev,
		State:              state,
		PendingInteraction: pending,
		LastEventAt:        rec.lastSeen,
		Usage:              usage,
		HasInputLease:      true,
		Capabilities:       gatewaySessionCapabilities(st.Run),
	}
}

func mapGatewayRunState(run string) SessionState {
	switch strings.ToLower(strings.TrimSpace(run)) {
	case "running", "throttled":
		return sessionWorking
	case "paused":
		return sessionAwaitingInput
	case "draining", "terminating", "stopped":
		return sessionCancelled
	default:
		return sessionIdle
	}
}

func isTerminalGatewayRun(run string) bool {
	switch strings.ToLower(strings.TrimSpace(run)) {
	case "stopped", "draining", "terminating":
		return true
	default:
		return false
	}
}

func gatewaySessionCapabilities(run string) map[string]SessionCapability {
	switch strings.ToLower(strings.TrimSpace(run)) {
	case "running", "throttled":
		return map[string]SessionCapability{
			"open":      {Enabled: true},
			"resume":    {Enabled: false, UnavailableReason: "session is already running"},
			"interrupt": {Enabled: true},
			"cancel":    {Enabled: true},
			"archive":   {Enabled: false, UnavailableReason: "terminal state required"},
		}
	case "paused":
		return map[string]SessionCapability{
			"open":      {Enabled: true},
			"resume":    {Enabled: true},
			"interrupt": {Enabled: false, UnavailableReason: "session is already paused"},
			"cancel":    {Enabled: true},
			"archive":   {Enabled: false, UnavailableReason: "terminal state required"},
		}
	case "draining", "terminating", "stopped":
		return map[string]SessionCapability{
			"open":      {Enabled: true},
			"resume":    {Enabled: false, UnavailableReason: "session is terminal"},
			"interrupt": {Enabled: false, UnavailableReason: "session is terminal"},
			"cancel":    {Enabled: false, UnavailableReason: "session is terminal"},
			"archive":   {Enabled: true},
		}
	default:
		return map[string]SessionCapability{
			"open":      {Enabled: true},
			"resume":    {Enabled: true},
			"interrupt": {Enabled: false, UnavailableReason: "session is not running"},
			"cancel":    {Enabled: true},
			"archive":   {Enabled: false, UnavailableReason: "terminal state required"},
		}
	}
}

func (g *GatewaySessionSource) getJSON(ctx context.Context, path string, dst any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, g.baseURL+path, nil)
	if err != nil {
		return err
	}
	if g.bearerToken != "" {
		req.Header.Set("Authorization", "Bearer "+g.bearerToken)
	}
	resp, err := g.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return fmt.Errorf("gateway %s returned %d: %s", path, resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	return json.NewDecoder(io.LimitReader(resp.Body, maxGatewaySessionResponseBytes)).Decode(dst)
}

func (g *GatewaySessionSource) postJSON(ctx context.Context, path string, body any, dst any) error {
	payload, err := json.Marshal(body)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, g.baseURL+path, bytes.NewReader(payload))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	if g.bearerToken != "" {
		req.Header.Set("Authorization", "Bearer "+g.bearerToken)
	}
	resp, err := g.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return fmt.Errorf("gateway %s returned %d: %s", path, resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	if dst == nil {
		return nil
	}
	return json.NewDecoder(io.LimitReader(resp.Body, maxGatewaySessionResponseBytes)).Decode(dst)
}
