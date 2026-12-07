package gateway

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/modelroute"
)

const (
	upstreamWindowLoopInterval = 30 * time.Second
	upstreamWindowMaxAge       = 3 * time.Minute
	upstreamWindowRetryAfter   = 5 * time.Minute
	upstreamWindowProbeTimeout = 3 * time.Second
	upstreamWindowBodyCap      = 1 << 20
)

// upstreamWindowHTTPClient is the bounded discovery client; tests may replace it.
var upstreamWindowHTTPClient = &http.Client{Timeout: upstreamWindowProbeTimeout}

type upstreamWindowEntry struct {
	window   int
	observed time.Time
}

type upstreamWindowCache struct {
	mu        sync.Mutex
	byModel   map[string]upstreamWindowEntry
	nextProbe map[string]time.Time
	now       func() time.Time
}

func newUpstreamWindowCache() *upstreamWindowCache {
	return &upstreamWindowCache{
		byModel:   map[string]upstreamWindowEntry{},
		nextProbe: map[string]time.Time{},
		now:       time.Now,
	}
}

func (c *upstreamWindowCache) get(model string) int {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	e, ok := c.byModel[model]
	if !ok || c.now().Sub(e.observed) > upstreamWindowMaxAge {
		return 0
	}
	return e.window
}

func (c *upstreamWindowCache) due(model string) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return !c.now().Before(c.nextProbe[model])
}

func (c *upstreamWindowCache) record(model string, window int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	now := c.now()
	if window > 0 {
		c.byModel[model] = upstreamWindowEntry{window: window, observed: now}
		delete(c.nextProbe, model)
		return
	}
	c.nextProbe[model] = now.Add(upstreamWindowRetryAfter)
}

// upstreamWindowTarget is one proxied model the gateway can probe.
type upstreamWindowTarget struct {
	ModelID       string // public id the catalog advertises (the cache key)
	BaseURL       string // OpenAI-compatible base, e.g. http://host:8081/v1
	UpstreamModel string // wire model name sent as ?model=
	APIKey        string
}

func (s *Server) upstreamWindowTargets() []upstreamWindowTarget {
	if s == nil {
		return nil
	}
	var out []upstreamWindowTarget
	seen := map[string]bool{}
	add := func(t upstreamWindowTarget) {
		t.ModelID = strings.TrimSpace(t.ModelID)
		if t.ModelID == "" || strings.TrimSpace(t.BaseURL) == "" || seen[t.ModelID] {
			return
		}
		seen[t.ModelID] = true
		out = append(out, t)
	}
	var hp *agent.HTTPPlanner
	switch p := s.planner.(type) {
	case *agent.HTTPPlanner:
		hp = p
	case *DualPlanner:
		hp, _ = p.Proxy().(*agent.HTTPPlanner)
	}
	if hp != nil && (hp.LlamaSlotAffinity || s.llamaSlotAffinity) && hp.Provider == agent.ProviderOpenAI && hp.APIKeyFunc == nil {
		id := s.model
		if id == "" {
			id = hp.ModelID
		}
		add(upstreamWindowTarget{ModelID: id, BaseURL: hp.BaseURL, UpstreamModel: hp.ModelID, APIKey: hp.APIKey})
	}
	if s.roster != nil && s.llamaSlotAffinity {
		for _, binding := range s.roster.Bindings {
			target, err := s.roster.Resolve(binding.Model)
			if err != nil || !target.Zone().SelfHosted() {
				continue
			}
			switch target.Kind {
			case modelroute.KindLocal, modelroute.KindFleet:
			default:
				continue
			}
			key := ""
			if target.CredEnv != "" {
				key = os.Getenv(target.CredEnv)
			}
			add(upstreamWindowTarget{ModelID: binding.Model, BaseURL: target.BaseURL, UpstreamModel: target.UpstreamModel, APIKey: key})
		}
	}
	return out
}

// upstreamWindowFor is the advertised window for a proxied model id: 0 = unknown.
func (s *Server) upstreamWindowFor(model string) int {
	if s == nil {
		return 0
	}
	return s.upstreamWindows.get(model)
}

// rosterAdvertisedWindow is the context window /v1/models advertises for a roster
// binding. A single-member chain (no fallbacks) keeps the probed-only value it
// has always advertised. For a multi-member fallback chain it advertises the
// MINIMUM known positive window across the probed primary window and the declared
// ContextTokens of every chain member (the primary's declared limit included), so
// a prompt that fits the advertised window fits every hop failover can reach.
// Unknown (0) values do not veto: 0 means "no declared limit", so they are skipped
// rather than forcing the whole chain to unknown. If nothing is known the result is 0.
func (s *Server) rosterAdvertisedWindow(id string) int {
	probed := s.upstreamWindowFor(id)
	if s == nil || s.roster == nil {
		return probed
	}
	chain, err := s.roster.ResolveChain(id)
	if err != nil || len(chain) <= 1 {
		return probed
	}
	minKnown := 0
	consider := func(w int) {
		if w > 0 && (minKnown == 0 || w < minKnown) {
			minKnown = w
		}
	}
	consider(probed)
	for _, tgt := range chain {
		consider(tgt.ContextTokens)
	}
	return minKnown
}

// upstreamWindowTick is the supervised loop body: probe each due target and record it.
func (s *Server) upstreamWindowTick(ctx context.Context) error {
	if s.upstreamWindows == nil {
		return nil
	}
	for _, t := range s.upstreamWindowTargets() {
		if ctx.Err() != nil {
			return nil
		}
		if !s.upstreamWindows.due(t.ModelID) {
			continue
		}
		s.upstreamWindows.record(t.ModelID, probeUpstreamContextWindow(ctx, t))
	}
	return nil
}

func probeUpstreamContextWindow(ctx context.Context, t upstreamWindowTarget) int {
	var props struct {
		DefaultGenerationSettings struct {
			SlotWindow int `json:"n_ctx"`
		} `json:"default_generation_settings"`
		TotalSlots     int    `json:"total_slots"`
		FakSlotsSource string `json:"fak_total_slots_source"`
	}
	propsOK := upstreamWindowGet(ctx, t, "/props", &props)
	if propsOK && props.FakSlotsSource == "" {
		agent.RecordLlamaServerSlots(t.BaseURL, props.TotalSlots)
	}
	if propsOK && props.DefaultGenerationSettings.SlotWindow > 0 {
		return props.DefaultGenerationSettings.SlotWindow
	}
	var slots []struct {
		SlotWindow int `json:"n_ctx"`
	}
	if !upstreamWindowGet(ctx, t, "/slots", &slots) {
		return 0
	}
	window := 0
	for _, slot := range slots {
		if slot.SlotWindow > 0 && (window == 0 || slot.SlotWindow < window) {
			window = slot.SlotWindow
		}
	}
	return window
}

func upstreamWindowGet(ctx context.Context, t upstreamWindowTarget, route string, v any) bool {
	ctx, cancel := context.WithTimeout(ctx, upstreamWindowProbeTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, upstreamRootURL(t.BaseURL, route, t.UpstreamModel), nil)
	if err != nil {
		return false
	}
	if t.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+t.APIKey)
	}
	resp, err := upstreamWindowHTTPClient.Do(req)
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return false
	}
	return json.NewDecoder(io.LimitReader(resp.Body, upstreamWindowBodyCap)).Decode(v) == nil
}

func upstreamRootURL(base, route, model string) string {
	base = strings.TrimRight(strings.TrimSpace(base), "/")
	base = strings.TrimSuffix(base, "/v1")
	u := base + route
	if model = strings.TrimSpace(model); model != "" {
		u += "?model=" + url.QueryEscape(model)
	}
	return u
}
