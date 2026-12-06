package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/adjudicator"
)

type ToolTier string

const (
	TierHot  ToolTier = "hot"
	TierWarm ToolTier = "warm"
	TierCold ToolTier = "cold"
)

type DisclosureLevel string

const (
	LevelCategories  DisclosureLevel = "categories"
	LevelName        DisclosureLevel = "name"
	LevelStub        DisclosureLevel = "stub"
	LevelDescription DisclosureLevel = "description"
	LevelFull        DisclosureLevel = "full"
)

const (
	ToolFakToolLoad        = "fak_tool_load"
	ToolFakToolUnload      = "fak_tool_unload"
	EngineAgentProgressive = "agent.progressive"
	RungNameProgressive    = "agent.progressive"
	progressiveToolRank    = 21
)

type ToolEntry struct {
	Def         ToolDef
	Category    string
	Tier        ToolTier
	Tags        []string
	Summary     string
	ReadOnly    bool
	SchemaBytes int
}

type ProgressiveToolStats struct {
	TotalUniverse       int `json:"total_universe"`
	ActiveCount         int `json:"active_count"`
	DeferredCount       int `json:"deferred_count"`
	PromotedCount       int `json:"promoted_count"`
	AutoFaultedCount    int `json:"auto_faulted_count"`
	UniverseSchemaBytes int `json:"universe_schema_bytes"`
	ActiveSchemaBytes   int `json:"active_schema_bytes"`
	SavedSchemaBytes    int `json:"saved_schema_bytes"`
}

type ProgressiveToolSurface struct {
	mu               sync.RWMutex
	universeOrder    []string
	byName           map[string]ToolEntry
	hotOrder         []string
	hotSet           map[string]bool
	promotedOrder    []string
	active           map[string]bool
	promotedCount    int
	autoFaultedCount int
}

func NewProgressiveToolSurface(entries []ToolEntry, hotNames map[string]bool) *ProgressiveToolSurface {
	s := &ProgressiveToolSurface{
		byName: make(map[string]ToolEntry, len(entries)),
		hotSet: make(map[string]bool, len(hotNames)),
		active: make(map[string]bool, len(entries)),
	}
	for _, raw := range entries {
		name := strings.TrimSpace(raw.Def.Function.Name)
		if name == "" {
			continue
		}
		if _, exists := s.byName[name]; exists {
			continue
		}
		entry := raw
		if entry.SchemaBytes <= 0 {
			entry.SchemaBytes = toolBytes(entry.Def)
		}
		if len(raw.Tags) > 0 {
			entry.Tags = append([]string(nil), raw.Tags...)
		}
		isHot := hotNames[name] || entry.Tier == TierHot
		if isHot {
			entry.Tier = TierHot
			s.hotOrder = append(s.hotOrder, name)
			s.hotSet[name] = true
			s.active[name] = true
		} else if entry.Tier == "" {
			entry.Tier = TierCold
		}
		s.universeOrder = append(s.universeOrder, name)
		s.byName[name] = entry
	}
	return s
}

func (s *ProgressiveToolSurface) ActiveTools() []ToolDef {
	if s == nil {
		return nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]ToolDef, 0, len(s.hotOrder)+len(s.promotedOrder))
	for _, name := range s.hotOrder {
		out = append(out, s.byName[name].Def)
	}
	for _, name := range s.promotedOrder {
		out = append(out, s.byName[name].Def)
	}
	return out
}

func (s *ProgressiveToolSurface) Promote(names ...string) (promoted []string, unknown []string) {
	if s == nil {
		return nil, append([]string(nil), names...)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, raw := range names {
		name := strings.TrimSpace(raw)
		if name == "" {
			continue
		}
		if _, ok := s.byName[name]; !ok {
			unknown = append(unknown, name)
			continue
		}
		if s.promoteLocked(name) {
			promoted = append(promoted, name)
		}
	}
	return promoted, unknown
}

func (s *ProgressiveToolSurface) PromoteCategory(category string) (promoted []string) {
	if s == nil {
		return nil
	}
	target := strings.TrimSpace(category)
	if target == "" {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, name := range s.universeOrder {
		entry := s.byName[name]
		if !strings.EqualFold(strings.TrimSpace(entry.Category), target) {
			continue
		}
		if s.promoteLocked(name) {
			promoted = append(promoted, name)
		}
	}
	return promoted
}

func (s *ProgressiveToolSurface) promoteLocked(name string) bool {
	if s.active[name] {
		return false
	}
	s.active[name] = true
	s.promotedOrder = append(s.promotedOrder, name)
	s.promotedCount++
	return true
}

func (s *ProgressiveToolSurface) Demote(names ...string) (demoted []string) {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, raw := range names {
		name := strings.TrimSpace(raw)
		if name == "" || s.hotSet[name] || !s.active[name] {
			continue
		}
		delete(s.active, name)
		for i, p := range s.promotedOrder {
			if p == name {
				s.promotedOrder = append(s.promotedOrder[:i], s.promotedOrder[i+1:]...)
				break
			}
		}
		demoted = append(demoted, name)
	}
	return demoted
}

func (s *ProgressiveToolSurface) AutoFault(name string) (ToolDef, bool) {
	if s == nil {
		return ToolDef{}, false
	}
	key := strings.TrimSpace(name)
	if key == "" {
		return ToolDef{}, false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	entry, ok := s.byName[key]
	if !ok {
		return ToolDef{}, false
	}
	if s.promoteLocked(key) {
		s.autoFaultedCount++
	}
	return entry.Def, true
}

func (s *ProgressiveToolSurface) Universe() []ToolEntry {
	if s == nil {
		return nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]ToolEntry, 0, len(s.universeOrder))
	for _, name := range s.universeOrder {
		entry := s.byName[name]
		if len(entry.Tags) > 0 {
			entry.Tags = append([]string(nil), entry.Tags...)
		}
		out = append(out, entry)
	}
	return out
}

func (s *ProgressiveToolSurface) IsActive(name string) bool {
	if s == nil {
		return false
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.active[strings.TrimSpace(name)]
}

func (s *ProgressiveToolSurface) Stats() ProgressiveToolStats {
	if s == nil {
		return ProgressiveToolStats{}
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	var universeBytes, activeBytes int
	for _, name := range s.universeOrder {
		b := s.byName[name].SchemaBytes
		universeBytes += b
		if s.active[name] {
			activeBytes += b
		}
	}
	activeCount := len(s.hotOrder) + len(s.promotedOrder)
	return ProgressiveToolStats{
		TotalUniverse:       len(s.universeOrder),
		ActiveCount:         activeCount,
		DeferredCount:       len(s.universeOrder) - activeCount,
		PromotedCount:       s.promotedCount,
		AutoFaultedCount:    s.autoFaultedCount,
		UniverseSchemaBytes: universeBytes,
		ActiveSchemaBytes:   activeBytes,
		SavedSchemaBytes:    universeBytes - activeBytes,
	}
}

type progressiveSurfaceContextKey struct{}

func WithProgressiveSurfaceContext(ctx context.Context, surface *ProgressiveToolSurface) context.Context {
	if ctx == nil {
		ctx = context.Background()
	}
	return context.WithValue(ctx, progressiveSurfaceContextKey{}, surface)
}

func ProgressiveSurfaceFromContext(ctx context.Context) *ProgressiveToolSurface {
	if ctx == nil {
		return nil
	}
	s, _ := ctx.Value(progressiveSurfaceContextKey{}).(*ProgressiveToolSurface)
	return s
}

var (
	armedProgressiveTools   atomic.Bool
	progressiveGateOnce     sync.Once
	progressiveEngineOnce   sync.Once
	activeProgressiveEngine *progressiveToolEngine
)

type progressiveToolGate struct{}

func (progressiveToolGate) Caps() []abi.Capability { return nil }

func (progressiveToolGate) Adjudicate(_ context.Context, c *abi.ToolCall) abi.Verdict {
	if !armedProgressiveTools.Load() {
		return abi.Verdict{Kind: abi.VerdictDefer, By: RungNameProgressive}
	}
	if c.Tool == ToolFakToolLoad || c.Tool == ToolFakToolUnload {
		c.Engine = EngineAgentProgressive
		return abi.Verdict{Kind: abi.VerdictAllow, By: RungNameProgressive}
	}
	return abi.Verdict{Kind: abi.VerdictDefer, By: RungNameProgressive}
}

type progressiveToolEngine struct{}

func (*progressiveToolEngine) Caps() []abi.Capability { return nil }
func (*progressiveToolEngine) WeightBearing() bool    { return false }

type progressiveLoadRequest struct {
	Tools    []string `json:"tools,omitempty"`
	Category string   `json:"category,omitempty"`
}

type progressiveUnloadRequest struct {
	Tools []string `json:"tools,omitempty"`
}

func (*progressiveToolEngine) Complete(ctx context.Context, c *abi.ToolCall) (*abi.Result, error) {
	body, _ := decodeCallArgs(ctx, c.Args)
	surface := ProgressiveSurfaceFromContext(ctx)
	if surface == nil {
		errResp, _ := json.Marshal(map[string]any{
			"status": "error",
			"error":  "progressive tool surface is not bound to context",
		})
		return engineResult(ctx, c, body, errResp, true, EngineAgentProgressive), nil
	}

	switch c.Tool {
	case ToolFakToolLoad:
		var req progressiveLoadRequest
		if len(body) > 0 {
			if err := json.Unmarshal(body, &req); err != nil {
				errResp, _ := json.Marshal(map[string]any{
					"status": "error",
					"error":  fmt.Sprintf("invalid arguments JSON: %v", err),
				})
				return engineResult(ctx, c, body, errResp, true, EngineAgentProgressive), nil
			}
		}
		var promoted, unknown []string
		if len(req.Tools) > 0 {
			p, u := surface.Promote(req.Tools...)
			promoted = append(promoted, p...)
			unknown = append(unknown, u...)
		}
		if strings.TrimSpace(req.Category) != "" {
			promoted = append(promoted, surface.PromoteCategory(req.Category)...)
		}
		resp, _ := json.Marshal(map[string]any{
			"status":   "ok",
			"promoted": promoted,
			"unknown":  unknown,
			"stats":    surface.Stats(),
		})
		return engineResult(ctx, c, body, resp, false, EngineAgentProgressive), nil

	case ToolFakToolUnload:
		var req progressiveUnloadRequest
		if len(body) > 0 {
			if err := json.Unmarshal(body, &req); err != nil {
				errResp, _ := json.Marshal(map[string]any{
					"status": "error",
					"error":  fmt.Sprintf("invalid arguments JSON: %v", err),
				})
				return engineResult(ctx, c, body, errResp, true, EngineAgentProgressive), nil
			}
		}
		demoted := surface.Demote(req.Tools...)
		resp, _ := json.Marshal(map[string]any{
			"status":  "ok",
			"demoted": demoted,
			"stats":   surface.Stats(),
		})
		return engineResult(ctx, c, body, resp, false, EngineAgentProgressive), nil

	default:
		errResp, _ := json.Marshal(map[string]any{
			"status": "error",
			"error":  fmt.Sprintf("unknown progressive tool %q", c.Tool),
		})
		return engineResult(ctx, c, body, errResp, true, EngineAgentProgressive), nil
	}
}

func ArmProgressiveTools() ([]ToolDef, error) {
	armedProgressiveTools.Store(true)
	progressiveEngineOnce.Do(func() {
		activeProgressiveEngine = &progressiveToolEngine{}
		abi.RegisterEngine(EngineAgentProgressive, activeProgressiveEngine)
	})
	progressiveGateOnce.Do(func() {
		abi.RegisterAdjudicator(progressiveToolRank, progressiveToolGate{})
	})
	return ProgressiveToolCatalog(), nil
}

func DisarmProgressiveTools() {
	armedProgressiveTools.Store(false)
}

func ProgressiveToolCatalog() []ToolDef {
	if !armedProgressiveTools.Load() {
		return nil
	}
	return progressiveToolDefs()
}

func progressiveToolDefs() []ToolDef {
	return []ToolDef{
		{
			Type: "function",
			Function: ToolDefFunction{
				Name:        ToolFakToolLoad,
				Description: "Promote deferred tools or an entire tool category into the active tool surface.",
				Parameters:  rawSchema(`{"type":"object","properties":{"tools":{"type":"array","items":{"type":"string"},"description":"Tool names to promote into the active tool surface."},"category":{"type":"string","description":"Optional tool category to promote in full."}}}`),
			},
		},
		{
			Type: "function",
			Function: ToolDefFunction{
				Name:        ToolFakToolUnload,
				Description: "Demote previously promoted non-core tools from the active tool surface.",
				Parameters:  rawSchema(`{"type":"object","properties":{"tools":{"type":"array","items":{"type":"string"},"description":"Tool names to demote from the active tool surface."}},"required":["tools"]}`),
			},
		},
	}
}

func progressiveToolAllow() []string {
	if !armedProgressiveTools.Load() {
		return nil
	}
	return []string{ToolFakToolLoad, ToolFakToolUnload}
}

func admitProgressivePolicy(policy adjudicator.Policy) adjudicator.Policy {
	names := progressiveToolAllow()
	if len(names) == 0 {
		return policy
	}
	allow := make(map[string]bool, len(policy.Allow)+len(names))
	for name, admitted := range policy.Allow {
		allow[name] = admitted
	}
	for _, name := range names {
		if _, denied := policy.Deny[name]; !denied {
			allow[name] = true
		}
	}
	policy.Allow = allow
	return policy
}

func progressiveToolMeta(tool string) (map[string]string, bool) {
	if !armedProgressiveTools.Load() {
		return nil, false
	}
	if tool == ToolFakToolLoad || tool == ToolFakToolUnload {
		return map[string]string{
			"readOnlyHint":   "false",
			"idempotentHint": "true",
			"consistency":    "STRICT",
		}, true
	}
	return nil, false
}

func (s *ProgressiveToolSurface) SearchCandidates() []ToolSearchCandidate {
	if s == nil {
		return nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]ToolSearchCandidate, 0, len(s.universeOrder))
	for _, name := range s.universeOrder {
		entry := s.byName[name]
		out = append(out, ToolSearchCandidate{
			Def:         entry.Def,
			Category:    entry.Category,
			Tags:        append([]string(nil), entry.Tags...),
			Summary:     entry.Summary,
			Active:      s.active[name],
			ReadOnly:    entry.ReadOnly,
			SchemaBytes: entry.SchemaBytes,
		})
	}
	return out
}

func init() {
	progressiveSearchSurfaceHook = func(ctx context.Context) progressiveSearchSurface {
		s := ProgressiveSurfaceFromContext(ctx)
		if s == nil {
			return nil
		}
		return s
	}
	sessionInspectToolsHook = func(ctx context.Context) map[string]any {
		s := ProgressiveSurfaceFromContext(ctx)
		if s == nil {
			return nil
		}
		stats := s.Stats()
		catCounts := map[string]int{}
		for _, entry := range s.Universe() {
			cat := strings.TrimSpace(entry.Category)
			if cat == "" {
				cat = "general"
			}
			catCounts[cat]++
		}
		return map[string]any{
			"progressive_enabled":   true,
			"total_universe":        stats.TotalUniverse,
			"active_count":          stats.ActiveCount,
			"deferred_count":        stats.DeferredCount,
			"promoted_count":        stats.PromotedCount,
			"auto_faulted_count":    stats.AutoFaultedCount,
			"universe_schema_bytes": stats.UniverseSchemaBytes,
			"active_schema_bytes":   stats.ActiveSchemaBytes,
			"saved_schema_bytes":    stats.SavedSchemaBytes,
			"categories":            catCounts,
		}
	}
}
