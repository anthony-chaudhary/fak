package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/modelroute"
)

type ComponentReloadStatus struct {
	ComponentID  string `json:"component_id"`
	Plane        string `json:"plane"`
	Configured   bool   `json:"configured"`
	Generation   int    `json:"generation"`
	Reloads      int64  `json:"reloads"`
	Rollbacks    int64  `json:"rollbacks"`
	Source       string `json:"source,omitempty"`
	LastStatus   string `json:"last_status,omitempty"`
	LastReloadAt string `json:"last_reload_at,omitempty"`
	LastError    string `json:"last_error,omitempty"`
}

type ComponentReloadResult struct {
	ComponentID string `json:"component_id"`
	Plane       string `json:"plane"`
	Generation  int    `json:"generation"`
	Reloaded    bool   `json:"reloaded"`
	RolledBack  bool   `json:"rolled_back,omitempty"`
	Source      string `json:"source,omitempty"`
	Summary     string `json:"summary,omitempty"`
	Digest      string `json:"digest,omitempty"`
}

type ComponentReloadRequest struct {
	ComponentID string          `json:"component_id"`
	Payload     json.RawMessage `json:"payload,omitempty"`
}

type ComponentRollbackRequest struct {
	ComponentID string `json:"component_id"`
	Generation  int    `json:"generation"`
	Op          string `json:"op,omitempty"`
}

type ComponentListResponse struct {
	Components []ComponentReloadStatus `json:"components"`
}

type ComponentReloader interface {
	ID() string
	Plane() string
	Status() ComponentReloadStatus
	Reload(ctx context.Context, payload json.RawMessage) (ComponentReloadResult, error)
	Rollback(ctx context.Context, generation int) (ComponentReloadResult, error)
}

type ComponentOpRollbacker interface {
	RollbackOp(ctx context.Context, op string, generation int) (ComponentReloadResult, error)
}

type ComponentRegistry struct {
	mu        sync.RWMutex
	reloaders map[string]ComponentReloader
}

func (r *ComponentRegistry) Register(reloader ComponentReloader) {
	if r == nil || reloader == nil {
		return
	}
	id := strings.TrimSpace(reloader.ID())
	if id == "" {
		return
	}
	r.mu.Lock()
	if r.reloaders == nil {
		r.reloaders = make(map[string]ComponentReloader)
	}
	r.reloaders[id] = reloader
	r.mu.Unlock()
}

func (r *ComponentRegistry) Get(id string) ComponentReloader {
	if r == nil {
		return nil
	}
	id = strings.TrimSpace(id)
	if id == "" {
		return nil
	}
	r.mu.RLock()
	reloader := r.reloaders[id]
	r.mu.RUnlock()
	return reloader
}

func (r *ComponentRegistry) Has(id string) bool {
	return r.Get(id) != nil
}

func (r *ComponentRegistry) List() []ComponentReloadStatus {
	if r == nil {
		return []ComponentReloadStatus{}
	}
	r.mu.RLock()
	snapshot := make([]ComponentReloader, 0, len(r.reloaders))
	for _, reloader := range r.reloaders {
		snapshot = append(snapshot, reloader)
	}
	r.mu.RUnlock()

	statuses := make([]ComponentReloadStatus, 0, len(snapshot))
	for _, reloader := range snapshot {
		statuses = append(statuses, reloader.Status())
	}
	sort.Slice(statuses, func(i, j int) bool {
		return statuses[i].ComponentID < statuses[j].ComponentID
	})
	return statuses
}

func (s *Server) RegisterComponentReloader(r ComponentReloader) {
	if s == nil {
		return
	}
	s.components.Register(r)
}

func (s *Server) ComponentReloaders() []ComponentReloadStatus {
	if s == nil {
		return nil
	}
	s.ensureBuiltinComponentReloaders()
	return s.components.List()
}

func (s *Server) componentReloader(id string) ComponentReloader {
	if s == nil {
		return nil
	}
	s.ensureBuiltinComponentReloaders()
	return s.components.Get(id)
}

func (s *Server) ensureBuiltinComponentReloaders() {
	if s == nil {
		return
	}
	if s.reloadPolicy != nil && !s.components.Has("policy") {
		s.components.Register(&policyComponentAdapter{
			server:       s,
			rollbacksGen: make(map[int]func()),
		})
	}
	if s.currentRouteWatcher() != nil && !s.components.Has("route") {
		s.components.Register(&routeComponentAdapter{
			server:    s,
			prevByGen: make(map[int]*modelroute.Manifest),
		})
	}
}

type policyComponentAdapter struct {
	server       *Server
	mu           sync.Mutex
	rollbacks    int64
	source       string
	lastStatus   string
	lastReloadAt string
	lastError    string
	rollbacksGen map[int]func()
	lastRollback func()
}

func (a *policyComponentAdapter) ID() string    { return "policy" }
func (a *policyComponentAdapter) Plane() string { return "policy" }

func (a *policyComponentAdapter) Status() ComponentReloadStatus {
	reloads := a.server.policyReloads.Load()
	a.mu.Lock()
	defer a.mu.Unlock()
	return ComponentReloadStatus{
		ComponentID:  a.ID(),
		Plane:        a.Plane(),
		Configured:   a.server.reloadPolicy != nil,
		Generation:   int(reloads),
		Reloads:      reloads,
		Rollbacks:    a.rollbacks,
		Source:       a.source,
		LastStatus:   a.lastStatus,
		LastReloadAt: a.lastReloadAt,
		LastError:    a.lastError,
	}
}

func (a *policyComponentAdapter) Reload(ctx context.Context, _ json.RawMessage) (ComponentReloadResult, error) {
	if a.server.reloadPolicy == nil {
		return ComponentReloadResult{}, errors.New("policy reload is not configured")
	}
	resp, err := a.server.reloadPolicy(ctx)
	now := time.Now().UTC().Format(time.RFC3339)
	if err != nil {
		a.mu.Lock()
		a.lastStatus = "error"
		a.lastError = err.Error()
		a.lastReloadAt = now
		a.mu.Unlock()
		return ComponentReloadResult{}, err
	}
	gen := int(a.server.policyReloads.Add(1))
	a.server.armPolicyCanary(resp.Rollback)
	a.mu.Lock()
	if resp.Source != "" {
		a.source = resp.Source
	}
	a.lastStatus = "reloaded"
	a.lastError = ""
	a.lastReloadAt = now
	if resp.Rollback != nil {
		a.rollbacksGen[gen] = resp.Rollback
		a.lastRollback = resp.Rollback
	}
	a.mu.Unlock()
	return ComponentReloadResult{
		ComponentID: a.ID(),
		Plane:       a.Plane(),
		Generation:  gen,
		Reloaded:    resp.Reloaded,
		RolledBack:  resp.RolledBack,
		Source:      resp.Source,
		Summary:     resp.Summary,
		Digest:      resp.EffectiveDigest,
	}, nil
}

func (a *policyComponentAdapter) Rollback(_ context.Context, generation int) (ComponentReloadResult, error) {
	a.mu.Lock()
	var fn func()
	if generation > 0 {
		fn = a.rollbacksGen[generation]
	} else {
		fn = a.lastRollback
	}
	if fn == nil {
		a.mu.Unlock()
		return ComponentReloadResult{}, errors.New("policy rollback is not available")
	}
	a.mu.Unlock()

	fn()
	a.server.policyCanaryRolledBack.Store(true)
	now := time.Now().UTC().Format(time.RFC3339)

	a.mu.Lock()
	a.rollbacks++
	a.lastStatus = "rolled_back"
	a.lastError = ""
	a.lastReloadAt = now
	source := a.source
	a.mu.Unlock()

	return ComponentReloadResult{
		ComponentID: a.ID(),
		Plane:       a.Plane(),
		Generation:  int(a.server.policyReloads.Load()),
		RolledBack:  true,
		Source:      source,
	}, nil
}

type routeComponentAdapter struct {
	server       *Server
	mu           sync.Mutex
	reloads      int64
	rollbacks    int64
	source       string
	lastStatus   string
	lastReloadAt string
	lastError    string
	prevByGen    map[int]*modelroute.Manifest
	lastPrev     *modelroute.Manifest
}

func (a *routeComponentAdapter) ID() string    { return "route" }
func (a *routeComponentAdapter) Plane() string { return "route" }

func (a *routeComponentAdapter) Status() ComponentReloadStatus {
	w := a.server.currentRouteWatcher()
	a.mu.Lock()
	reloads := a.reloads
	if a.server.route != nil {
		reloads = a.server.route.Reloads()
	}
	st := ComponentReloadStatus{
		ComponentID:  a.ID(),
		Plane:        a.Plane(),
		Configured:   w != nil,
		Generation:   int(reloads),
		Reloads:      reloads,
		Rollbacks:    a.rollbacks,
		Source:       a.source,
		LastStatus:   a.lastStatus,
		LastReloadAt: a.lastReloadAt,
		LastError:    a.lastError,
	}
	a.mu.Unlock()
	return st
}

func (a *routeComponentAdapter) Reload(_ context.Context, _ json.RawMessage) (ComponentReloadResult, error) {
	w := a.server.currentRouteWatcher()
	if w == nil {
		return ComponentReloadResult{}, errors.New("route reload is not configured")
	}
	var prev *modelroute.Manifest
	if a.server.route != nil {
		prev = a.server.route.Manifest()
	}
	ev := w.Reload()
	now := time.Now().UTC().Format(time.RFC3339)
	if ev.Err != nil {
		a.mu.Lock()
		a.lastStatus = "error"
		a.lastError = ev.Err.Error()
		a.lastReloadAt = now
		a.mu.Unlock()
		return ComponentReloadResult{}, ev.Err
	}
	a.mu.Lock()
	a.reloads = ev.Reloads
	if ev.Path != "" {
		a.source = ev.Path
	}
	if ev.Reloaded {
		a.lastStatus = "reloaded"
		if prev != nil {
			a.prevByGen[int(ev.Reloads)] = prev
			a.lastPrev = prev
		}
	} else {
		a.lastStatus = "unchanged"
	}
	a.lastError = ""
	a.lastReloadAt = now
	a.mu.Unlock()
	return ComponentReloadResult{
		ComponentID: a.ID(),
		Plane:       a.Plane(),
		Generation:  int(ev.Reloads),
		Reloaded:    ev.Reloaded,
		Source:      ev.Path,
	}, nil
}

func (a *routeComponentAdapter) Rollback(_ context.Context, generation int) (ComponentReloadResult, error) {
	if a.server.route == nil {
		return ComponentReloadResult{}, errors.New("route rollback is not configured")
	}
	a.mu.Lock()
	var prev *modelroute.Manifest
	if generation > 0 {
		prev = a.prevByGen[generation]
	} else {
		prev = a.lastPrev
	}
	if prev == nil {
		a.mu.Unlock()
		return ComponentReloadResult{}, errors.New("route rollback is not available")
	}
	a.mu.Unlock()

	a.server.route.Store(prev)
	reloads := a.server.route.Reloads()
	now := time.Now().UTC().Format(time.RFC3339)

	a.mu.Lock()
	a.reloads = reloads
	a.rollbacks++
	a.lastStatus = "rolled_back"
	a.lastError = ""
	a.lastReloadAt = now
	source := a.source
	a.mu.Unlock()

	return ComponentReloadResult{
		ComponentID: a.ID(),
		Plane:       a.Plane(),
		Generation:  int(reloads),
		RolledBack:  true,
		Source:      source,
	}, nil
}

func (s *Server) handleFakComponents(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet) {
		return
	}
	writeJSON(w, http.StatusOK, ComponentListResponse{
		Components: s.ComponentReloaders(),
	})
}

func (s *Server) handleFakComponentsReload(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	var req ComponentReloadRequest
	if !decodeRequestBody(w, r, &req) {
		return
	}
	componentID := strings.TrimSpace(req.ComponentID)
	if componentID == "" {
		writeErr(w, http.StatusBadRequest, "component_id is required")
		return
	}
	reloader := s.componentReloader(componentID)
	if reloader == nil {
		writeErr(w, http.StatusNotFound, "unknown component: "+componentID)
		return
	}
	res, err := reloader.Reload(r.Context(), req.Payload)
	if err != nil {
		s.logf("gateway: component %s reload failed: %v", componentID, err)
		writeErr(w, http.StatusBadRequest, "component reload failed: "+err.Error())
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleFakComponentsRollback(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	var req ComponentRollbackRequest
	if !decodeRequestBody(w, r, &req) {
		return
	}
	componentID := strings.TrimSpace(req.ComponentID)
	if componentID == "" {
		writeErr(w, http.StatusBadRequest, "component_id is required")
		return
	}
	reloader := s.componentReloader(componentID)
	if reloader == nil {
		writeErr(w, http.StatusNotFound, "unknown component: "+componentID)
		return
	}
	op := strings.TrimSpace(req.Op)
	var (
		res ComponentReloadResult
		err error
	)
	if op != "" {
		opRollbacker, ok := reloader.(ComponentOpRollbacker)
		if !ok {
			writeErr(w, http.StatusBadRequest, "component rollback does not support op selector: "+componentID)
			return
		}
		res, err = opRollbacker.RollbackOp(r.Context(), op, req.Generation)
	} else {
		res, err = reloader.Rollback(r.Context(), req.Generation)
	}
	if err != nil {
		s.logf("gateway: component %s rollback failed: %v", componentID, err)
		writeErr(w, http.StatusBadRequest, "component rollback failed: "+err.Error())
		return
	}
	writeJSON(w, http.StatusOK, res)
}
