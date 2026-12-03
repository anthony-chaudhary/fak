package model

import (
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"
)

const (
	// HeaderHalogenKeep marks a session handle to be kept alive after a turn.
	HeaderHalogenKeep = "X-Halogen-Keep"
	// HeaderHalogenFrom specifies parent handle(s) for fork (1) or join (2+).
	HeaderHalogenFrom = "X-Halogen-From"
)

// SessionHandle tracks keep, fork, and join lineage for a model session.
type SessionHandle struct {
	ID         string
	ParentID   string
	JoinedFrom []string
	Keep       bool
	State      string
	CreatedAt  time.Time
	UpdatedAt  time.Time
}

// SessionHandleManager manages session handles driven by X-Halogen-Keep and
// X-Halogen-From headers.
type SessionHandleManager struct {
	mu      sync.Mutex
	nowFn   func() time.Time
	handles map[string]*SessionHandle
}

// NewSessionHandleManager constructs a SessionHandleManager.
func NewSessionHandleManager(nowFn func() time.Time) *SessionHandleManager {
	if nowFn == nil {
		nowFn = time.Now
	}
	return &SessionHandleManager{
		nowFn:   nowFn,
		handles: make(map[string]*SessionHandle),
	}
}

// ApplyHeaders creates or updates a session handle according to X-Halogen-Keep
// and X-Halogen-From headers.
func (m *SessionHandleManager) ApplyHeaders(sessionID string, headers map[string]string) (*SessionHandle, error) {
	sessionID = strings.TrimSpace(sessionID)
	if sessionID == "" {
		return nil, errors.New("sessionID must be non-empty")
	}

	keep := parseHeaderBool(headers[HeaderHalogenKeep])
	fromList := parseFromHeader(headers[HeaderHalogenFrom])

	m.mu.Lock()
	defer m.mu.Unlock()

	for _, src := range fromList {
		if src == sessionID {
			return nil, fmt.Errorf("session %q cannot reference itself in %s", sessionID, HeaderHalogenFrom)
		}
		if _, ok := m.handles[src]; !ok {
			return nil, fmt.Errorf("unknown source handle %q in %s", src, HeaderHalogenFrom)
		}
	}

	now := m.nowFn()
	existing, exists := m.handles[sessionID]
	if !exists {
		existing = &SessionHandle{
			ID:        sessionID,
			CreatedAt: now,
		}
		m.handles[sessionID] = existing
	}

	if len(fromList) == 1 {
		existing.ParentID = fromList[0]
		existing.JoinedFrom = nil
	} else if len(fromList) > 1 {
		existing.ParentID = ""
		existing.JoinedFrom = append([]string(nil), fromList...)
	}

	existing.Keep = keep
	if keep {
		existing.State = "kept"
	} else if len(fromList) > 1 {
		existing.State = "joined"
	} else {
		existing.State = "active"
	}
	existing.UpdatedAt = now

	return cloneHandle(existing), nil
}

// Fork creates a new session handle branched from an existing parent handle.
func (m *SessionHandleManager) Fork(newID, parentID string) (*SessionHandle, error) {
	return m.ApplyHeaders(newID, map[string]string{
		HeaderHalogenFrom: parentID,
	})
}

// Join creates a new session handle merged from two or more source handles.
func (m *SessionHandleManager) Join(newID string, fromIDs []string) (*SessionHandle, error) {
	if len(fromIDs) < 2 {
		return nil, errors.New("join requires at least 2 source handles")
	}
	return m.ApplyHeaders(newID, map[string]string{
		HeaderHalogenFrom: strings.Join(fromIDs, ","),
	})
}

// Release removes a handle unless it is marked Keep. Returns true if removed.
func (m *SessionHandleManager) Release(sessionID string) bool {
	m.mu.Lock()
	defer m.mu.Unlock()

	h, ok := m.handles[sessionID]
	if !ok || h.Keep {
		return false
	}
	delete(m.handles, sessionID)
	return true
}

// ForceClose removes a handle regardless of its Keep flag.
func (m *SessionHandleManager) ForceClose(sessionID string) bool {
	m.mu.Lock()
	defer m.mu.Unlock()

	if _, ok := m.handles[sessionID]; !ok {
		return false
	}
	delete(m.handles, sessionID)
	return true
}

// Get returns a snapshot of a session handle if present.
func (m *SessionHandleManager) Get(sessionID string) (*SessionHandle, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()

	h, ok := m.handles[sessionID]
	if !ok {
		return nil, false
	}
	return cloneHandle(h), true
}

func parseHeaderBool(raw string) bool {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "1", "true", "yes", "on":
		return true
	default:
		return false
	}
}

func parseFromHeader(raw string) []string {
	if strings.TrimSpace(raw) == "" {
		return nil
	}
	parts := strings.Split(raw, ",")
	out := make([]string, 0, len(parts))
	seen := make(map[string]struct{}, len(parts))
	for _, p := range parts {
		id := strings.TrimSpace(p)
		if id == "" {
			continue
		}
		if _, dup := seen[id]; dup {
			continue
		}
		seen[id] = struct{}{}
		out = append(out, id)
	}
	return out
}

func cloneHandle(h *SessionHandle) *SessionHandle {
	cp := *h
	if h.JoinedFrom != nil {
		cp.JoinedFrom = append([]string(nil), h.JoinedFrom...)
	}
	return &cp
}
