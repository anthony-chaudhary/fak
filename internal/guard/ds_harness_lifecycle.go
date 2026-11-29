package guard

import (
	"errors"
	"sync"
)

// OwnerScope tracks reversible effects registered by one owner and unwinds
// them in reverse LIFO order on Close, safely tolerating reentrant Close calls.
type OwnerScope struct {
	mu      sync.Mutex
	owner   string
	closed  bool
	closing bool
	unwinds []func() error
}

// NewOwnerScope creates a reversible effect scope bound to owner.
func NewOwnerScope(owner string) *OwnerScope {
	return &OwnerScope{owner: owner}
}

// Defer registers a cleanup callback to run in LIFO order when the scope closes.
func (s *OwnerScope) Defer(fn func() error) error {
	if s == nil || fn == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return errors.New("guard: owner scope already closed")
	}
	s.unwinds = append(s.unwinds, fn)
	return nil
}

// Close unwinds registered effects in reverse order and is idempotent/reentrant-safe.
func (s *OwnerScope) Close() error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	if s.closed || s.closing {
		s.mu.Unlock()
		return nil
	}
	s.closing = true
	fns := s.unwinds
	s.unwinds = nil
	s.mu.Unlock()

	var firstErr error
	for i := len(fns) - 1; i >= 0; i-- {
		if err := fns[i](); err != nil && firstErr == nil {
			firstErr = err
		}
	}

	s.mu.Lock()
	s.closed = true
	s.closing = false
	s.mu.Unlock()
	return firstErr
}

// GenerationRoots names the active pin roots that protect standing composition
// generations from reclamation.
type GenerationRoots struct {
	Current     string
	LastGood    string
	Sessions    []string
	Checkpoints []string
}

// ReclaimableGenerations returns the subset of generations that are not pinned
// by Current, LastGood, active Sessions, or Checkpoints.
func ReclaimableGenerations(all []string, roots GenerationRoots) []string {
	pinned := make(map[string]struct{}, 2+len(roots.Sessions)+len(roots.Checkpoints))
	if roots.Current != "" {
		pinned[roots.Current] = struct{}{}
	}
	if roots.LastGood != "" {
		pinned[roots.LastGood] = struct{}{}
	}
	for _, g := range roots.Sessions {
		if g != "" {
			pinned[g] = struct{}{}
		}
	}
	for _, g := range roots.Checkpoints {
		if g != "" {
			pinned[g] = struct{}{}
		}
	}
	var reclaimable []string
	for _, g := range all {
		if _, ok := pinned[g]; !ok {
			reclaimable = append(reclaimable, g)
		}
	}
	return reclaimable
}
