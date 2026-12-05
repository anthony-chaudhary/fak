package model

import (
	"sync"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type backendExecutionScope struct {
	owner    *sync.Mutex
	sessions []*Session
	after    []func()
	drains   []func()
	live     bool
}

func backendExecutionOwner(be compute.Backend) *sync.Mutex {
	provider, ok := be.(compute.ForwardExecutionOwnerBackend)
	if !ok {
		return nil
	}
	owner := provider.ForwardExecutionOwner()
	if owner == nil {
		panic("model: backend advertises a nil execution owner")
	}
	return owner
}

func beginBackendExecution(be compute.Backend) *backendExecutionScope {
	owner := backendExecutionOwner(be)
	if owner == nil {
		return nil
	}
	owner.Lock()
	return &backendExecutionScope{owner: owner, live: true}
}

func (s *Session) beginBackendExecution() *backendExecutionScope {
	if s == nil {
		return nil
	}
	scope := beginBackendExecution(s.Backend)
	// If binding fails, do not strand the newly acquired domain.
	bound := false
	defer func() {
		if !bound && scope != nil {
			scope.finish()
		}
	}()
	scope.bind(s)
	bound = true
	return scope
}

func (scope *backendExecutionScope) bind(s *Session) {
	if scope == nil || s == nil {
		return
	}
	if scope.live && s.backendExecutionScope == scope {
		return // Explicit private nesting borrows this same operation's lease.
	}
	if !scope.live || s.backendExecutionScope != nil {
		panic("model: invalid or overlapping owned session scope")
	}
	if owner := backendExecutionOwner(s.Backend); owner != nil && owner != scope.owner {
		panic("model: session and execution scope domains differ")
	}
	s.backendExecutionScope = scope
	scope.sessions = append(scope.sessions, s)
}

func (scope *backendExecutionScope) beforeRelease(f func()) {
	if scope == nil || !scope.live {
		panic("model: drain queued on expired execution scope")
	}
	scope.drains = append(scope.drains, f)
}

func (scope *backendExecutionScope) afterRelease(f func()) {
	if scope == nil {
		f()
		return
	}
	if !scope.live {
		panic("model: retirement queued on expired execution scope")
	}
	scope.after = append(scope.after, f)
}

func (scope *backendExecutionScope) finish() {
	if scope == nil {
		return
	}
	scope.release(recover(), false)
}

func (scope *backendExecutionScope) finishCompleted(complete *bool) {
	if scope == nil {
		return
	}
	completed := *complete
	cleanup := scope.releaseCleanup(nil)
	if completed && cleanup.present {
		panic(cleanup.value)
	}
}

func (scope *backendExecutionScope) finishError(err *error) {
	if scope == nil {
		return
	}
	scope.release(recover(), err != nil && *err != nil)
}

func (scope *backendExecutionScope) release(primary any, failed bool) {
	cleanup := scope.releaseCleanup(primary)
	if cleanup.legacyValue != nil && !failed {
		panic(cleanup.legacyValue)
	}
}

type backendCleanupPanic struct {
	value       any
	present     bool
	legacyValue any
}

func (scope *backendExecutionScope) releaseCleanup(primary any) (cleanup backendCleanupPanic) {
	if !scope.live {
		if primary != nil {
			panic(primary)
		}
		panic("model: execution scope released twice")
	}
	drains := scope.drains
	scope.drains = nil
	for _, f := range drains {
		scope.runCleanup(&cleanup, f)
	}
	scope.live = false
	for _, s := range scope.sessions {
		s.backendExecutionScope = nil
	}
	scope.sessions = nil
	after := scope.after
	scope.after = nil
	scope.owner.Unlock()
	for _, f := range after {
		scope.runCleanup(&cleanup, f)
	}
	if primary != nil {
		panic(primary)
	}
	// Goexit does not return through the callback boundary or publish an outcome.
	return cleanup
}

func (*backendExecutionScope) runCleanup(cleanup *backendCleanupPanic, f func()) {
	completed := false
	defer func() {
		r := recover()
		if !completed && !cleanup.present {
			cleanup.value, cleanup.present = r, true
		}
		if r != nil && cleanup.legacyValue == nil {
			cleanup.legacyValue = r
		}
	}()
	f()
	completed = true
}

func (s *Session) closeBackendOwned() {
	if s == nil {
		return
	}
	scope := s.backendExecutionScope
	if owner := backendExecutionOwner(s.Backend); owner != nil &&
		(scope == nil || !scope.live || scope.owner != owner) {
		panic("model: selected teardown has no matching execution scope")
	}
	if s.v41RoutedInputs != nil {
		o := s.v41RoutedInputs
		if cleanup := o.release(); cleanup.present && s.halFailure == nil {
			cause, known := v41RoutedCohortPanicCause(cleanup.value)
			if !known {
				cause = v41RoutedCohortUnknownPanic(cleanup.value)
			}
			s.halFailure = &BackendForwardOperationError{Backend: o.backend.Name(), Forward: ForwardPathKind("deepseek41"), Path: "v41-routed-input", Layer: o.layer, Stage: "cleanup", Cause: cause}
			if known {
				cleanup.value = s.halFailure
			}
			defer func() { panic(cleanup.value) }()
		}
	}
	if cleanup := s.drainV41RoutedOutputs(); cleanup.present {
		defer func() { panic(cleanup.value) }()
	}
	if s.halFailure != nil {
		defer func() { s.halClosed = true; _ = recover() }()
	}
	s.closeOwned(scope)
}
