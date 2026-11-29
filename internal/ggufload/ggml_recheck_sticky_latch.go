package ggufload

import (
	"errors"
	"sync"
)

var ErrStickyBackendPoisoned = errors.New("ggufload: backend poisoned by prior execution failure")

// StickyErrorLatch models a fail-closed execution latch: once a non-nil error
// is recorded, all subsequent Compute calls refuse immediately until Reset.
type StickyErrorLatch struct {
	mu      sync.Mutex
	latched error
}

// Latch records a failure, poisoning the latch until Reset is called.
func (l *StickyErrorLatch) Latch(err error) {
	if err == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.latched == nil {
		l.latched = err
	}
}

// Err returns the currently latched error, or nil if healthy.
func (l *StickyErrorLatch) Err() error {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.latched
}

// Run executes fn only if the latch is clear; if fn returns an error, it is
// latched so future calls fail closed without invoking fn.
func (l *StickyErrorLatch) Run(fn func() error) error {
	l.mu.Lock()
	if l.latched != nil {
		err := l.latched
		l.mu.Unlock()
		return errors.Join(ErrStickyBackendPoisoned, err)
	}
	l.mu.Unlock()

	if err := fn(); err != nil {
		l.Latch(err)
		return err
	}
	return nil
}

// Reset clears the latched error after backend recreation.
func (l *StickyErrorLatch) Reset() {
	l.mu.Lock()
	l.latched = nil
	l.mu.Unlock()
}
