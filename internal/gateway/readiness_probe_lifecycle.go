package gateway

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"
)

// ErrWarmupTimeout identifies a bounded startup wait whose worker did not return.
var ErrWarmupTimeout = errors.New("backend startup warmup timed out")

var ErrWarmupInProgress = errors.New("backend startup warmup already running")

type warmupProbeLifecycle struct {
	runMu sync.Mutex
	mu    sync.Mutex
	done  <-chan struct{}
}

func (l *warmupProbeLifecycle) begin() error {
	if !l.runMu.TryLock() {
		return ErrWarmupInProgress
	}
	l.mu.Lock()
	pending := l.pendingLocked()
	l.mu.Unlock()
	if pending {
		l.runMu.Unlock()
		return fmt.Errorf("%w: previous decode confirm still running", ErrWarmupTimeout)
	}
	return nil
}

func (l *warmupProbeLifecycle) end() { l.runMu.Unlock() }

func (l *warmupProbeLifecycle) pendingLocked() bool {
	if l.done == nil {
		return false
	}
	select {
	case <-l.done:
		l.done = nil
		return false
	default:
		return true
	}
}

func (l *warmupProbeLifecycle) run(ctx context.Context, ceiling time.Duration, probe func(context.Context)) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	l.mu.Lock()
	if l.pendingLocked() {
		l.mu.Unlock()
		return fmt.Errorf("%w: previous decode confirm still running", ErrWarmupTimeout)
	}
	done := make(chan struct{})
	l.done = done
	l.mu.Unlock()
	probeCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	go func() {
		probe(probeCtx)
		close(done)
	}()
	var timeout <-chan time.Time
	if ceiling > 0 {
		timer := time.NewTimer(ceiling)
		defer timer.Stop()
		timeout = timer.C
	}
	select {
	case <-done:
		return ctx.Err()
	case <-ctx.Done():
		return ctx.Err()
	case <-timeout:
		return fmt.Errorf("%w: decode confirm exceeded %s", ErrWarmupTimeout, ceiling)
	}
}
