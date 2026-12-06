package main

import (
	"context"
	"os"
	"sync"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

type serveCUDAGraphState int32

const (
	cudaGraphStateIdle serveCUDAGraphState = iota
	cudaGraphStateWarming
	cudaGraphStateReady
	cudaGraphStateFailed
	cudaGraphStateDisabled
)

func (s serveCUDAGraphState) String() string {
	switch s {
	case cudaGraphStateIdle:
		return "idle"
	case cudaGraphStateWarming:
		return "warming"
	case cudaGraphStateReady:
		return "ready"
	case cudaGraphStateFailed:
		return "failed"
	case cudaGraphStateDisabled:
		return "disabled"
	default:
		return "unknown"
	}
}

type serveCUDAGraphWarmup struct {
	state   atomic.Int32
	profile *model.StartupProfile
	mu      sync.Mutex
	started bool
	cancel  context.CancelFunc
	done    chan struct{}
	err     error
	dur     time.Duration
}

func newServeCUDAGraphWarmup(enabled bool, prof *model.StartupProfile) *serveCUDAGraphWarmup {
	w := &serveCUDAGraphWarmup{
		profile: prof,
		done:    make(chan struct{}),
	}
	if !enabled {
		w.state.Store(int32(cudaGraphStateDisabled))
	}
	return w
}

func (w *serveCUDAGraphWarmup) State() serveCUDAGraphState {
	if w == nil {
		return cudaGraphStateDisabled
	}
	return serveCUDAGraphState(w.state.Load())
}

func (w *serveCUDAGraphWarmup) Duration() time.Duration {
	if w == nil {
		return 0
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.dur
}

func (w *serveCUDAGraphWarmup) Err() error {
	if w == nil {
		return nil
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.err
}

func (w *serveCUDAGraphWarmup) StartAsync(ctx context.Context, captureFn func(context.Context) error) bool {
	if w == nil || captureFn == nil {
		return false
	}
	if !w.state.CompareAndSwap(int32(cudaGraphStateIdle), int32(cudaGraphStateWarming)) {
		return false
	}
	if ctx == nil {
		ctx = context.Background()
	}
	warmCtx, cancel := context.WithCancel(ctx)
	w.mu.Lock()
	w.started = true
	w.cancel = cancel
	w.mu.Unlock()

	go func() {
		defer close(w.done)
		defer cancel()
		span := w.profile.StartDeferredPhase(model.StartupPhaseGraphCaptureDeferred)
		start := time.Now()
		err := captureFn(warmCtx)
		dur := time.Since(start)
		span.End(0)

		w.mu.Lock()
		w.err = err
		w.dur = dur
		w.mu.Unlock()
		if err != nil {
			w.state.Store(int32(cudaGraphStateFailed))
		} else {
			w.state.Store(int32(cudaGraphStateReady))
		}
	}()
	return true
}

func (w *serveCUDAGraphWarmup) AcquireDecodeGate(ctx context.Context) (func(), bool) {
	noop := func() {}
	if w == nil {
		return noop, false
	}
	switch w.State() {
	case cudaGraphStateReady:
		return noop, true
	case cudaGraphStateDisabled, cudaGraphStateFailed, cudaGraphStateIdle:
		return noop, false
	case cudaGraphStateWarming:
		if ctx == nil {
			ctx = context.Background()
		}
		select {
		case <-w.done:
			return noop, w.State() == cudaGraphStateReady
		case <-ctx.Done():
			return noop, false
		}
	default:
		return noop, false
	}
}

func (w *serveCUDAGraphWarmup) WaitOrRunUncaptured(ctx context.Context, waitBudget time.Duration) (bool, time.Duration) {
	if w == nil {
		return false, 0
	}
	switch w.State() {
	case cudaGraphStateReady:
		return true, 0
	case cudaGraphStateWarming:
		if waitBudget <= 0 {
			return false, 0
		}
		if ctx == nil {
			ctx = context.Background()
		}
		start := time.Now()
		timer := time.NewTimer(waitBudget)
		defer timer.Stop()
		select {
		case <-w.done:
			return w.State() == cudaGraphStateReady, time.Since(start)
		case <-timer.C:
			return w.State() == cudaGraphStateReady, time.Since(start)
		case <-ctx.Done():
			return false, time.Since(start)
		}
	default:
		return false, 0
	}
}

func (w *serveCUDAGraphWarmup) Wait(ctx context.Context) error {
	if w == nil {
		return nil
	}
	w.mu.Lock()
	started := w.started
	w.mu.Unlock()
	if !started {
		return nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	select {
	case <-w.done:
		return w.Err()
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (w *serveCUDAGraphWarmup) Close() {
	if w == nil {
		return
	}
	w.mu.Lock()
	started := w.started
	cancel := w.cancel
	w.mu.Unlock()
	if cancel != nil {
		cancel()
	}
	if started {
		<-w.done
	}
}

func startServeDeferredCUDAGraphWarmup(ctx context.Context, sf *serveFlags, rt *serveRuntime, prof *model.StartupProfile) *serveCUDAGraphWarmup {
	if sf == nil || rt == nil || rt.chatBackend == nil {
		return newServeCUDAGraphWarmup(false, prof)
	}
	flagOn := sf.cudaGraph != nil && *sf.cudaGraph
	envOn := os.Getenv("FAK_CUDA_GRAPH") == "1"
	_, autoOn := serveCUDABlackwellAutoGraph(os.Getenv, rt.chatBackend)
	if !flagOn && !envOn && !autoOn {
		return newServeCUDAGraphWarmup(false, prof)
	}
	w := newServeCUDAGraphWarmup(true, prof)
	w.StartAsync(ctx, func(warmCtx context.Context) error {
		if err := warmCtx.Err(); err != nil {
			return err
		}
		compute.EnableCUDAGraph()
		return nil
	})
	return w
}
