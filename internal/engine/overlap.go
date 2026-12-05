package engine

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"
)

// OverlapConfig holds concurrency configuration.
type OverlapConfig struct {
	InFlightDepth    int  `json:"in_flight_depth"`
	TransferCapC     int  `json:"transfer_cap_c,omitempty"`
	SuccessorCofetch bool `json:"successor_cofetch,omitempty"`
}

type LookaheadCofetchFunc[T any] func(ctx context.Context, transferCapC int, successorCofetch bool) (T, error)

// InFlightTask defines an executable task.
type InFlightTask[T any] struct {
	ID        string
	DependsOn []string
	Execute   func(ctx context.Context) (T, error)
}

// OverlapResult records the outcome of a finished task.
type OverlapResult[T any] struct {
	ID        string
	Value     T
	Err       error
	Duration  time.Duration
	Committed bool
}

type taskRecord[T any] struct {
	seq       uint64
	id        string
	done      chan struct{}
	committed bool
	finished  bool
	result    *OverlapResult[T]
}

// OverlapRunner coordinates concurrent task execution.
type OverlapRunner[T any] struct {
	depth            int
	transferCapC     int
	successorCofetch bool
	inFlight         atomic.Int64
	nextID           atomic.Uint64
	sem              chan struct{}
	closeCh          chan struct{}
	closed           bool

	mu        sync.Mutex
	tasks     map[uint64]*taskRecord[T]
	tasksByID map[string][]*taskRecord[T]
	results   []*OverlapResult[T]
	buffered  []*OverlapResult[T]
	yielded   map[*OverlapResult[T]]bool
	wg        sync.WaitGroup
}

// NewOverlapRunner creates a scheduler with bounded depth.
func NewOverlapRunner[T any](depth int) *OverlapRunner[T] {
	if depth < 0 {
		depth = 0
	}
	var sem chan struct{}
	if depth > 0 {
		sem = make(chan struct{}, depth)
	}
	return &OverlapRunner[T]{
		depth:     depth,
		sem:       sem,
		closeCh:   make(chan struct{}),
		tasks:     make(map[uint64]*taskRecord[T]),
		tasksByID: make(map[string][]*taskRecord[T]),
		yielded:   make(map[*OverlapResult[T]]bool),
	}
}

func NewOverlapRunnerWithConfig[T any](cfg OverlapConfig) *OverlapRunner[T] {
	r := NewOverlapRunner[T](cfg.InFlightDepth)
	if cfg.TransferCapC > 0 {
		r.transferCapC = cfg.TransferCapC
	}
	r.successorCofetch = cfg.SuccessorCofetch
	return r
}

func (s *OverlapRunner[T]) SubmitLookahead(
	ctx context.Context,
	id string,
	dependsOn []string,
	fn LookaheadCofetchFunc[T],
) (*OverlapResult[T], error) {
	capC := s.transferCapC
	cofetch := s.successorCofetch
	return s.Submit(ctx, InFlightTask[T]{
		ID:        id,
		DependsOn: dependsOn,
		Execute: func(execCtx context.Context) (T, error) {
			return fn(execCtx, capC, cofetch)
		},
	})
}

// Depth returns configured in-flight depth.
func (s *OverlapRunner[T]) Depth() int {
	return s.depth
}

// InFlightCount returns current active in-flight count.
func (s *OverlapRunner[T]) InFlightCount() int64 {
	return s.inFlight.Load()
}

func (s *OverlapRunner[T]) enqueueTask(ctx context.Context, task InFlightTask[T]) (*taskRecord[T], []<-chan struct{}, error) {
	seq := s.nextID.Add(1)
	taskID := task.ID
	if taskID == "" {
		taskID = fmt.Sprintf("task-%d-%d", time.Now().UnixNano(), seq)
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	if s.closed {
		return nil, nil, errors.New("scheduler closed")
	}
	if ctx.Err() != nil {
		return nil, nil, ctx.Err()
	}

	var waitChans []<-chan struct{}
	for _, depID := range task.DependsOn {
		for _, dep := range s.tasksByID[depID] {
			if !dep.committed {
				waitChans = append(waitChans, dep.done)
			}
		}
	}

	rec := &taskRecord[T]{
		seq:  seq,
		id:   taskID,
		done: make(chan struct{}),
	}
	s.tasks[seq] = rec
	s.tasksByID[taskID] = append(s.tasksByID[taskID], rec)
	return rec, waitChans, nil
}

func (s *OverlapRunner[T]) removeTaskLocked(rec *taskRecord[T]) {
	delete(s.tasks, rec.seq)
	recs := s.tasksByID[rec.id]
	for i, r := range recs {
		if r == rec {
			recs[i] = recs[len(recs)-1]
			recs[len(recs)-1] = nil
			recs = recs[:len(recs)-1]
			break
		}
	}
	if len(recs) == 0 {
		delete(s.tasksByID, rec.id)
	} else {
		s.tasksByID[rec.id] = recs
	}
}

func (s *OverlapRunner[T]) finishTaskLocked(rec *taskRecord[T]) {
	s.removeTaskLocked(rec)
	rec.finished = true
	close(rec.done)
}

func (s *OverlapRunner[T]) abortTask(rec *taskRecord[T]) {
	s.mu.Lock()
	s.finishTaskLocked(rec)
	s.mu.Unlock()
}

func (s *OverlapRunner[T]) waitDeps(ctx context.Context, rec *taskRecord[T], waitChans []<-chan struct{}) error {
	for _, ch := range waitChans {
		select {
		case <-ch:
		case <-ctx.Done():
			s.abortTask(rec)
			return ctx.Err()
		case <-s.closeCh:
			s.abortTask(rec)
			return errors.New("scheduler closed")
		}
	}
	return nil
}

// Submit enqueues or executes a task.
func (s *OverlapRunner[T]) Submit(ctx context.Context, task InFlightTask[T]) (*OverlapResult[T], error) {
	rec, waitChans, err := s.enqueueTask(ctx, task)
	if err != nil {
		return nil, err
	}
	if err := s.waitDeps(ctx, rec, waitChans); err != nil {
		return nil, err
	}

	if s.depth <= 0 {
		s.inFlight.Add(1)
		start := time.Now()
		val, execErr := task.Execute(ctx)
		dur := time.Since(start)
		s.inFlight.Add(-1)

		res := &OverlapResult[T]{
			ID:        rec.id,
			Value:     val,
			Err:       execErr,
			Duration:  dur,
			Committed: true,
		}

		s.mu.Lock()
		rec.committed = true
		rec.result = res
		s.results = append(s.results, res)
		s.yielded[res] = true
		s.finishTaskLocked(rec)
		s.mu.Unlock()

		return res, execErr
	}

	select {
	case s.sem <- struct{}{}:
	case <-ctx.Done():
		s.abortTask(rec)
		return nil, ctx.Err()
	case <-s.closeCh:
		s.abortTask(rec)
		return nil, errors.New("scheduler closed")
	}

	s.inFlight.Add(1)
	s.wg.Add(1)

	go func() {
		defer func() {
			if r := recover(); r != nil {
				s.mu.Lock()
				rec.committed = true
				res := &OverlapResult[T]{
					ID:        rec.id,
					Err:       fmt.Errorf("task panicked: %v", r),
					Committed: true,
				}
				rec.result = res
				s.results = append(s.results, res)
				s.buffered = append(s.buffered, res)
				s.mu.Unlock()
			}
			s.inFlight.Add(-1)
			<-s.sem
			s.wg.Done()
			s.mu.Lock()
			s.finishTaskLocked(rec)
			s.mu.Unlock()
		}()

		start := time.Now()
		val, execErr := task.Execute(ctx)
		dur := time.Since(start)

		res := &OverlapResult[T]{
			ID:        rec.id,
			Value:     val,
			Err:       execErr,
			Duration:  dur,
			Committed: true,
		}

		s.mu.Lock()
		rec.committed = true
		rec.result = res
		s.results = append(s.results, res)
		s.buffered = append(s.buffered, res)
		s.mu.Unlock()
	}()

	s.mu.Lock()
	var yielded *OverlapResult[T]
	if len(s.buffered) >= s.depth {
		yielded = s.buffered[0]
		s.buffered[0] = nil
		s.buffered = s.buffered[1:]
		s.yielded[yielded] = true
	}
	s.mu.Unlock()

	return yielded, nil
}

// Drain awaits pending in-flight tasks and collects remaining results.
func (s *OverlapRunner[T]) Drain(ctx context.Context) ([]*OverlapResult[T], error) {
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-s.closeCh:
		return nil, errors.New("scheduler closed")
	default:
	}

	for {
		var pending []<-chan struct{}
		s.mu.Lock()
		for _, rec := range s.tasks {
			if !rec.finished {
				pending = append(pending, rec.done)
			}
		}
		s.mu.Unlock()

		if len(pending) == 0 {
			break
		}

		for _, ch := range pending {
			select {
			case <-ch:
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-s.closeCh:
				return nil, errors.New("scheduler closed")
			}
		}
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	var remaining []*OverlapResult[T]
	for _, r := range s.results {
		if !s.yielded[r] {
			remaining = append(remaining, r)
			s.yielded[r] = true
		}
	}
	s.buffered = nil
	return remaining, nil
}

// Results returns all committed results in order.
func (s *OverlapRunner[T]) Results() []*OverlapResult[T] {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]*OverlapResult[T], len(s.results))
	copy(out, s.results)
	return out
}

// Close marks scheduler closed.
func (s *OverlapRunner[T]) Close() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return
	}
	s.closed = true
	close(s.closeCh)
}
