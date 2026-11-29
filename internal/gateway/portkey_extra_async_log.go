package gateway

import (
	"sync"
	"sync/atomic"
)

// AsyncLogEntry represents a non-blocking observability log record.
type AsyncLogEntry struct {
	Route  string
	Status int
	Tokens int
}

// AsyncLogDispatcher buffers log entries off the request hot path and flushes
// them in a background worker, draining deterministically on Close.
type AsyncLogDispatcher struct {
	ch      chan AsyncLogEntry
	dropped atomic.Int64
	wg      sync.WaitGroup
	once    sync.Once
}

// NewAsyncLogDispatcher starts a bounded background log dispatcher.
func NewAsyncLogDispatcher(bufSize int, sink func(AsyncLogEntry)) *AsyncLogDispatcher {
	if bufSize <= 0 {
		bufSize = 64
	}
	d := &AsyncLogDispatcher{
		ch: make(chan AsyncLogEntry, bufSize),
	}
	d.wg.Add(1)
	go func() {
		defer d.wg.Done()
		for entry := range d.ch {
			if sink != nil {
				sink(entry)
			}
		}
	}()
	return d
}

// Enqueue submits an entry without blocking the caller; returns false if full.
func (d *AsyncLogDispatcher) Enqueue(entry AsyncLogEntry) bool {
	select {
	case d.ch <- entry:
		return true
	default:
		d.dropped.Add(1)
		return false
	}
}

// Dropped returns the count of entries dropped due to a full buffer.
func (d *AsyncLogDispatcher) Dropped() int64 {
	return d.dropped.Load()
}

// Close closes the queue and waits for all buffered entries to flush.
func (d *AsyncLogDispatcher) Close() {
	d.once.Do(func() {
		close(d.ch)
	})
	d.wg.Wait()
}
