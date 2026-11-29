package cohortbatch

import "sync"

// RowSink is a worker's sole path to a caller's emit callback. A caller that
// returns early on cancellation calls Close first; Close waits out any emit
// currently in flight so the worker can never invoke emit after the caller
// returns.
type RowSink[Tok any] struct {
	mu     sync.Mutex
	closed bool
	emit   func(Tok) bool
}

// NewRowSink wraps emit in a closeable RowSink.
func NewRowSink[Tok any](emit func(Tok) bool) *RowSink[Tok] {
	return &RowSink[Tok]{emit: emit}
}

// Send forwards tok to emit while the sink is open, returning false once
// closed or when emit returns false.
func (s *RowSink[Tok]) Send(tok Tok) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return !s.closed && s.emit != nil && s.emit(tok)
}

// Close prevents any future Send from invoking emit and synchronizes with any
// in-flight Send.
func (s *RowSink[Tok]) Close() {
	s.mu.Lock()
	s.closed = true
	s.mu.Unlock()
}
