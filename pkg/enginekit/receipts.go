package enginekit

import (
	"context"
	"sync"
)

// ReceiptSink records runtime or evaluation receipts emitted by an Engine.
type ReceiptSink interface {
	Record(ctx context.Context, receipt any) error
}

// NoopReceiptSink discards all recorded receipts.
type NoopReceiptSink struct{}

func (NoopReceiptSink) Record(_ context.Context, _ any) error {
	return nil
}

// MemoryReceiptSink stores recorded receipts in an in-memory, thread-safe slice.
type MemoryReceiptSink struct {
	mu       sync.Mutex
	receipts []any
}

func (s *MemoryReceiptSink) Record(ctx context.Context, receipt any) error {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return err
		}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.receipts = append(s.receipts, receipt)
	return nil
}

// Receipts returns a snapshot copy of all recorded receipts.
func (s *MemoryReceiptSink) Receipts() []any {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]any, len(s.receipts))
	copy(out, s.receipts)
	return out
}
