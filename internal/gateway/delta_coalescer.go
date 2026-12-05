package gateway

import (
	"context"
	"errors"
	"io"
	"strings"
	"sync"
)

// DeltaChunk represents a text chunk and associated token count emitted during generation.
type DeltaChunk struct {
	Text    string
	Tokens  int
	buf     *[]byte
	held    bool
	barrier bool // serialized protocol event: never merge through this boundary
	// reasoning carries reasoning_content text; it never merges with content.
	reasoning bool
}

const maxPooledDeltaCap = 64 << 10

var deltaBufPool = sync.Pool{
	New: func() any {
		b := make([]byte, 0, 256)
		return &b
	},
}

func getDeltaBuf() *[]byte {
	bp := deltaBufPool.Get().(*[]byte)
	*bp = (*bp)[:0]
	return bp
}

func putDeltaBuf(bp *[]byte) {
	if bp == nil || cap(*bp) > maxPooledDeltaCap {
		return
	}
	*bp = (*bp)[:0]
	deltaBufPool.Put(bp)
}

const (
	streamPendingBytes  = 1 << 20
	streamPendingEvents = 1024
)

var (
	errStreamBackpressure = errors.New("downstream stream pending output limit exceeded")
	errStreamDelivery     = errors.New("downstream stream delivery failed")
)

type CoalescingSender struct {
	mu             sync.Mutex
	pending        []DeltaChunk
	pendingHead    int
	bufferedBytes  int
	bufferedEvents int
	closed         bool
	firstError     error
	preserveChunks bool
	ctx            context.Context
	onError        func()
	notify         chan struct{}
	done           chan struct{}
}

func NewCoalescingSender(deliverFn func(DeltaChunk) error) *CoalescingSender {
	return newCoalescingSender(context.Background(), false, deliverFn, nil)
}

func newCoalescingSender(ctx context.Context, preserveChunks bool, deliverFn func(DeltaChunk) error, onError func()) *CoalescingSender {
	s := &CoalescingSender{
		ctx: ctx, preserveChunks: preserveChunks, onError: onError,
		notify: make(chan struct{}, 1), done: make(chan struct{}),
	}
	go s.drainConsumer(deliverFn)
	return s
}

func (s *CoalescingSender) Send(text string, tokens int) error {
	return s.send(DeltaChunk{Text: text, Tokens: tokens})
}

func (s *CoalescingSender) activity() error { return s.send(DeltaChunk{held: true}) }

func (s *CoalescingSender) reasoning(text string) error {
	if text == "" {
		return nil
	}
	return s.send(DeltaChunk{Text: text, reasoning: true})
}

func (s *CoalescingSender) barrier(frame string) error {
	return s.send(DeltaChunk{Text: frame, barrier: true})
}

func (s *CoalescingSender) send(chunk DeltaChunk) error {
	if s == nil {
		return nil
	}
	if err := s.ctx.Err(); err != nil {
		s.fail(err)
		return err
	}
	s.mu.Lock()
	if s.closed {
		err := s.firstError
		if err == nil {
			err = io.ErrClosedPipe
		}
		s.mu.Unlock()
		return err
	}
	if !chunk.held && !chunk.barrier && chunk.Text == "" && chunk.Tokens == 0 {
		s.mu.Unlock()
		return nil
	}
	last := len(s.pending) - 1
	hasLast := last >= s.pendingHead
	if chunk.held && hasLast && s.pending[last].held {
		s.mu.Unlock()
		return nil
	}
	merge := !s.preserveChunks && !chunk.held && !chunk.barrier && hasLast && !s.pending[last].held && !s.pending[last].barrier && s.pending[last].reasoning == chunk.reasoning
	if len(chunk.Text) > streamPendingBytes-s.bufferedBytes || (!merge && s.bufferedEvents >= streamPendingEvents) {
		s.mu.Unlock()
		s.fail(errStreamBackpressure)
		return errStreamBackpressure
	}
	s.bufferedBytes += len(chunk.Text)
	if merge {
		if s.pending[last].buf != nil {
			*s.pending[last].buf = append(*s.pending[last].buf, chunk.Text...)
		} else {
			s.pending[last].Text += chunk.Text
		}
		s.pending[last].Tokens += chunk.Tokens
	} else {
		if !chunk.held && !chunk.barrier && !s.preserveChunks {
			bp := getDeltaBuf()
			*bp = append(*bp, chunk.Text...)
			chunk.Text = ""
			chunk.buf = bp
		} else if !chunk.held {
			// Do not retain a larger producer backing string through a small slice.
			chunk.Text = strings.Clone(chunk.Text)
		}
		s.pending = append(s.pending, chunk)
		s.bufferedEvents++
	}
	s.mu.Unlock()
	s.wake()
	return nil
}

func (s *CoalescingSender) wake() {
	select {
	case s.notify <- struct{}{}:
	default:
	}
}

func (s *CoalescingSender) fail(err error) {
	s.mu.Lock()
	first := s.firstError == nil
	if first {
		s.firstError = err
	}
	s.closed = true
	for i := s.pendingHead; i < len(s.pending); i++ {
		if s.pending[i].buf != nil {
			putDeltaBuf(s.pending[i].buf)
			s.pending[i].buf = nil
		}
	}
	s.pending = nil
	s.pendingHead = 0
	s.mu.Unlock()
	s.wake()
	if first && s.onError != nil {
		s.onError()
	}
}

func (s *CoalescingSender) Close() error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	s.closed = true
	s.mu.Unlock()
	s.wake()
	<-s.done
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.firstError
}

func (s *CoalescingSender) drainConsumer(deliverFn func(DeltaChunk) error) {
	defer func() {
		if recover() != nil {
			s.fail(errStreamDelivery)
		}
		close(s.done)
	}()
	for {
		select {
		case <-s.notify:
		case <-s.ctx.Done():
			s.fail(s.ctx.Err())
			return
		}
		for {
			if err := s.ctx.Err(); err != nil {
				s.fail(err)
				return
			}
			s.mu.Lock()
			if s.firstError != nil || s.pendingHead >= len(s.pending) {
				closed := s.closed
				s.mu.Unlock()
				if closed {
					return
				}
				break
			}
			chunk := s.pending[s.pendingHead]
			s.pending[s.pendingHead] = DeltaChunk{}
			s.pendingHead++
			if s.pendingHead == len(s.pending) {
				s.pending = s.pending[:0]
				s.pendingHead = 0
			}
			s.mu.Unlock()
			textLen := len(chunk.Text)
			if chunk.buf != nil {
				textLen = len(*chunk.buf)
				chunk.Text = string(*chunk.buf)
				putDeltaBuf(chunk.buf)
				chunk.buf = nil
			}
			if deliverFn != nil {
				if err := deliverFn(chunk); err != nil {
					s.fail(err)
					return
				}
			}
			s.mu.Lock()
			s.bufferedBytes -= textLen
			s.bufferedEvents--
			s.mu.Unlock()
		}
	}
}
