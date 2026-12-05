package model

import (
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"sync"
)

var (
	ErrTooLarge    = errors.New("model: dist transport payload exceeds the link limit")
	ErrLinkDown    = errors.New("model: dist transport link down")
	ErrPeerTimeout = errors.New("model: dist transport peer timeout or down (retryable)")
	ErrCorrupt     = errors.New("model: dist transport corrupt frame")
)

// DistLink is one peer link's state as observed by this rank.
type DistLink struct {
	Peer int
	Up   bool
	Last error // nil while healthy; ErrPeerTimeout or ErrCorrupt once the link failed
}

type DistTransport interface {
	Send(peer int, payload []byte) error
	Recv(buf []byte) (peer int, n int, ok bool)
	Links() []DistLink
	// Limit is the largest payload a link carries.
	Limit() int
	Close() error
}

const distTransportLimit = 1 << 20

func ClassifyDistTransportError(err error) error {
	if err == nil {
		return nil
	}
	var opErr *net.OpError
	switch {
	case errors.Is(err, ErrCorrupt):
		return ErrCorrupt
	case errors.As(err, &opErr):
		return ErrPeerTimeout
	case errors.Is(err, io.EOF), errors.Is(err, net.ErrClosed), os.IsTimeout(err):
		return ErrPeerTimeout
	default:
		return ErrCorrupt
	}
}

type distTransport struct {
	g     *DistComm
	limit int

	mu     sync.Mutex
	links  []DistLink     // index = peer rank; links[rank].Up tracks liveness
	inbox  []chan []byte  // index = peer rank; nil where no link
	stop   chan struct{}  // closed once (under mu) by Close
	wg     sync.WaitGroup // one entry per live link reader
	cursor int            // round-robin start for Recv, guarded by mu
}

func NewDistTransport(g *DistComm) DistTransport {
	if g == nil {
		return nil
	}
	t := &distTransport{
		g:     g,
		limit: distTransportLimit,
		links: make([]DistLink, g.size),
		inbox: make([]chan []byte, g.size),
		stop:  make(chan struct{}),
	}
	for r := 0; r < g.size; r++ {
		if r == g.rank {
			continue
		}
		conn := g.linkConn(r)
		if conn == nil {
			t.links[r] = DistLink{Peer: r}
			continue
		}
		t.links[r] = DistLink{Peer: r, Up: true}
		t.inbox[r] = make(chan []byte, 8)
		g.attachPump(conn)
		t.wg.Add(1)
		go t.pump(r, conn)
	}
	return t
}

func (t *distTransport) pump(peer int, conn net.Conn) {
	defer t.wg.Done()
	for {
		select {
		case <-t.stop:
			t.g.failPending(conn, net.ErrClosed)
			return
		default:
		}
		frame, err := readFrame(conn)
		if err != nil {
			t.failLink(peer, ClassifyDistTransportError(err))
			t.g.failPending(conn, err)
			return
		}
		if len(frame) == 0 {
			t.failLink(peer, ErrCorrupt)
			t.g.failPending(conn, ErrCorrupt)
			return
		}
		if distOp(frame[0]) == opTransportCtrl {
			t.deliverControl(peer, frame[1:])
			continue
		}
		t.g.enqueuePending(conn, frame)
	}
}

func (t *distTransport) deliverControl(peer int, data []byte) {
	select {
	case t.inbox[peer] <- data:
	case <-t.stop:
	}
}

func (t *distTransport) failLink(peer int, cause error) {
	t.mu.Lock()
	if t.links[peer].Up {
		t.links[peer].Up = false
		t.links[peer].Last = cause
	}
	t.mu.Unlock()
}

func (t *distTransport) Send(peer int, payload []byte) error {
	if peer == t.g.rank || peer < 0 || peer >= t.g.size {
		return fmt.Errorf("model: dist transport send to peer %d of %d ranks: %w", peer, t.g.size, ErrLinkDown)
	}
	t.mu.Lock()
	up := t.links[peer].Up
	t.mu.Unlock()
	if !up {
		return fmt.Errorf("model: dist transport send to peer %d: %w", peer, ErrLinkDown)
	}
	if len(payload) > t.limit {
		return fmt.Errorf("model: dist transport send to peer %d: payload %d bytes exceeds link limit %d: %w",
			peer, len(payload), t.limit, ErrTooLarge)
	}
	if err := writeRequestRaw(t.g.linkConn(peer), opTransportCtrl, payload); err != nil {
		t.failLink(peer, ClassifyDistTransportError(err))
		return fmt.Errorf("model: dist transport send to peer %d: %w", peer, ErrLinkDown)
	}
	return nil
}

func (t *distTransport) Recv(buf []byte) (int, int, bool) {
	t.mu.Lock()
	defer t.mu.Unlock()
	size := t.g.size
	start := t.cursor
	for i := 0; i < size; i++ {
		peer := (start + i) % size
		ch := t.inbox[peer]
		if ch == nil || !t.links[peer].Up {
			continue
		}
		select {
		case data := <-ch:
			t.cursor = peer + 1
			if len(data) > len(buf) {
				continue
			}
			return peer, copy(buf, data), true
		default:
		}
	}
	return 0, 0, false
}

// Links implements DistTransport.
func (t *distTransport) Links() []DistLink {
	t.mu.Lock()
	defer t.mu.Unlock()
	out := make([]DistLink, 0, t.g.size-1)
	for r, l := range t.links {
		if r == t.g.rank {
			continue
		}
		out = append(out, l)
	}
	return out
}

// Limit implements DistTransport.
func (t *distTransport) Limit() int { return t.limit }

func (t *distTransport) Close() error {
	t.mu.Lock()
	select {
	case <-t.stop:
		t.mu.Unlock()
		return nil
	default:
		close(t.stop)
	}
	t.mu.Unlock()
	var first error
	for r := 0; r < t.g.size; r++ {
		if c := t.g.linkConn(r); c != nil {
			if err := c.Close(); err != nil && first == nil {
				first = err
			}
		}
	}
	t.wg.Wait()
	return first
}

// distTransport satisfies the DistTransport vtable.
var _ DistTransport = (*distTransport)(nil)
