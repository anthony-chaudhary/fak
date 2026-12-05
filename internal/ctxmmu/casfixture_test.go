package ctxmmu_test

import (
	"container/list"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

type casFixture struct {
	mu       sync.Mutex
	blobs    map[string][]byte
	bytes    int64
	maxBytes int64
	pins     map[string]int
	lru      *list.List
	lruIndex map[string]*list.Element
}

var testCAS = newCasFixture()

func init() {
	abi.RegisterRegionBackend(testCAS)
	abi.RegisterPageOutBackend("blob", testCAS)
}

func newCasFixture() *casFixture {
	return &casFixture{
		blobs:    make(map[string][]byte),
		maxBytes: 1 << 30,
		pins:     make(map[string]int),
		lru:      list.New(),
		lruIndex: make(map[string]*list.Element),
	}
}

func digestOf(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func (s *casFixture) storeLocked(d string, b []byte) {
	s.blobs[d] = append([]byte(nil), b...)
	s.bytes += int64(len(b))
	if s.pins[d] == 0 {
		s.lruIndex[d] = s.lru.PushFront(d)
	}
	s.evictExcessLocked()
}

func (s *casFixture) evictExcessLocked() {
	if s.maxBytes <= 0 {
		return
	}
	for s.bytes > s.maxBytes {
		el := s.lru.Back()
		if el == nil {
			return
		}
		d := el.Value.(string)
		s.lru.Remove(el)
		delete(s.lruIndex, d)
		if b, ok := s.blobs[d]; ok {
			s.bytes -= int64(len(b))
			delete(s.blobs, d)
		}
	}
}

func (s *casFixture) Put(ctx context.Context, b []byte) (abi.Ref, error) {
	r := abi.Ref{Digest: digestOf(b), Len: int64(len(b)), Taint: abi.TaintTainted, Scope: abi.ScopeAgent}
	if len(b) <= 256 {
		r.Kind = abi.RefInline
		r.Inline = append([]byte(nil), b...)
		return r, nil
	}
	r.Kind = abi.RefBlob // RefInline is the zero value; the CAS path must set Kind explicitly
	d := r.Digest
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.blobs[d]; !ok {
		s.storeLocked(d, b)
	}
	return r, nil
}

func (s *casFixture) Resolve(ctx context.Context, r abi.Ref) ([]byte, error) {
	switch r.Kind {
	case abi.RefInline:
		return append([]byte(nil), r.Inline...), nil
	case abi.RefBlob, abi.RefRegion:
		s.mu.Lock()
		defer s.mu.Unlock()
		b, ok := s.blobs[r.Digest]
		if !ok {
			return nil, fmt.Errorf("casfixture: unknown digest %s", r.Digest)
		}
		return append([]byte(nil), b...), nil
	default:
		return nil, fmt.Errorf("casfixture: unknown RefKind %d", r.Kind)
	}
}

func (s *casFixture) PageOut(ctx context.Context, r abi.Ref) (abi.Ref, error) {
	b, err := s.Resolve(ctx, r)
	if err != nil {
		return abi.Ref{}, err
	}
	d := digestOf(b)
	s.mu.Lock()
	if _, ok := s.blobs[d]; !ok {
		s.storeLocked(d, b)
	}
	s.mu.Unlock()
	return abi.Ref{Kind: abi.RefBlob, Digest: d, Len: int64(len(b)), Taint: r.Taint, Scope: r.Scope}, nil
}

func (s *casFixture) PageIn(ctx context.Context, h abi.Ref) (abi.Ref, error) {
	b, err := s.Resolve(ctx, h)
	if err != nil {
		return abi.Ref{}, err
	}
	return abi.Ref{Kind: abi.RefInline, Digest: h.Digest, Inline: b, Len: int64(len(b)), Taint: h.Taint, Scope: h.Scope}, nil
}

func (s *casFixture) Pin(digest string) {
	if digest == "" {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.pins[digest]++
	if s.pins[digest] == 1 {
		if el, ok := s.lruIndex[digest]; ok {
			s.lru.Remove(el)
			delete(s.lruIndex, digest)
		}
	}
}

func (s *casFixture) Unpin(digest string) {
	if digest == "" {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	n := s.pins[digest]
	if n <= 0 {
		return
	}
	if n == 1 {
		delete(s.pins, digest)
		if _, ok := s.blobs[digest]; ok {
			s.lruIndex[digest] = s.lru.PushFront(digest)
		}
		s.evictExcessLocked()
		return
	}
	s.pins[digest] = n - 1
}

func (s *casFixture) MaxBytes() int64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.maxBytes
}

func (s *casFixture) SetMaxBytes(n int64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.maxBytes = n
	s.evictExcessLocked()
}

func (s *casFixture) Bytes() int64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.bytes
}

func (s *casFixture) Resolver() abi.Resolver { return s }

func (s *casFixture) Caps() []abi.Capability { return nil }
