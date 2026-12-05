package ggufload

import (
	"errors"
	"reflect"
	"testing"
)

type testHybridLoopRewindSession struct {
	pos     int
	window  int
	cap     int
	ckValid bool
	ckPos   int
	ckLo    int
	ckHi    int
	horizon int
	ring    []int
	saved   []int
	avail   bool
}

func (s *testHybridLoopRewindSession) Pos() int { return s.pos }

func (s *testHybridLoopRewindSession) Advance(tokens []int) {
	for _, tok := range tokens {
		s.ring[s.pos%s.cap] = tok
		s.pos++
	}
}

func (s *testHybridLoopRewindSession) Checkpoint(horizon int) error {
	if !s.avail {
		return ErrCheckpointUnavailable
	}
	lo, hi := SavedRingSpan(s.pos, s.window, s.cap, horizon)
	s.ckValid = true
	s.ckPos = s.pos
	s.ckLo = lo
	s.ckHi = hi
	s.horizon = horizon
	s.saved = make([]int, hi-lo)
	for _, sp := range RingSpans(lo, hi, s.cap) {
		copy(s.saved[sp.Off:sp.Off+sp.N], s.ring[sp.Ring:sp.Ring+sp.N])
	}
	return nil
}

func (s *testHybridLoopRewindSession) Restore() error {
	if !s.ckValid || s.pos-s.ckPos > s.horizon {
		return ErrNoCheckpoint
	}
	for _, sp := range RingSpans(s.ckLo, s.ckHi, s.cap) {
		copy(s.ring[sp.Ring:sp.Ring+sp.N], s.saved[sp.Off:sp.Off+sp.N])
	}
	s.pos = s.ckPos
	return nil
}

func (s *testHybridLoopRewindSession) Reset() error {
	s.pos = 0
	s.ckValid = false
	s.saved = nil
	clear(s.ring)
	return nil
}

type testGQASlidingRewindSession struct {
	pos     int
	ckValid bool
	ckPos   int
	kv      []int
	ckKV    []int
}

func (s *testGQASlidingRewindSession) Pos() int { return s.pos }

func (s *testGQASlidingRewindSession) Advance(tokens []int) {
	s.kv = append(s.kv, tokens...)
	s.pos += len(tokens)
}

func (s *testGQASlidingRewindSession) Checkpoint(int) error {
	s.ckValid = true
	s.ckPos = s.pos
	s.ckKV = append([]int(nil), s.kv...)
	return nil
}

func (s *testGQASlidingRewindSession) Restore() error {
	if !s.ckValid {
		return ErrNoCheckpoint
	}
	s.pos = s.ckPos
	s.kv = append([]int(nil), s.ckKV...)
	return nil
}

func (s *testGQASlidingRewindSession) Reset() error {
	s.pos = 0
	s.ckValid = false
	s.kv = nil
	s.ckKV = nil
	return nil
}

func TestPrefixRewindableMultiModelFamilies(t *testing.T) {
	models := []struct {
		name    string
		session PrefixRewindable
		advance func([]int)
	}{
		{
			name: "inkling2-hybrid-ring",
			session: func() *testHybridLoopRewindSession {
				return &testHybridLoopRewindSession{
					window: 4,
					cap:    6,
					ring:   make([]int, 6),
					avail:  true,
				}
			}(),
		},
		{
			name:    "qwen38-gqa-sliding",
			session: &testGQASlidingRewindSession{},
		},
	}
	models[0].advance = models[0].session.(*testHybridLoopRewindSession).Advance
	models[1].advance = models[1].session.(*testGQASlidingRewindSession).Advance

	for _, m := range models {
		t.Run(m.name, func(t *testing.T) {
			if err := m.session.Restore(); !errors.Is(err, ErrNoCheckpoint) {
				t.Fatalf("Restore before checkpoint = %v, want ErrNoCheckpoint", err)
			}
			m.advance([]int{10, 11, 12, 13, 14})
			if m.session.Pos() != 5 {
				t.Fatalf("Pos = %d, want 5", m.session.Pos())
			}
			if err := m.session.Checkpoint(4); err != nil {
				t.Fatalf("Checkpoint(4): %v", err)
			}
			m.advance([]int{20, 21, 22})
			if m.session.Pos() != 8 {
				t.Fatalf("Pos after advance = %d, want 8", m.session.Pos())
			}
			if err := m.session.Restore(); err != nil {
				t.Fatalf("Restore: %v", err)
			}
			if m.session.Pos() != 5 {
				t.Fatalf("Pos after Restore = %d, want 5", m.session.Pos())
			}
			if err := m.session.Reset(); err != nil {
				t.Fatalf("Reset: %v", err)
			}
			if m.session.Pos() != 0 {
				t.Fatalf("Pos after Reset = %d, want 0", m.session.Pos())
			}
			if err := m.session.Restore(); !errors.Is(err, ErrNoCheckpoint) {
				t.Fatalf("Restore after Reset = %v, want ErrNoCheckpoint", err)
			}
		})
	}
}

func TestPrefixRewindRingSpansAndSavedRange(t *testing.T) {
	got := RingSpans(4, 10, 6)
	want := []RingSpan{
		{Ring: 4, Off: 0, N: 2},
		{Ring: 0, Off: 2, N: 4},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("RingSpans(4, 10, 6) = %+v, want %+v", got, want)
	}
	lo, hi := SavedRingSpan(10, 4, 6, 4)
	if lo != 6 || hi != 8 {
		t.Fatalf("SavedRingSpan(10, 4, 6, 4) = [%d,%d), want [6,8)", lo, hi)
	}
	if !errors.Is(ErrInkling2NoCheckpoint, ErrNoCheckpoint) {
		t.Fatalf("ErrInkling2NoCheckpoint does not match ErrNoCheckpoint")
	}
	if !errors.Is(ErrInkling2CheckpointUnavailable, ErrCheckpointUnavailable) {
		t.Fatalf("ErrInkling2CheckpointUnavailable does not match ErrCheckpointUnavailable")
	}
}
