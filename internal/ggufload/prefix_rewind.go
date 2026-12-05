package ggufload

import "errors"

var ErrNoCheckpoint = errors.New("prefix rewind: no checkpoint to restore")

var ErrCheckpointUnavailable = errors.New("prefix rewind: checkpoint unavailable")

type PrefixRewindable interface {
	Pos() int
	Checkpoint(horizon int) error
	Restore() error
	Reset() error
}

type RingSpan struct {
	Ring int
	Off  int
	N    int
}

func RingSpans(lo, hi, cap int) []RingSpan {
	if cap <= 0 || lo >= hi {
		return nil
	}
	var out []RingSpan
	for p := lo; p < hi; {
		r := p % cap
		n := min(hi-p, cap-r)
		out = append(out, RingSpan{Ring: r, Off: p - lo, N: n})
		p += n
	}
	return out
}

func SavedRingSpan(pos, window, cap, horizon int) (lo, hi int) {
	lo = max(0, pos-window)
	hi = min(pos, pos-cap+horizon)
	return lo, max(lo, hi)
}
