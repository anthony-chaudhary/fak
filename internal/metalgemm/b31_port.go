package metalgemm

import (
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
)

// ErrBenchExclusiveBusy is returned immediately when bench-exclusive mode is
// enabled and another client already holds the attachment. Callers must refuse
// rather than queue.
var ErrBenchExclusiveBusy = errors.New("metalgemm: bench-exclusive attachment busy")

// BenchExclusiveConfig configures single-attach bench-exclusive admission.
type BenchExclusiveConfig struct {
	Enabled bool
}

// BenchExclusiveGate enforces single-attach bench-exclusive mode: when enabled,
// at most one client may attach at a time and concurrent attempts are refused
// immediately without queueing.
type BenchExclusiveGate struct {
	enabled bool

	mu           sync.Mutex
	attached     bool
	owner        string
	epoch        uint64
	refusalCount atomic.Int64
	attachCount  atomic.Int64
}

// NewBenchExclusiveGate constructs a BenchExclusiveGate from cfg.
func NewBenchExclusiveGate(cfg BenchExclusiveConfig) *BenchExclusiveGate {
	return &BenchExclusiveGate{enabled: cfg.Enabled}
}

// TryAttach attempts to acquire the single-attach exclusive slot for clientID.
// When bench-exclusive mode is enabled and a slot is already held, it immediately
// returns ErrBenchExclusiveBusy without blocking or queueing.
func (g *BenchExclusiveGate) TryAttach(clientID string) (func(), error) {
	if clientID == "" {
		return nil, fmt.Errorf("metalgemm: bench-exclusive clientID must be non-empty")
	}

	if !g.enabled {
		g.attachCount.Add(1)
		return func() {}, nil
	}

	g.mu.Lock()
	defer g.mu.Unlock()

	if g.attached {
		g.refusalCount.Add(1)
		return nil, fmt.Errorf("%w (active owner=%s)", ErrBenchExclusiveBusy, g.owner)
	}

	g.attached = true
	g.owner = clientID
	g.epoch++
	myEpoch := g.epoch
	g.attachCount.Add(1)

	var once sync.Once
	release := func() {
		once.Do(func() {
			g.mu.Lock()
			defer g.mu.Unlock()
			if g.attached && g.epoch == myEpoch {
				g.attached = false
				g.owner = ""
			}
		})
	}
	return release, nil
}

// IsAttached reports whether a bench-exclusive client is currently attached.
func (g *BenchExclusiveGate) IsAttached() bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.attached
}

// ActiveOwner returns the currently attached clientID, or "" if idle.
func (g *BenchExclusiveGate) ActiveOwner() string {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.owner
}

// RefusalCount returns the total number of immediate refusals due to exclusivity.
func (g *BenchExclusiveGate) RefusalCount() int64 {
	return g.refusalCount.Load()
}

// AttachCount returns the total number of successful attachments.
func (g *BenchExclusiveGate) AttachCount() int64 {
	return g.attachCount.Load()
}
