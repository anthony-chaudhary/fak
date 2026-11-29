package radixkv

import "sync"

const (
	DefaultPoolLaneQD  = 32 // latency-sensitive demand/lookahead pool lane queue depth
	DefaultSweepLaneQD = 12 // throughput prefill sweep lane queue depth
)

// IOLaneKind selects between low-latency pool reads and bulk sweep reads.
type IOLaneKind int

const (
	IOLanePool IOLaneKind = iota
	IOLaneSweep
)

// DualQDIOLanes enforces separate bounded queue depths for QD32 pool lanes and
// QD12 sweep lanes so bulk prefill sweeps cannot starve latency-sensitive decode IO.
type DualQDIOLanes struct {
	mu          sync.Mutex
	poolCap     int
	sweepCap    int
	poolActive  int
	sweepActive int
}

// NewDualQDIOLanes creates a dual-lane IO depth controller (defaults to QD32/QD12).
func NewDualQDIOLanes(poolQD, sweepQD int) *DualQDIOLanes {
	if poolQD <= 0 {
		poolQD = DefaultPoolLaneQD
	}
	if sweepQD <= 0 {
		sweepQD = DefaultSweepLaneQD
	}
	return &DualQDIOLanes{
		poolCap:  poolQD,
		sweepCap: sweepQD,
	}
}

// TryAcquire reserves one queue slot on the requested lane.
func (d *DualQDIOLanes) TryAcquire(lane IOLaneKind) bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	if lane == IOLaneSweep {
		if d.sweepActive >= d.sweepCap {
			return false
		}
		d.sweepActive++
		return true
	}
	if d.poolActive >= d.poolCap {
		return false
	}
	d.poolActive++
	return true
}

// Release frees one queue slot on the requested lane.
func (d *DualQDIOLanes) Release(lane IOLaneKind) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if lane == IOLaneSweep {
		if d.sweepActive > 0 {
			d.sweepActive--
		}
		return
	}
	if d.poolActive > 0 {
		d.poolActive--
	}
}

// Active returns (poolActive, sweepActive).
func (d *DualQDIOLanes) Active() (pool, sweep int) {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.poolActive, d.sweepActive
}
