package compute

import (
	"fmt"
	"sync/atomic"
	"time"
)

const (
	// arrivalSpinLoads keeps the common case (peer lands within microseconds in UMA memory)
	// on a pure load loop with no scheduler involvement.
	arrivalSpinLoads = 2000
	// arrivalBackoffFloor and arrivalBackoffCeil bound the sleep between flag polls: short
	// enough to keep a late peer's latency low, long enough that a stalled peer costs no CPU.
	arrivalBackoffFloor = time.Microsecond
	arrivalBackoffCeil  = time.Millisecond
	// defaultArrivalTimeout is the wait budget for one all-reduce when the engine has none set.
	defaultArrivalTimeout = 5 * time.Second
)

// awaitFlagAtLeast reports whether flag reaches want before deadline. It spins briefly,
// then sleeps with exponential backoff so a stalled peer does not pin a core.
func awaitFlagAtLeast(flag *uint32, want uint32, deadline time.Time) bool {
	for i := 0; i < arrivalSpinLoads; i++ {
		if atomic.LoadUint32(flag) >= want {
			return true
		}
	}
	backoff := arrivalBackoffFloor
	for {
		if atomic.LoadUint32(flag) >= want {
			return true
		}
		remaining := time.Until(deadline)
		if remaining <= 0 {
			return false
		}
		if backoff > remaining {
			backoff = remaining
		}
		time.Sleep(backoff)
		if backoff < arrivalBackoffCeil {
			backoff *= 2
			if backoff > arrivalBackoffCeil {
				backoff = arrivalBackoffCeil
			}
		}
	}
}

// postArrivals publishes this rank's arrival for seq. The peer's flag is normally written
// by the peer's RDMA write; peerArrivalPost stands in for that path when a test needs the
// peer to stay silent.
func (e *USB4DualAPUAllReduceEngine) postArrivals(seq uint32) {
	if e.peerArrivalPost != nil {
		e.peerArrivalPost(seq)
	} else {
		atomic.StoreUint32(&e.peerArrivalFlag, seq)
	}
	atomic.StoreUint32(&e.localArrivalFlag, seq)
}

// awaitArrivals waits for both arrival flags under one shared deadline. It returns the
// time spent waiting and whether both flags were reached.
func (e *USB4DualAPUAllReduceEngine) awaitArrivals(seq uint32) (time.Duration, bool) {
	timeout := e.arrivalTimeout
	if timeout <= 0 {
		timeout = defaultArrivalTimeout
	}
	start := time.Now()
	deadline := start.Add(timeout)
	ok := awaitFlagAtLeast(&e.localArrivalFlag, seq, deadline) &&
		awaitFlagAtLeast(&e.peerArrivalFlag, seq, deadline)
	return time.Since(start), ok
}

// arrivalTimeoutError names the wait that gave up and how long it waited, so a stalled
// peer is attributable from the error alone.
func arrivalTimeoutError(op string, seq uint32, waited time.Duration) error {
	return fmt.Errorf("%s: timeout after %v waiting for peer arrival (seq %d)", op, waited, seq)
}
