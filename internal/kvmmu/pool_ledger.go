package kvmmu

import (
	"errors"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type PoolRowClass string

const (
	RowDevice PoolRowClass = "device"
	RowHost   PoolRowClass = "host"
)

type PoolCapacity struct {
	DeviceBytes int64
	HostBytes   int64
}

func (c PoolCapacity) bytes(class PoolRowClass) int64 {
	switch class {
	case RowDevice:
		if c.DeviceBytes < 0 {
			return 0
		}
		return c.DeviceBytes
	case RowHost:
		if c.HostBytes < 0 {
			return 0
		}
		return c.HostBytes
	default:
		return 0
	}
}

var (
	ErrEmptyOwner       = errors.New("kvmmu: pool charge requires a non-empty owner")
	ErrUnknownRowClass  = errors.New("kvmmu: unknown pool row class")
	ErrNonPositiveBytes = errors.New("kvmmu: pool charge bytes must be positive")
	ErrDuplicateOwner   = errors.New("kvmmu: owner already charged to the pool ledger")
)

type PhysicalPoolLedger struct {
	mu       sync.Mutex
	capacity PoolCapacity
	rows     map[PoolRowClass]int64
	charges  map[string]poolCharge
}

type poolCharge struct {
	class PoolRowClass
	bytes int64
}

func NewPhysicalPoolLedger(capacity PoolCapacity) *PhysicalPoolLedger {
	return &PhysicalPoolLedger{
		capacity: capacity,
		rows:     map[PoolRowClass]int64{RowDevice: 0, RowHost: 0},
		charges:  map[string]poolCharge{},
	}
}

func (l *PhysicalPoolLedger) Capacity() PoolCapacity {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.capacity
}

func (l *PhysicalPoolLedger) Charge(owner string, class PoolRowClass, bytes int64) error {
	if owner == "" {
		return ErrEmptyOwner
	}
	if bytes <= 0 {
		return ErrNonPositiveBytes
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if _, known := l.rows[class]; !known {
		return ErrUnknownRowClass
	}
	if _, dup := l.charges[owner]; dup {
		return ErrDuplicateOwner
	}
	ceiling := l.capacity.bytes(class)
	used := l.rows[class]
	if bytes > ceiling-used {
		return &compute.FitError{
			Verdict: compute.FitTooBig,
			Want:    used + bytes,
			Avail:   ceiling,
			Scope:   scopeOfRow(class),
		}
	}
	l.rows[class] = used + bytes
	l.charges[owner] = poolCharge{class: class, bytes: bytes}
	return nil
}

func (l *PhysicalPoolLedger) Release(owner string) (int64, bool) {
	l.mu.Lock()
	defer l.mu.Unlock()
	ch, ok := l.charges[owner]
	if !ok {
		return 0, false
	}
	delete(l.charges, owner)
	l.rows[ch.class] -= ch.bytes
	return ch.bytes, true
}

func (l *PhysicalPoolLedger) RowUsed(class PoolRowClass) int64 {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.rows[class]
}

func (l *PhysicalPoolLedger) RowFree(class PoolRowClass) int64 {
	l.mu.Lock()
	defer l.mu.Unlock()
	free := l.capacity.bytes(class) - l.rows[class]
	if free < 0 {
		return 0
	}
	return free
}

func (l *PhysicalPoolLedger) TotalCharged() int64 {
	l.mu.Lock()
	defer l.mu.Unlock()
	var total int64
	for _, used := range l.rows {
		total += used
	}
	return total
}

func (l *PhysicalPoolLedger) Admit(plan compute.MemoryPlan) error {
	l.mu.Lock()
	defer l.mu.Unlock()
	for _, check := range []struct {
		class PoolRowClass
		want  int64
	}{
		{RowDevice, plan.DeviceTotal()},
		{RowHost, plan.HostTotal()},
	} {
		if check.want <= 0 {
			continue
		}
		ceiling := l.capacity.bytes(check.class)
		used := l.rows[check.class]
		if check.want > ceiling-used {
			return &compute.FitError{
				Verdict: compute.FitTooBig,
				Want:    used + check.want,
				Avail:   ceiling,
				Demands: plan,
				Scope:   scopeOfRow(check.class),
			}
		}
	}
	return nil
}

func scopeOfRow(class PoolRowClass) compute.MemoryScope {
	if class == RowHost {
		return compute.MemoryScopeHost
	}
	return compute.MemoryScopeDevice
}
