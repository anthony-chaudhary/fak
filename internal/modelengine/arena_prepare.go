package modelengine

import (
	"errors"
	"fmt"
	"sync"
)

var (
	// ErrArenaAlreadyPrepared is returned if Prepare is called after sealing.
	ErrArenaAlreadyPrepared = errors.New("modelengine: arena already prepared")
	// ErrArenaNotPrepared is returned when timed execution runs before Prepare.
	ErrArenaNotPrepared = errors.New("modelengine: arena not prepared")
	// ErrDynamicAllocBanned is returned when a timed kernel requests a
	// workspace that was not pre-allocated or exceeds its prepared capacity.
	ErrDynamicAllocBanned = errors.New("modelengine: dynamic allocation banned in timed kernel")
)

// WorkspaceSpec declares a named workspace buffer and its byte capacity to be
// pre-allocated during the untimed Prepare phase.
type WorkspaceSpec struct {
	Name      string
	SizeBytes int
}

type preparedSlot struct {
	buf []byte
	cap int
}

// ArenaWorkspace pre-allocates all kernel scratch workspaces in an untimed
// Prepare phase and forbids dynamic allocation during timed kernel execution.
type ArenaWorkspace struct {
	mu       sync.Mutex
	prepared bool
	slots    map[string]preparedSlot
}

// NewArenaWorkspace creates an unsealed ArenaWorkspace.
func NewArenaWorkspace() *ArenaWorkspace {
	return &ArenaWorkspace{
		slots: make(map[string]preparedSlot),
	}
}

// Prepare pre-allocates every declared workspace in the untimed setup phase and
// seals the arena so timed kernels cannot trigger dynamic allocations.
func (a *ArenaWorkspace) Prepare(specs []WorkspaceSpec) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.prepared {
		return ErrArenaAlreadyPrepared
	}
	for _, sp := range specs {
		if sp.Name == "" || sp.SizeBytes < 0 {
			return fmt.Errorf("modelengine: invalid workspace spec %q (%d bytes)", sp.Name, sp.SizeBytes)
		}
		a.slots[sp.Name] = preparedSlot{
			buf: make([]byte, sp.SizeBytes),
			cap: sp.SizeBytes,
		}
	}
	a.prepared = true
	return nil
}

// Acquire returns a pre-allocated slice of sizeBytes for name without
// allocating. Returns ErrArenaNotPrepared if Prepare has not run, or
// ErrDynamicAllocBanned if name was not prepared or sizeBytes exceeds capacity.
func (a *ArenaWorkspace) Acquire(name string, sizeBytes int) ([]byte, error) {
	if !a.prepared {
		return nil, ErrArenaNotPrepared
	}
	if sizeBytes < 0 {
		return nil, ErrDynamicAllocBanned
	}
	slot, ok := a.slots[name]
	if !ok || sizeBytes > slot.cap {
		return nil, fmt.Errorf("%w: workspace %q need=%d prepared=%d", ErrDynamicAllocBanned, name, sizeBytes, slot.cap)
	}
	return slot.buf[:sizeBytes], nil
}

// Prepared reports whether Prepare has completed and sealed the arena.
func (a *ArenaWorkspace) Prepared() bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.prepared
}

// RunTimedKernel executes fn against a prepared ArenaWorkspace, ensuring the
// arena is sealed before entry and avoiding closure/method-value allocations.
func (a *ArenaWorkspace) RunTimedKernel(fn func(*ArenaWorkspace) error) error {
	if !a.Prepared() {
		return ErrArenaNotPrepared
	}
	return fn(a)
}
