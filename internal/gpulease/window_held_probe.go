package gpulease

import (
	"errors"
	"fmt"
	"os"

	"github.com/anthony-chaudhary/fak/internal/flock"
)

// ErrWindowNotHeld is returned by AssertEnclosingWindowHeld when no exclusive
// enclosing GPU window lease is currently held.
var ErrWindowNotHeld = errors.New("gpulease: enclosing GPU window is not held")

// ErrTTMPrecondition is returned by CheckTTMPrecondition when the current TTM
// pages_limit ceiling is below the required memory threshold.
var ErrTTMPrecondition = errors.New("gpulease: TTM pages_limit precondition not met")

// WindowProbeResult describes the observed lock state of a GPU lease without
// acquiring or retaining the lock.
type WindowProbeResult struct {
	Path      string
	Held      bool
	HolderPID int
}

// ProbeWindowHeld checks whether an exclusive GPU lease is currently held at
// path (or DefaultPath() when path is empty). It never acquires or retains the
// lease for the caller.
func ProbeWindowHeld(path string) (WindowProbeResult, error) {
	if path == "" {
		path = DefaultPath()
	}
	res := WindowProbeResult{
		Path:      path,
		HolderPID: HolderNotBusy,
	}

	f, err := os.OpenFile(path, os.O_RDWR, 0o600)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return res, nil
		}
		return res, fmt.Errorf("gpulease: probe %s: %w", path, err)
	}
	defer f.Close()

	pid, busy := busyHolderPID(f)
	if !busy || pid == HolderSharedReaders {
		res.HolderPID = pid
		return res, nil
	}
	res.Held = true
	res.HolderPID = pid
	return res, nil
}

// AssertEnclosingWindowHeld verifies that an enclosing exclusive GPU window
// lease is already held by another holder, and never takes the lease itself.
func AssertEnclosingWindowHeld(path string) (WindowProbeResult, error) {
	res, err := ProbeWindowHeld(path)
	if err != nil {
		return res, err
	}
	if !res.Held {
		return res, fmt.Errorf("%w (%s: %s)", ErrWindowNotHeld, res.Path, formatHolderPID(res.HolderPID))
	}
	return res, nil
}

// TTMPrecondition specifies the minimum TTM pages_limit threshold required
// before admitting a resident GPU workload.
type TTMPrecondition struct {
	CurrentPagesLimit   uint64
	PageSizeBytes       uint64
	TotalSystemRAMBytes uint64
	MinRequiredBytes    uint64
	MinFractionOfRAM    float64
}

// CheckTTMPrecondition verifies that CurrentPagesLimit * PageSizeBytes meets
// both MinRequiredBytes and MinFractionOfRAM * TotalSystemRAMBytes.
func CheckTTMPrecondition(p TTMPrecondition) error {
	if p.PageSizeBytes == 0 {
		return fmt.Errorf("%w: page size must be > 0", ErrTTMPrecondition)
	}
	currentBytes := p.CurrentPagesLimit * p.PageSizeBytes
	required := p.MinRequiredBytes
	if p.MinFractionOfRAM > 0 && p.TotalSystemRAMBytes > 0 {
		fracBytes := uint64(float64(p.TotalSystemRAMBytes) * p.MinFractionOfRAM)
		if fracBytes > required {
			required = fracBytes
		}
	}
	if currentBytes < required {
		return fmt.Errorf("%w: current=%d bytes < required=%d bytes", ErrTTMPrecondition, currentBytes, required)
	}
	return nil
}

// AssertWindowAndTTM verifies both the held enclosing GPU window and the TTM
// pages_limit precondition without taking a lease.
func AssertWindowAndTTM(lockPath string, ttm TTMPrecondition) (WindowProbeResult, error) {
	res, err := AssertEnclosingWindowHeld(lockPath)
	if err != nil {
		return res, err
	}
	if err := CheckTTMPrecondition(ttm); err != nil {
		return res, err
	}
	return res, nil
}

// ensure flock import is used if needed for future probe extensions; busyHolderPID uses flock.
var _ = flock.ErrLockBusy
