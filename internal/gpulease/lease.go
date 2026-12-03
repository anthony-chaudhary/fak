// Package gpulease is a machine-wide advisory lease so that only one GPU-heavy
// process loads a model at a time.
//
// Motivation: a -metal modelbench process is heavy on this box — the f32/Q8 model
// on the CPU side (gigabytes) plus the full f16 weight set uploaded to unified
// memory. Two or three of them launched concurrently across separate Claude/fleet
// sessions stack their residency on the SAME unified-memory pool and overrun
// physical RAM, which on 2026-06-18 produced a jetsam-kill cascade and finally a
// kernel watchdog panic. Nothing coordinated those launches.
//
// This lease is that coordination: a GPU-heavy process Acquire()s the lease before
// loading its model and holds it until exit, so concurrent launches QUEUE instead
// of stacking. It is an OS-level flock on a single lockfile, so it works across
// unrelated processes (and is released automatically if the holder dies, since the
// kernel drops the flock when the fd closes).
package gpulease

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/flock"
)

// ErrBusy is returned by Acquire when NoWait is set and the lease is already held.
var ErrBusy = errors.New("gpulease: lease is held by another process")

const (
	// HolderNotBusy indicates the lease is currently free.
	HolderNotBusy = -2
	// HolderUnknownPID indicates an exclusive lock is held but the PID could not be determined.
	HolderUnknownPID = -1
	// HolderSharedReaders indicates that one or more shared inspection readers hold the lease.
	HolderSharedReaders = 0

	// maxNoWaitRetries bounds the number of immediate retries in Acquire with NoWait
	// when a failed lock attempt races with a concurrent release (#12069).
	maxNoWaitRetries = 3
)

// BusyError describes the current lease owner when a no-wait acquisition is
// refused. PID is best-effort metadata read from the lockfile; HolderSharedReaders
// (zero) means the lease is held by shared inspection readers, HolderUnknownPID
// (negative) means an exclusive holder could not be identified, and positive
// values name the exclusive holder process. Unwrap preserves errors.Is(err, ErrBusy)
// for callers that only need the retryable classification.
type BusyError struct {
	Path string
	PID  int
}

func (e *BusyError) Error() string {
	if e == nil {
		return ErrBusy.Error()
	}
	return fmt.Sprintf("gpulease: lease %s is held by %s", e.Path, formatHolderPID(e.PID))
}

// Unwrap keeps BusyError compatible with the original ErrBusy sentinel.
func (e *BusyError) Unwrap() error { return ErrBusy }

// ErrTimeout is returned by Acquire when Timeout elapses before the lease is free.
var ErrTimeout = errors.New("gpulease: timed out waiting for the lease")

// Mode specifies the admission mode for a GPU lease.
type Mode int

const (
	// ModeExclusive requires sole ownership of the machine-wide lease (default).
	ModeExclusive Mode = iota
	// ModeShared permits concurrent inspection while excluding GPU-heavy callers.
	ModeShared
)

func (m Mode) String() string {
	switch m {
	case ModeShared:
		return "shared"
	default:
		return "exclusive"
	}
}

// Reservation records the byte-level memory and storage reservations carried
// by a GPU lease so concurrent local launches can account for co-tenant usage.
type Reservation struct {
	VRAMBytes    int64 `json:"vram_bytes,omitempty"`
	HostRAMBytes int64 `json:"host_ram_bytes,omitempty"`
	NVMeBytes    int64 `json:"nvme_bytes,omitempty"`
}

// Add returns the sum of r and other, clamping negative values to zero.
func (r Reservation) Add(other Reservation) Reservation {
	return Reservation{
		VRAMBytes:    max(r.VRAMBytes, 0) + max(other.VRAMBytes, 0),
		HostRAMBytes: max(r.HostRAMBytes, 0) + max(other.HostRAMBytes, 0),
		NVMeBytes:    max(r.NVMeBytes, 0) + max(other.NVMeBytes, 0),
	}
}

// IsZero reports whether all reservation fields are zero.
func (r Reservation) IsZero() bool {
	return r.VRAMBytes <= 0 && r.HostRAMBytes <= 0 && r.NVMeBytes <= 0
}

// Lease is a held machine-wide GPU lease. Release frees it; the OS also drops the
// underlying flock if the process exits without calling Release.
type Lease struct {
	f      *os.File
	path   string
	shared bool
	// DeviceBytes and HostBytes optionally record the device and host memory
	// reservations (in bytes) associated with this lease. Zero means unspecified.
	DeviceBytes int64
	HostBytes   int64
	// VRAMBytes, HostRAMBytes, and NVMeBytes record the byte-carrying
	// reservations associated with this lease. Zero means unspecified.
	VRAMBytes    int64
	HostRAMBytes int64
	NVMeBytes    int64
}

// ReservedBytes returns the normalized byte reservations carried by this lease.
// Legacy DeviceBytes and HostBytes fields are honored when VRAMBytes or
// HostRAMBytes are zero.
func (l *Lease) ReservedBytes() Reservation {
	if l == nil {
		return Reservation{}
	}
	vram := max(l.VRAMBytes, 0)
	if vram == 0 && l.DeviceBytes > 0 {
		vram = l.DeviceBytes
	}
	hostRAM := max(l.HostRAMBytes, 0)
	if hostRAM == 0 && l.HostBytes > 0 {
		hostRAM = l.HostBytes
	}
	return Reservation{
		VRAMBytes:    vram,
		HostRAMBytes: hostRAM,
		NVMeBytes:    max(l.NVMeBytes, 0),
	}
}

// Mode returns the lease admission mode (ModeExclusive or ModeShared).
func (l *Lease) Mode() Mode {
	if l == nil || !l.shared {
		return ModeExclusive
	}
	return ModeShared
}

// Shared reports whether the lease is held in shared inspection mode.
func (l *Lease) Shared() bool {
	if l == nil {
		return false
	}
	return l.shared
}

// Options configures Acquire and AcquireShared.
type Options struct {
	// Mode specifies exclusive or shared admission. If ModeShared is specified,
	// shared admission is used. Defaults to ModeExclusive.
	Mode Mode
	// Shared permits concurrent inspections while excluding GPU-heavy callers.
	// False preserves exclusive admission. True is equivalent to Mode: ModeShared.
	// Every participant must use the same lockfile on the hardware host; this is
	// not a distributed network lease.
	Shared bool
	// Path is the lockfile. Empty means $FAK_GPU_LEASE, else <tmp>/fak-gpu.lease.
	Path string
	// NoWait makes Acquire fail with ErrBusy immediately instead of waiting.
	NoWait bool
	// Timeout bounds the wait (ignored when NoWait). Zero waits indefinitely.
	Timeout time.Duration
	// DeviceBytes optionally records the device memory reservation (in bytes)
	// associated with this lease. Zero means unspecified.
	DeviceBytes int64
	// HostBytes optionally records the host memory reservation (in bytes)
	// associated with this lease. Zero means unspecified.
	HostBytes int64
	// VRAMBytes optionally records the device VRAM reservation (in bytes)
	// associated with this lease. Zero means unspecified; falls back to DeviceBytes.
	VRAMBytes int64
	// HostRAMBytes optionally records the host RAM reservation (in bytes)
	// associated with this lease. Zero means unspecified; falls back to HostBytes.
	HostRAMBytes int64
	// NVMeBytes optionally records the NVMe/disk reservation (in bytes)
	// associated with this lease. Zero means unspecified.
	NVMeBytes int64
	// Logf receives a one-line notice the first time Acquire has to wait, so a
	// queued process is never silent. Nil logs to stderr.
	Logf func(format string, args ...any)
	// pollEvery overrides the busy-poll interval (tests only; 0 => 500ms).
	pollEvery time.Duration
	// onNoWaitRetry is invoked on each NoWait retry (tests only).
	onNoWaitRetry func(retry int)
	// beforeProbe is invoked right before busyHolderPID is called in NoWait mode (tests only).
	beforeProbe func()
}

// DefaultPath is the lease lockfile path Acquire uses when Options.Path is empty.
func DefaultPath() string {
	if p := os.Getenv("FAK_GPU_LEASE"); p != "" {
		return p
	}
	return filepath.Join(os.TempDir(), "fak-gpu.lease")
}

// AcquireShared takes the machine-wide GPU lease in shared inspection mode.
// By default it blocks until the lease is free of exclusive holders, allowing
// concurrent readers to share the lock while excluding GPU-heavy workloads.
// With Options.NoWait it returns ErrBusy immediately when an exclusive holder
// owns the lease.
func AcquireShared(opts Options) (*Lease, error) {
	opts.Mode = ModeShared
	opts.Shared = true
	return Acquire(opts)
}

// Acquire takes the machine-wide GPU lease. By default it blocks until the lease is
// free, logging one waiting notice (with the holder's pid) the first time it has to
// wait. With Options.NoWait it returns ErrBusy immediately when the lease is held.
// The caller holds the lease until Release (or process exit).
func Acquire(opts Options) (*Lease, error) {
	path := opts.Path
	if path == "" {
		path = DefaultPath()
	}
	logf := opts.Logf
	if logf == nil {
		logf = func(format string, args ...any) { fmt.Fprintf(os.Stderr, format+"\n", args...) }
	}
	poll := opts.pollEvery
	if poll <= 0 {
		poll = 500 * time.Millisecond
	}

	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return nil, fmt.Errorf("gpulease: open %s: %w", path, err)
	}

	deadline := time.Time{}
	if opts.Timeout > 0 {
		deadline = time.Now().Add(opts.Timeout)
	}
	waited := false
	isShared := opts.Shared || opts.Mode == ModeShared
	lock := flock.TryLock
	if isShared {
		lock = flock.TryLockShared
	}
	noWaitRetries := 0
	for {
		err := lock(f)
		if err == nil {
			vram := max(opts.VRAMBytes, 0)
			device := max(opts.DeviceBytes, 0)
			if vram == 0 && device > 0 {
				vram = device
			}
			if device == 0 && vram > 0 {
				device = vram
			}
			hostRAM := max(opts.HostRAMBytes, 0)
			host := max(opts.HostBytes, 0)
			if hostRAM == 0 && host > 0 {
				hostRAM = host
			}
			if host == 0 && hostRAM > 0 {
				host = hostRAM
			}
			nvme := max(opts.NVMeBytes, 0)
			res := Reservation{
				VRAMBytes:    vram,
				HostRAMBytes: hostRAM,
				NVMeBytes:    nvme,
			}

			// Record our pid so a future waiter can name the holder (best-effort).
			// Write-THEN-truncate (not truncate-then-write): a concurrent waiter's
			// holderPID read must never catch a zero-length window between the two.
			// Readers cannot name one owner or race writes to shared metadata.
			if !isShared {
				rec := []byte(strconv.Itoa(os.Getpid()) + "\n")
				if _, werr := f.WriteAt(rec, 0); werr == nil {
					_ = f.Truncate(int64(len(rec)))
				}
				// Record the bounded progress witness and byte reservation beside the
				// lockfile so a refused or co-tenant peer can inspect holder identity
				// and reserved capacity (#13131). Best-effort metadata only: the flock
				// above is the lease, and a failed write just fails a later probe closed.
				writeHolderMetaWithReservation(path, os.Getpid(), time.Now(), res)
			}
			return &Lease{
				f:            f,
				path:         path,
				shared:       isShared,
				DeviceBytes:  device,
				HostBytes:    host,
				VRAMBytes:    vram,
				HostRAMBytes: hostRAM,
				NVMeBytes:    nvme,
			}, nil
		}
		if !errors.Is(err, flock.ErrLockBusy) {
			f.Close()
			return nil, fmt.Errorf("gpulease: lock %s: %w", path, err)
		}
		if opts.NoWait {
			if opts.beforeProbe != nil {
				opts.beforeProbe()
			}
			pid, busy := busyHolderPID(f)
			if !busy && noWaitRetries < maxNoWaitRetries {
				noWaitRetries++
				if opts.onNoWaitRetry != nil {
					opts.onNoWaitRetry(noWaitRetries)
				}
				if noWaitRetries > 1 {
					time.Sleep(time.Duration(noWaitRetries-1) * time.Millisecond)
				}
				continue
			}
			f.Close()
			if !busy && pid == HolderNotBusy {
				pid = HolderUnknownPID
			}
			return nil, &BusyError{Path: path, PID: pid}
		}
		if !waited {
			pid, busy := busyHolderPID(f)
			if !busy {
				continue
			}
			waited = true
			logf("gpulease: GPU busy (held by %s); waiting for %s", formatHolderPID(pid), path)
		}
		// Sleep until the next poll, but never past the deadline (otherwise a Timeout
		// shorter than poll would overshoot by most of a poll interval).
		sleep := poll
		if !deadline.IsZero() {
			rem := time.Until(deadline)
			if rem <= 0 {
				f.Close()
				return nil, ErrTimeout
			}
			if rem < sleep {
				sleep = rem
			}
		}
		time.Sleep(sleep)
	}
}

// busyHolderPID probes the lock status after a failed lock attempt. It returns
// the holder PID (or HolderSharedReaders if shared readers hold the lock) and
// whether the lock is currently busy. If the lock was released during the
// probe, busy returns false so callers can retry rather than falsely reporting
// contention.
func busyHolderPID(f *os.File) (int, bool) {
	// 1. Check if the lock is completely free.
	if err := flock.TryLock(f); err == nil {
		_ = flock.Unlock(f)
		return HolderNotBusy, false
	}

	// 2. The lock is held. Check if it's held by shared readers.
	if err := flock.TryLockShared(f); err == nil {
		_ = flock.Unlock(f)
		// TryLock failed earlier, but TryLockShared succeeded.
		// Double-check whether an exclusive lock was released right before
		// TryLockShared ran.
		if err := flock.TryLock(f); err == nil {
			_ = flock.Unlock(f)
			return HolderNotBusy, false
		}
		return HolderSharedReaders, true
	}

	// 3. Both exclusive and shared locks failed; an exclusive holder owns the lock.
	return readHolderPID(f), true
}

// Release frees the lease. Safe to call once; subsequent calls are no-ops.
func (l *Lease) Release() {
	if l == nil || l.f == nil {
		return
	}
	if !l.shared {
		// Clear exclusive-owner metadata before readers can enter. Never truncate
		// the file: on Windows that can overlap the mandatory lock byte.
		_, _ = l.f.WriteAt([]byte("0\n"), 0)
		// Drop the progress-witness sidecar with the lock so the next acquirer's
		// probe never reads a stale holder identity (#13131).
		clearHolderMeta(l.path)
	}
	_ = flock.Unlock(l.f)
	_ = l.f.Close()
	l.f = nil
}

// holderPID reads the pid the current holder wrote into the lockfile, or "?" if it
// is empty/unreadable. Purely informational for the waiting notice.
func holderPID(f *os.File) string {
	return formatHolderPID(readHolderPID(f))
}

func readHolderPID(f *os.File) int {
	buf := make([]byte, 16)
	n, _ := f.ReadAt(buf, 0)
	s := string(buf[:n])
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		s = s[:i] // first line only — ignore any stale trailing bytes
	}
	if s = strings.TrimSpace(s); s == "" {
		return HolderUnknownPID
	}
	pid, err := strconv.Atoi(s)
	if err != nil || pid <= 0 {
		return HolderUnknownPID
	}
	return pid
}

// FormatHolderPID renders a holder pid for operator-facing wording, using the
// same shared-readers / unknown conventions as BusyError. Exported so a refusal
// or doctor surface can name the holder consistently with the lease itself.
func FormatHolderPID(pid int) string { return formatHolderPID(pid) }

func formatHolderPID(pid int) string {
	switch {
	case pid == HolderSharedReaders:
		return "shared inspection holders"
	case pid < 0:
		return "pid ?"
	default:
		return "pid " + strconv.Itoa(pid)
	}
}

// AggregateReservedBytes sums the byte reservations across all non-nil leases
// so concurrent local launches can subtract real co-tenant reservations.
func AggregateReservedBytes(leases ...*Lease) Reservation {
	var total Reservation
	for _, l := range leases {
		if l == nil {
			continue
		}
		total = total.Add(l.ReservedBytes())
	}
	return total
}

// ParseReservation decodes persisted lock or holder metadata into a Reservation.
// Empty inputs, bare PID lockfiles, legacy key=value sidecars, and legacy JSON
// records without reservation fields all return a zero Reservation and nil error.
func ParseReservation(data []byte) (Reservation, error) {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return Reservation{}, nil
	}
	var rec struct {
		VRAMBytes    int64 `json:"vram_bytes"`
		HostRAMBytes int64 `json:"host_ram_bytes"`
		NVMeBytes    int64 `json:"nvme_bytes"`
		DeviceBytes  int64 `json:"device_bytes"`
		HostBytes    int64 `json:"host_bytes"`
	}
	if err := json.Unmarshal(trimmed, &rec); err != nil {
		return Reservation{}, err
	}
	vram := max(rec.VRAMBytes, 0)
	if vram == 0 && rec.DeviceBytes > 0 {
		vram = rec.DeviceBytes
	}
	hostRAM := max(rec.HostRAMBytes, 0)
	if hostRAM == 0 && rec.HostBytes > 0 {
		hostRAM = rec.HostBytes
	}
	return Reservation{
		VRAMBytes:    vram,
		HostRAMBytes: hostRAM,
		NVMeBytes:    max(rec.NVMeBytes, 0),
	}, nil
}

// ReadReservation reads the persisted byte reservation for the lockfile at path.
// It checks the holder metadata sidecar first and falls back to path itself.
// Missing files return a zero Reservation and nil error.
func ReadReservation(path string) (Reservation, error) {
	if path == "" {
		path = DefaultPath()
	}
	if data, err := os.ReadFile(HolderMetaPath(path)); err == nil {
		return ParseReservation(data)
	} else if !errors.Is(err, os.ErrNotExist) {
		return Reservation{}, err
	}
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return Reservation{}, nil
		}
		return Reservation{}, err
	}
	return ParseReservation(data)
}

// AggregateReservedBytesFromPaths sums the persisted byte reservations across
// the given lockfile paths.
func AggregateReservedBytesFromPaths(paths ...string) (Reservation, error) {
	var total Reservation
	for _, p := range paths {
		res, err := ReadReservation(p)
		if err != nil {
			return Reservation{}, err
		}
		total = total.Add(res)
	}
	return total, nil
}
