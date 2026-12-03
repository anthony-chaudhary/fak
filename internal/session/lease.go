package session

// lease.go — single-writer InputLease coordinator for multi-surface session attachment (issue #11438).
//
// In multi-surface session environments (terminal, web, RPC clients), multiple surfaces
// may attach concurrently to observe events, but only one surface may hold the input lease
// (the single writer). InputLeaseCoordinator provides thread-safe, lease-based concurrency
// control with automatic expiration fallback, heartbeat renewal, and token verification.

import (
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"sync"
	"time"
)

var (
	// ErrInputLeaseHeld indicates an active, unexpired input lease is already held.
	ErrInputLeaseHeld = errors.New("session: input lease already held")
	// ErrInputLeaseNotFound indicates no active lease exists or the lease has expired.
	ErrInputLeaseNotFound = errors.New("session: input lease not found")
	// ErrInputLeaseExpired indicates the lease has expired.
	ErrInputLeaseExpired = errors.New("session: input lease expired")
	// ErrInputLeaseMismatch indicates the provided lease token does not match the active lease.
	ErrInputLeaseMismatch = errors.New("session: input lease token mismatch")
	// ErrInvalidLeaseTTL indicates the requested lease duration is non-positive.
	ErrInvalidLeaseTTL = errors.New("session: invalid lease ttl")
	// ErrStaleFencingEpoch indicates a caller presented a stale monotonic fencing epoch.
	ErrStaleFencingEpoch = errors.New("session: stale lease fencing epoch")
)

// StaleFencingEpochError reports that a lease holder presented an out-of-date fencing epoch.
type StaleFencingEpochError struct {
	Supplied uint64
	Current  uint64
}

func (e *StaleFencingEpochError) Error() string {
	if e == nil {
		return ErrStaleFencingEpoch.Error()
	}
	return fmt.Sprintf("session: stale lease fencing epoch (supplied=%d, current=%d)", e.Supplied, e.Current)
}

func (e *StaleFencingEpochError) Unwrap() error {
	return ErrStaleFencingEpoch
}

// InputLease represents a single-writer input lease granted to a surface/client.
// Epoch increases strictly monotonically on every new grant so downstream sinks
// and coordinator operations reject stale lease holders deterministically.
type InputLease struct {
	HolderID  string    `json:"holder_id"`
	ExpiresAt time.Time `json:"expires_at"`
	Token     string    `json:"token"`
	Epoch     uint64    `json:"epoch"`
}

// Clone returns a shallow copy of the lease.
func (l *InputLease) Clone() *InputLease {
	if l == nil {
		return nil
	}
	return &InputLease{
		HolderID:  l.HolderID,
		ExpiresAt: l.ExpiresAt,
		Token:     l.Token,
		Epoch:     l.Epoch,
	}
}

// Expired reports whether the lease is expired at time t.
func (l *InputLease) Expired(at time.Time) bool {
	if l == nil {
		return true
	}
	return !at.Before(l.ExpiresAt)
}

// InputLeaseCoordinator coordinates single-writer input lease admission and lifecycle.
// All methods are safe for concurrent access.
type InputLeaseCoordinator struct {
	mu      sync.RWMutex
	current *InputLease
	epoch   uint64
	nowFn   func() time.Time
}

// NewInputLeaseCoordinator constructs an empty InputLeaseCoordinator.
func NewInputLeaseCoordinator() *InputLeaseCoordinator {
	return &InputLeaseCoordinator{}
}

func (c *InputLeaseCoordinator) now() time.Time {
	if c.nowFn != nil {
		return c.nowFn()
	}
	return time.Now()
}

// SetNowFn overrides the time source (useful for deterministic tests).
func (c *InputLeaseCoordinator) SetNowFn(fn func() time.Time) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.nowFn = fn
}

// Epoch returns the highest monotonic fencing epoch minted by this coordinator (0 before any grant).
func (c *InputLeaseCoordinator) Epoch() uint64 {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.epoch
}

// Acquire grants an exclusive input lease to holderID for ttl with a freshly
// incremented monotonic fencing epoch.
// If an active unexpired lease is already held, ErrInputLeaseHeld is returned.
func (c *InputLeaseCoordinator) Acquire(holderID string, ttl time.Duration) (*InputLease, error) {
	if ttl <= 0 {
		return nil, ErrInvalidLeaseTTL
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	now := c.now()
	if c.current != nil && now.Before(c.current.ExpiresAt) {
		return nil, ErrInputLeaseHeld
	}

	return c.mintLocked(holderID, now, ttl)
}

// ForceAcquire preempts any existing lease and grants a new lease to holderID
// with the next monotonic fencing epoch, immediately fencing out the prior holder.
func (c *InputLeaseCoordinator) ForceAcquire(holderID string, ttl time.Duration) (*InputLease, error) {
	if ttl <= 0 {
		return nil, ErrInvalidLeaseTTL
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	return c.mintLocked(holderID, c.now(), ttl)
}

func (c *InputLeaseCoordinator) mintLocked(holderID string, now time.Time, ttl time.Duration) (*InputLease, error) {
	token, err := mintLeaseToken()
	if err != nil {
		return nil, err
	}
	c.epoch++
	lease := &InputLease{
		HolderID:  holderID,
		ExpiresAt: now.Add(ttl),
		Token:     token,
		Epoch:     c.epoch,
	}
	c.current = lease
	return lease.Clone(), nil
}

// Renew extends the active lease for ttl if token matches and the lease has not expired.
func (c *InputLeaseCoordinator) Renew(token string, ttl time.Duration) (*InputLease, error) {
	if ttl <= 0 {
		return nil, ErrInvalidLeaseTTL
	}
	if token == "" {
		return nil, ErrInputLeaseMismatch
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	if c.current == nil {
		return nil, ErrInputLeaseNotFound
	}
	if c.current.Token != token {
		return nil, ErrInputLeaseMismatch
	}
	now := c.now()
	if !now.Before(c.current.ExpiresAt) {
		return nil, ErrInputLeaseExpired
	}

	c.current.ExpiresAt = now.Add(ttl)
	return c.current.Clone(), nil
}

// RenewFenced extends the active lease only when epoch matches the latest monotonic
// fencing epoch, token matches, and the lease has not expired. Stale epochs fail
// with *StaleFencingEpochError.
func (c *InputLeaseCoordinator) RenewFenced(token string, epoch uint64, ttl time.Duration) (*InputLease, error) {
	if ttl <= 0 {
		return nil, ErrInvalidLeaseTTL
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	if err := c.checkFenceLocked(token, epoch, c.now()); err != nil {
		return nil, err
	}
	c.current.ExpiresAt = c.now().Add(ttl)
	return c.current.Clone(), nil
}

// Release relinquishes the active lease if token matches.
func (c *InputLeaseCoordinator) Release(token string) error {
	if token == "" {
		return ErrInputLeaseMismatch
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	if c.current == nil {
		return ErrInputLeaseNotFound
	}
	if c.current.Token != token {
		return ErrInputLeaseMismatch
	}

	c.current = nil
	return nil
}

// ReleaseFenced relinquishes the active lease only if epoch and token match the
// active grant; stale epochs fail with *StaleFencingEpochError.
func (c *InputLeaseCoordinator) ReleaseFenced(token string, epoch uint64) error {
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.epoch > 0 && epoch < c.epoch {
		return &StaleFencingEpochError{Supplied: epoch, Current: c.epoch}
	}
	if epoch == 0 && c.epoch == 0 {
		return ErrInputLeaseNotFound
	}
	if epoch > c.epoch {
		return ErrInputLeaseMismatch
	}
	if c.current == nil {
		return ErrInputLeaseNotFound
	}
	if token == "" || c.current.Token != token {
		return ErrInputLeaseMismatch
	}
	c.current = nil
	return nil
}

// ValidateFence verifies that epoch is not stale relative to the coordinator's
// high-water mark and that (token, epoch) holds the currently unexpired lease.
func (c *InputLeaseCoordinator) ValidateFence(token string, epoch uint64) error {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.checkFenceLocked(token, epoch, c.now())
}

func (c *InputLeaseCoordinator) checkFenceLocked(token string, epoch uint64, now time.Time) error {
	if c.epoch > 0 && epoch < c.epoch {
		return &StaleFencingEpochError{Supplied: epoch, Current: c.epoch}
	}
	if epoch == 0 {
		if c.epoch > 0 {
			return &StaleFencingEpochError{Supplied: 0, Current: c.epoch}
		}
		return ErrInputLeaseNotFound
	}
	if epoch > c.epoch {
		return ErrInputLeaseMismatch
	}
	if c.current == nil {
		return ErrInputLeaseNotFound
	}
	if token == "" || c.current.Token != token {
		return ErrInputLeaseMismatch
	}
	if !now.Before(c.current.ExpiresAt) {
		return ErrInputLeaseExpired
	}
	return nil
}

// FencingGate tracks the highest observed lease fencing epoch at a downstream
// resource or sink so delayed operations from superseded lease holders are
// deterministically rejected even if they slipped past wall-clock expiry.
type FencingGate struct {
	mu        sync.Mutex
	highWater uint64
}

// NewFencingGate constructs a FencingGate initialized at epoch 0.
func NewFencingGate() *FencingGate {
	return &FencingGate{}
}

// HighWater returns the highest fencing epoch admitted so far.
func (g *FencingGate) HighWater() uint64 {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.highWater
}

// Admit accepts operations at or above the current fencing high-water mark (advancing
// highWater when epoch > highWater) and rejects any strictly smaller (or zero) epoch
// with *StaleFencingEpochError.
func (g *FencingGate) Admit(epoch uint64) error {
	g.mu.Lock()
	defer g.mu.Unlock()
	if epoch == 0 || epoch < g.highWater {
		return &StaleFencingEpochError{Supplied: epoch, Current: g.highWater}
	}
	if epoch > g.highWater {
		g.highWater = epoch
	}
	return nil
}

// Verify returns true if token matches the active lease and the lease has not expired.
func (c *InputLeaseCoordinator) Verify(token string) bool {
	if token == "" {
		return false
	}

	c.mu.RLock()
	defer c.mu.RUnlock()

	if c.current == nil {
		return false
	}
	if c.current.Token != token {
		return false
	}
	return c.now().Before(c.current.ExpiresAt)
}

// Current returns a copy of the active lease, or nil if no unexpired lease is held.
func (c *InputLeaseCoordinator) Current() *InputLease {
	c.mu.RLock()
	defer c.mu.RUnlock()

	if c.current == nil || !c.now().Before(c.current.ExpiresAt) {
		return nil
	}
	return c.current.Clone()
}

func mintLeaseToken() (string, error) {
	b := make([]byte, 16)
	if _, err := rand.Read(b); err != nil {
		return "", err
	}
	return hex.EncodeToString(b), nil
}

// InputLease returns the InputLeaseCoordinator for trace, allocating one if not yet present.
func (t *Table) InputLease(trace string) *InputLeaseCoordinator {
	if t == nil {
		return NewInputLeaseCoordinator()
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	t.ensureLocked()
	coord, ok := t.inputLeases[trace]
	if !ok {
		coord = NewInputLeaseCoordinator()
		t.inputLeases[trace] = coord
	}
	return coord
}

// InputLeaseCoordinator returns the InputLeaseCoordinator for trace (alias for InputLease).
func (t *Table) InputLeaseCoordinator(trace string) *InputLeaseCoordinator {
	return t.InputLease(trace)
}

// AcquireInputLease acquires the single-writer input lease for trace.
func (t *Table) AcquireInputLease(trace, holderID string, ttl time.Duration) (*InputLease, error) {
	return t.InputLease(trace).Acquire(holderID, ttl)
}

// RenewInputLease extends the single-writer input lease for trace.
func (t *Table) RenewInputLease(trace, token string, ttl time.Duration) (*InputLease, error) {
	return t.InputLease(trace).Renew(token, ttl)
}

// ReleaseInputLease releases the single-writer input lease for trace.
func (t *Table) ReleaseInputLease(trace, token string) error {
	return t.InputLease(trace).Release(token)
}

// VerifyInputLease reports whether token holds the active input lease for trace.
func (t *Table) VerifyInputLease(trace, token string) bool {
	return t.InputLease(trace).Verify(token)
}

// ValidateInputLeaseFence verifies that (token, epoch) holds the unfenced active lease for trace.
func (t *Table) ValidateInputLeaseFence(trace, token string, epoch uint64) error {
	return t.InputLease(trace).ValidateFence(token, epoch)
}
