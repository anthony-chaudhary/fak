package policy

import (
	"errors"
	"net"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
)

// DefaultPortExhaustionRemediationHint is surfaced once per run when local
// ephemeral port exhaustion (EADDRNOTAVAIL) is detected.
const DefaultPortExhaustionRemediationHint = "local ephemeral port exhaustion (EADDRNOTAVAIL): enable HTTP keep-alive connection pooling, reduce client concurrency, or widen net.ipv4.ip_local_port_range / enable tcp_tw_reuse"

// ErrResponseBodyIncomplete is returned when an HTTP response body terminates
// before reaching EOF.
var ErrResponseBodyIncomplete = errors.New("policy: HTTP response body did not reach EOF")

// IsLocalPortExhaustion reports whether err (or any wrapped error in its chain)
// represents local ephemeral port exhaustion (EADDRNOTAVAIL).
func IsLocalPortExhaustion(err error) bool {
	if err == nil {
		return false
	}
	var sysErr *os.SyscallError
	if errors.As(err, &sysErr) && errors.Is(sysErr.Err, syscall.EADDRNOTAVAIL) {
		return true
	}
	var opErr *net.OpError
	if errors.As(err, &opErr) && errors.Is(opErr.Err, syscall.EADDRNOTAVAIL) {
		return true
	}
	if errors.Is(err, syscall.EADDRNOTAVAIL) {
		return true
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "eaddrnotavail") ||
		strings.Contains(msg, "cannot assign requested address") ||
		strings.Contains(msg, "address not available")
}

// PortExhaustionGuard detects EADDRNOTAVAIL errors and emits a remediation hint
// at most once per run while counting total exhaustion occurrences.
type PortExhaustionGuard struct {
	once  sync.Once
	count atomic.Int64
	hint  string
}

// NewPortExhaustionGuard creates a per-run PortExhaustionGuard with an optional
// custom remediation hint (defaults to DefaultPortExhaustionRemediationHint).
func NewPortExhaustionGuard(hint string) *PortExhaustionGuard {
	if hint == "" {
		hint = DefaultPortExhaustionRemediationHint
	}
	return &PortExhaustionGuard{hint: hint}
}

// Observe inspects err. If it indicates local port exhaustion, Observe returns
// detected=true and, on the first occurrence in the run, the remediation hint;
// subsequent occurrences return detected=true and hint="".
func (g *PortExhaustionGuard) Observe(err error) (detected bool, hint string) {
	if g == nil || !IsLocalPortExhaustion(err) {
		return false, ""
	}
	g.count.Add(1)
	g.once.Do(func() {
		hint = g.hint
	})
	return true, hint
}

// Count returns the total number of port-exhaustion errors observed in this run.
func (g *PortExhaustionGuard) Count() int64 {
	if g == nil {
		return 0
	}
	return g.count.Load()
}

// CheckResponseBodyEOF verifies that an HTTP response body reached EOF and
// returns ErrResponseBodyIncomplete if sawEOF is false.
func CheckResponseBodyEOF(sawEOF bool) error {
	if !sawEOF {
		return ErrResponseBodyIncomplete
	}
	return nil
}
