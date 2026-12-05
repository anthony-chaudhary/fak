package policy

import (
	"errors"
	"fmt"
	"net"
	"os"
	"syscall"
	"testing"
)

func TestAiperf20261127_4PortExhaustionHint(t *testing.T) {
	guard := NewPortExhaustionGuard("")

	// Unrelated error should not trigger detection.
	if detected, hint := guard.Observe(errors.New("connection refused")); detected || hint != "" {
		t.Fatalf("unrelated error triggered detection: (%v, %q)", detected, hint)
	}

	// Wrapped EADDRNOTAVAIL should trigger detection and emit hint once.
	opErr := &net.OpError{
		Op:  "dial",
		Net: "tcp",
		Err: &os.SyscallError{Syscall: "connect", Err: syscall.EADDRNOTAVAIL},
	}
	detected, hint := guard.Observe(fmt.Errorf("request failed: %w", opErr))
	if !detected || hint == "" {
		t.Fatalf("first EADDRNOTAVAIL = (%v, %q), want (true, non-empty hint)", detected, hint)
	}

	// Second EADDRNOTAVAIL in the same run should be detected without repeating hint.
	detected2, hint2 := guard.Observe(syscall.EADDRNOTAVAIL)
	if !detected2 || hint2 != "" {
		t.Fatalf("second EADDRNOTAVAIL = (%v, %q), want (true, empty hint)", detected2, hint2)
	}
	if guard.Count() != 2 {
		t.Fatalf("Count() = %d, want 2", guard.Count())
	}

	if err := CheckResponseBodyEOF(true); err != nil {
		t.Fatalf("CheckResponseBodyEOF(true): %v", err)
	}
	if err := CheckResponseBodyEOF(false); !errors.Is(err, ErrResponseBodyIncomplete) {
		t.Fatalf("CheckResponseBodyEOF(false) = %v, want ErrResponseBodyIncomplete", err)
	}
}
