package buildlease

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestIsGoBuildAndCommandLabel(t *testing.T) {
	for _, tc := range []struct {
		argv []string
		want bool
		lbl  string
	}{
		{[]string{"go", "build", "./..."}, true, "go build"},
		{[]string{"go.exe", "-C", "sub", "test", "./pkg"}, true, "go test"},
		{[]string{"/usr/local/bin/go", "vet", "./..."}, true, "go vet"},
		{[]string{"go", "run", "./cmd/x"}, true, "go run"},
		{[]string{"go", "install", "./cmd/x"}, true, "go install"},
		{[]string{"go", "env", "GOCACHE"}, false, "go env"},
		{[]string{"go", "list", "./..."}, false, "go list"},
		{[]string{"pytest", "-q"}, false, "pytest"},
	} {
		if got := IsGoBuild(tc.argv[0], tc.argv[1:]); got != tc.want {
			t.Errorf("IsGoBuild(%v) = %v, want %v", tc.argv, got, tc.want)
		}
		if got := CommandLabel(tc.argv); got != tc.lbl {
			t.Errorf("CommandLabel(%v) = %q, want %q", tc.argv, got, tc.lbl)
		}
	}
}

func TestVerificationReservesSlotZeroAndBorrowsWhenIdle(t *testing.T) {
	dir := t.TempDir()
	ctx := context.Background()

	// Verification takes slot 1 first (slot 0 is reserved for interactive builds).
	v1, err := Acquire(ctx, Options{Dir: dir, Slots: 2, Wait: 100 * time.Millisecond, Label: "v1", Workload: WorkloadVerification, Isolated: true})
	if err != nil {
		t.Fatalf("acquire v1: %v", err)
	}
	defer v1.Release()
	if v1.Slot != 1 {
		t.Fatalf("v1.Slot = %d, want 1", v1.Slot)
	}

	// Without Borrow, a second verification cannot take slot 0.
	_, err = Acquire(ctx, Options{Dir: dir, Slots: 2, Wait: 80 * time.Millisecond, PollMax: 10 * time.Millisecond, Label: "v2-noborrow", Workload: WorkloadVerification, Isolated: true})
	if !errors.Is(err, ErrLeaseTimeout) {
		t.Fatalf("expected ErrLeaseTimeout without Borrow, got %v", err)
	}

	// With Borrow and no build waiter, verification borrows slot 0.
	v2, err := Acquire(ctx, Options{Dir: dir, Slots: 2, Wait: 100 * time.Millisecond, Label: "v2-borrow", Workload: WorkloadVerification, Borrow: true, Isolated: true})
	if err != nil {
		t.Fatalf("acquire v2 with Borrow: %v", err)
	}
	if v2.Slot != 0 {
		t.Fatalf("v2.Slot = %d, want borrowed slot 0", v2.Slot)
	}
	v2.Release()

	// If a build ticket is queued, Borrow must not steal slot 0 from it.
	qt, err := enqueueTicket(dir, time.Now().Add(-time.Second), holderRecord{Label: "waiting-build", Workload: WorkloadBuild, Slots: 2})
	if err != nil {
		t.Fatalf("enqueue build ticket: %v", err)
	}
	defer qt.drop()

	_, err = Acquire(ctx, Options{Dir: dir, Slots: 2, Wait: 80 * time.Millisecond, PollMax: 10 * time.Millisecond, Label: "v3-blocked", Workload: WorkloadVerification, Borrow: true, Isolated: true})
	if !errors.Is(err, ErrLeaseTimeout) {
		t.Fatalf("expected ErrLeaseTimeout when build ticket is waiting, got %v", err)
	}
}

func TestAcquireFIFOOrdering(t *testing.T) {
	dir := t.TempDir()
	ctx := context.Background()

	holder, err := Acquire(ctx, Options{Dir: dir, Slots: 1, Wait: 100 * time.Millisecond, Label: "holder", Workload: WorkloadBuild, Isolated: true})
	if err != nil {
		t.Fatalf("holder acquire: %v", err)
	}

	// Enqueue an older ticket manually, then start Acquire; Acquire must wait behind it.
	older, err := enqueueTicket(dir, time.Now().Add(-time.Second), holderRecord{Label: "older-build", Workload: WorkloadBuild, Slots: 1})
	if err != nil {
		t.Fatalf("enqueue older: %v", err)
	}

	gotCh := make(chan error, 1)
	go func() {
		l, err := Acquire(ctx, Options{Dir: dir, Slots: 1, Wait: time.Second, PollMax: 10 * time.Millisecond, Label: "newer-build", Workload: WorkloadBuild, Isolated: true})
		if l != nil {
			l.Release()
		}
		gotCh <- err
	}()

	time.Sleep(40 * time.Millisecond)
	holder.Release()
	time.Sleep(40 * time.Millisecond)

	// While older ticket is still queued, newer-build must still be waiting.
	select {
	case err := <-gotCh:
		t.Fatalf("newer-build bypassed older ticket (err=%v)", err)
	default:
	}

	older.drop()
	if err := <-gotCh; err != nil {
		t.Fatalf("newer-build after older dropped: %v", err)
	}
}

func TestInheritedHoldReentrancyAndScope(t *testing.T) {
	dir := t.TempDir()
	t.Setenv(EnvDir, dir)
	t.Setenv(EnvBypass, "")
	ctx := context.Background()

	// Acquire a verification slot (slot 1) and export FAK_BUILD_LEASE_HELD.
	parent, err := Acquire(ctx, Options{Dir: dir, Slots: 3, Wait: 100 * time.Millisecond, Label: "parent-verify", Workload: WorkloadVerification})
	if err != nil {
		t.Fatalf("parent acquire: %v", err)
	}
	defer parent.Release()

	t.Setenv(EnvHeld, strconv.Itoa(os.Getpid()))
	child, err := Acquire(ctx, Options{Dir: dir, Slots: 3, Wait: 100 * time.Millisecond, Label: "child-verify", Workload: WorkloadVerification})
	if err != nil {
		t.Fatalf("child re-entrant acquire: %v", err)
	}
	if child.Mode != "reentrant" {
		t.Fatalf("child.Mode = %q, want reentrant", child.Mode)
	}
	child.Release()
	parent.Release()

	// A parent holding slot 0 under WorkloadBuild cannot admit a WorkloadVerification child.
	buildParent, err := Acquire(ctx, Options{Dir: dir, Slots: 3, Wait: 100 * time.Millisecond, Label: "parent-build", Workload: WorkloadBuild, Isolated: true})
	if err != nil {
		t.Fatalf("buildParent acquire: %v", err)
	}
	defer buildParent.Release()
	if buildParent.Slot != 0 {
		t.Fatalf("buildParent.Slot = %d, want 0", buildParent.Slot)
	}

	_, err = Acquire(ctx, Options{Dir: dir, Slots: 3, Wait: 100 * time.Millisecond, Label: "child-verify-bad-scope", Workload: WorkloadVerification})
	if !errors.Is(err, ErrLeaseScope) {
		t.Fatalf("expected ErrLeaseScope for build slot 0 -> verification child, got %v", err)
	}
}

func TestBypassAndCancellationAndApplyEnv(t *testing.T) {
	dir := t.TempDir()
	t.Setenv(EnvHeld, "")
	t.Setenv(EnvBypass, "off")

	bypass, err := Acquire(context.Background(), Options{Dir: dir, Slots: 2, Label: "bypass-test", Workload: WorkloadVerification})
	if err != nil {
		t.Fatalf("bypass acquire: %v", err)
	}
	if bypass.Mode != outcomeBypass {
		t.Fatalf("bypass.Mode = %q, want %q", bypass.Mode, outcomeBypass)
	}
	bypass.Release()

	// Cancellation while queued drops the ticket and records canceled.
	t.Setenv(EnvBypass, "")
	held, err := Acquire(context.Background(), Options{Dir: dir, Slots: 1, Wait: 100 * time.Millisecond, Label: "hold", Workload: WorkloadVerification, Isolated: true})
	if err != nil {
		t.Fatalf("hold acquire: %v", err)
	}
	defer held.Release()

	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(30 * time.Millisecond)
		cancel()
	}()
	_, err = Acquire(ctx, Options{Dir: dir, Slots: 1, Wait: 5 * time.Second, PollMax: 10 * time.Millisecond, Label: "cancel-me", Workload: WorkloadVerification, Isolated: true})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
	if left := liveTickets(dir); len(left) != 0 {
		t.Fatalf("expected 0 live tickets after cancel, got %d", len(left))
	}

	// ApplyEnv preserves existing GOFLAGS and sets FAK_BUILD_LEASE_HELD.
	applied := held.ApplyEnv([]string{"PATH=/bin", "GOFLAGS=-trimpath", "FAK_BUILD_LEASE_HELD=999999"})
	joined := strings.Join(applied, "\n")
	if !strings.Contains(joined, "FAK_BUILD_LEASE_HELD="+strconv.Itoa(os.Getpid())) {
		t.Fatalf("ApplyEnv missing holder pid: %v", applied)
	}
	if strings.Contains(joined, "FAK_BUILD_LEASE_HELD=999999") {
		t.Fatalf("ApplyEnv did not replace old FAK_BUILD_LEASE_HELD: %v", applied)
	}
	if !strings.Contains(joined, "GOFLAGS=-trimpath -p=") {
		t.Fatalf("ApplyEnv did not preserve -trimpath and add -p=: %v", applied)
	}

	// Ledger recorded bypass + acquired + canceled.
	f, err := os.Open(filepath.Join(dir, "waits.jsonl"))
	if err != nil {
		t.Fatalf("open waits.jsonl: %v", err)
	}
	defer f.Close()
	outcomes := map[string]bool{}
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		var row map[string]any
		if err := json.Unmarshal(sc.Bytes(), &row); err == nil {
			if out, ok := row["outcome"].(string); ok {
				outcomes[out] = true
			}
		}
	}
	for _, want := range []string{outcomeBypass, outcomeAcquired, outcomeCanceled} {
		if !outcomes[want] {
			t.Fatalf("waits.jsonl missing outcome %q (got %v)", want, outcomes)
		}
	}
}
