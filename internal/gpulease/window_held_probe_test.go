package gpulease

import (
	"errors"
	"path/filepath"
	"testing"
)

func TestProbeWindowHeldNeverTakes(t *testing.T) {
	lockPath := filepath.Join(t.TempDir(), "gpu.lease")

	res, err := ProbeWindowHeld(lockPath)
	if err != nil {
		t.Fatalf("ProbeWindowHeld(nonexistent) error: %v", err)
	}
	if res.Held {
		t.Fatalf("expected Held=false for nonexistent lockfile, got %+v", res)
	}

	// Acquire and release so the lockfile exists, then probe again.
	lease, err := Acquire(Options{Path: lockPath, NoWait: true})
	if err != nil {
		t.Fatalf("Acquire error: %v", err)
	}
	lease.Release()

	res, err = ProbeWindowHeld(lockPath)
	if err != nil {
		t.Fatalf("ProbeWindowHeld(free) error: %v", err)
	}
	if res.Held {
		t.Fatalf("expected Held=false on free lockfile, got %+v", res)
	}

	// Prove ProbeWindowHeld never took the lock: NoWait Acquire must succeed.
	lease2, err := Acquire(Options{Path: lockPath, NoWait: true})
	if err != nil {
		t.Fatalf("Acquire after ProbeWindowHeld failed: %v", err)
	}
	lease2.Release()
}

func TestAssertEnclosingWindowHeld(t *testing.T) {
	lockPath := filepath.Join(t.TempDir(), "window.lease")

	// Free lockfile must fail AssertEnclosingWindowHeld.
	if _, err := AssertEnclosingWindowHeld(lockPath); !errors.Is(err, ErrWindowNotHeld) {
		t.Fatalf("expected ErrWindowNotHeld when free, got %v", err)
	}

	// Shared inspection lease is not an exclusive GPU window.
	sharedLease, err := AcquireShared(Options{Path: lockPath, NoWait: true})
	if err != nil {
		t.Fatalf("AcquireShared error: %v", err)
	}
	if _, err := AssertEnclosingWindowHeld(lockPath); !errors.Is(err, ErrWindowNotHeld) {
		sharedLease.Release()
		t.Fatalf("expected ErrWindowNotHeld for shared-only lease, got %v", err)
	}
	sharedLease.Release()

	// Exclusive enclosing lease must pass AssertEnclosingWindowHeld.
	exclLease, err := Acquire(Options{Path: lockPath, NoWait: true})
	if err != nil {
		t.Fatalf("Acquire(exclusive) error: %v", err)
	}
	defer exclLease.Release()

	res, err := AssertEnclosingWindowHeld(lockPath)
	if err != nil {
		t.Fatalf("AssertEnclosingWindowHeld(held) error: %v", err)
	}
	if !res.Held || res.HolderPID <= 0 {
		t.Fatalf("expected Held=true and positive HolderPID, got %+v", res)
	}

	// Combined AssertWindowAndTTM check.
	ttmOK := TTMPrecondition{
		CurrentPagesLimit:   16 * 1024 * 1024, // 64 GiB at 4 KiB pages
		PageSizeBytes:       4096,
		TotalSystemRAMBytes: 128 * 1024 * 1024 * 1024,
		MinFractionOfRAM:    0.50,
	}
	if _, err := AssertWindowAndTTM(lockPath, ttmOK); err != nil {
		t.Fatalf("AssertWindowAndTTM(ok) error: %v", err)
	}
}

func TestCheckTTMPrecondition(t *testing.T) {
	const gib = uint64(1024 * 1024 * 1024)
	cases := []struct {
		name    string
		in      TTMPrecondition
		wantErr bool
	}{
		{
			name: "meets_fraction_and_min_bytes",
			in: TTMPrecondition{
				CurrentPagesLimit:   (96 * gib) / 4096,
				PageSizeBytes:       4096,
				TotalSystemRAMBytes: 128 * gib,
				MinRequiredBytes:    64 * gib,
				MinFractionOfRAM:    0.50,
			},
		},
		{
			name: "below_min_required_bytes",
			in: TTMPrecondition{
				CurrentPagesLimit: (32 * gib) / 4096,
				PageSizeBytes:     4096,
				MinRequiredBytes:  64 * gib,
			},
			wantErr: true,
		},
		{
			name: "below_ram_fraction",
			in: TTMPrecondition{
				CurrentPagesLimit:   (48 * gib) / 4096,
				PageSizeBytes:       4096,
				TotalSystemRAMBytes: 128 * gib,
				MinFractionOfRAM:    0.50,
			},
			wantErr: true,
		},
		{
			name:    "zero_page_size",
			in:      TTMPrecondition{CurrentPagesLimit: 100, PageSizeBytes: 0},
			wantErr: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := CheckTTMPrecondition(tc.in)
			if tc.wantErr && !errors.Is(err, ErrTTMPrecondition) {
				t.Fatalf("expected ErrTTMPrecondition, got %v", err)
			}
			if !tc.wantErr && err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
		})
	}
}
