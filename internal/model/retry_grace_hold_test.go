package model

import (
	"testing"
	"time"
)

func TestParseRetryGraceFromEnv(t *testing.T) {
	env := func(v string) func(string) string {
		return func(k string) string {
			if k == EnvHalogenRetryGraceS {
				return v
			}
			return ""
		}
	}

	got, err := ParseRetryGraceFromEnv(env(""), DefaultRetryGrace)
	if err != nil || got != DefaultRetryGrace {
		t.Fatalf("empty env = (%v, %v), want (%v, nil)", got, err, DefaultRetryGrace)
	}

	got, err = ParseRetryGraceFromEnv(env("12.5"), DefaultRetryGrace)
	if err != nil || got != 12500*time.Millisecond {
		t.Fatalf("12.5 env = (%v, %v), want 12.5s", got, err)
	}

	got, err = ParseRetryGraceFromEnv(env("0"), DefaultRetryGrace)
	if err != nil || got != 0 {
		t.Fatalf("0 env = (%v, %v), want 0", got, err)
	}

	if _, err := ParseRetryGraceFromEnv(env("-1"), DefaultRetryGrace); err == nil {
		t.Fatal("expected error for negative grace")
	}
	if _, err := ParseRetryGraceFromEnv(env("abc"), DefaultRetryGrace); err == nil {
		t.Fatal("expected error for non-numeric grace")
	}
}

func TestRetryGraceHoldLifecycle(t *testing.T) {
	now := time.Date(2026, 12, 3, 8, 0, 0, 0, time.UTC)
	mgr := NewRetryGraceHoldManager(10*time.Second, func() time.Time { return now })

	held, err := mgr.Hold("sess-1", "rep-1", "partial output", 42)
	if err != nil {
		t.Fatalf("Hold failed: %v", err)
	}
	if held.Disconnects != 1 || held.Cursor != 42 {
		t.Fatalf("unexpected held entry: %+v", held)
	}

	// Second disconnect within grace refreshes expiry and increments counter.
	now = now.Add(4 * time.Second)
	held2, err := mgr.Hold("sess-1", "rep-1", "partial output+", 50)
	if err != nil {
		t.Fatalf("second Hold failed: %v", err)
	}
	if held2.Disconnects != 2 || held2.Cursor != 50 {
		t.Fatalf("unexpected second held entry: %+v", held2)
	}

	// Resume within refreshed grace succeeds.
	now = now.Add(9 * time.Second)
	resumed, ok := mgr.Resume("sess-1", "rep-1")
	if !ok || resumed.Content != "partial output+" || resumed.Cursor != 50 {
		t.Fatalf("Resume = (%+v, %v), want ok with cursor 50", resumed, ok)
	}
	if mgr.ActiveCount() != 0 {
		t.Fatalf("ActiveCount = %d, want 0 after resume", mgr.ActiveCount())
	}

	// Expired hold cannot be resumed and is pruned.
	if _, err := mgr.Hold("sess-2", "rep-2", "abc", 3); err != nil {
		t.Fatalf("Hold sess-2 failed: %v", err)
	}
	now = now.Add(11 * time.Second)
	if mgr.ActiveCount() != 0 {
		t.Fatalf("ActiveCount = %d, want 0 after expiry", mgr.ActiveCount())
	}
	if _, ok := mgr.Resume("sess-2", "rep-2"); ok {
		t.Fatal("expected Resume to fail after expiry")
	}

	if _, err := mgr.Hold("sess-3", "rep-3", "xyz", 1); err != nil {
		t.Fatalf("Hold sess-3 failed: %v", err)
	}
	now = now.Add(11 * time.Second)
	if pruned := mgr.PruneExpired(); pruned != 1 {
		t.Fatalf("PruneExpired = %d, want 1", pruned)
	}
}
