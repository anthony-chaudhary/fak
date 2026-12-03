package model

import (
	"testing"
	"time"
)

func TestSessionKeepForkJoinHandles(t *testing.T) {
	now := time.Date(2026, 12, 3, 9, 0, 0, 0, time.UTC)
	mgr := NewSessionHandleManager(func() time.Time { return now })

	root, err := mgr.ApplyHeaders("root", map[string]string{
		HeaderHalogenKeep: "true",
	})
	if err != nil {
		t.Fatalf("ApplyHeaders root failed: %v", err)
	}
	if !root.Keep || root.State != "kept" {
		t.Fatalf("unexpected root handle: %+v", root)
	}
	if mgr.Release("root") {
		t.Fatal("kept handle should not be released")
	}

	b1, err := mgr.Fork("branch-a", "root")
	if err != nil {
		t.Fatalf("Fork branch-a failed: %v", err)
	}
	if b1.ParentID != "root" {
		t.Fatalf("expected ParentID=root, got %q", b1.ParentID)
	}

	b2, err := mgr.Fork("branch-b", "root")
	if err != nil {
		t.Fatalf("Fork branch-b failed: %v", err)
	}
	if b2.ParentID != "root" {
		t.Fatalf("expected ParentID=root, got %q", b2.ParentID)
	}

	joined, err := mgr.Join("merged", []string{"branch-a", "branch-b"})
	if err != nil {
		t.Fatalf("Join failed: %v", err)
	}
	if joined.State != "joined" || len(joined.JoinedFrom) != 2 {
		t.Fatalf("unexpected joined handle: %+v", joined)
	}

	if !mgr.Release("branch-a") {
		t.Fatal("non-kept branch-a should be releasable")
	}
	if _, ok := mgr.Get("branch-a"); ok {
		t.Fatal("released handle should not exist")
	}
	if !mgr.ForceClose("root") {
		t.Fatal("ForceClose should close kept handle")
	}
}

func TestSessionHandleErrors(t *testing.T) {
	mgr := NewSessionHandleManager(nil)
	if _, err := mgr.Fork("child", "missing"); err == nil {
		t.Fatal("expected error for unknown parent")
	}
	if _, err := mgr.Join("j", []string{"only-one"}); err == nil {
		t.Fatal("expected error for join with <2 handles")
	}
	if _, err := mgr.ApplyHeaders("self", map[string]string{HeaderHalogenFrom: "self"}); err == nil {
		t.Fatal("expected error for self-reference")
	}
}
