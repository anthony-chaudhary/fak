package main

import (
	"bufio"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/buildlease"
)

func TestWorktreeWorkerGoBuildVerifyAcquiresAndReleasesVerificationLease(t *testing.T) {
	leaseDir := t.TempDir()
	t.Setenv(buildlease.EnvDir, leaseDir)
	t.Setenv(buildlease.EnvSlots, "3")
	t.Setenv(buildlease.EnvHeld, "")
	t.Setenv(buildlease.EnvBypass, "")

	modDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(modDir, "go.mod"), []byte("module example.com/verifyprobe\n\ngo 1.21\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(modDir, "main.go"), []byte("package main\nfunc main() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	ok, detail := worktreeWorkerGoBuildVerify(modDir)
	if !ok {
		t.Fatalf("worktreeWorkerGoBuildVerify failed: %s", detail)
	}

	f, err := os.Open(filepath.Join(leaseDir, "waits.jsonl"))
	if err != nil {
		t.Fatalf("open waits.jsonl: %v", err)
	}
	defer f.Close()

	var rows []map[string]any
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		var row map[string]any
		if err := json.Unmarshal(sc.Bytes(), &row); err != nil {
			t.Fatalf("decode ledger row: %v", err)
		}
		rows = append(rows, row)
	}
	if len(rows) != 2 {
		t.Fatalf("ledger rows = %d, want 2 (acquired+released): %v", len(rows), rows)
	}
	if rows[0]["outcome"] != "acquired" || rows[0]["workload"] != string(buildlease.WorkloadVerification) || rows[0]["slot"] != "slot-1" {
		t.Fatalf("acquired row = %v, want outcome=acquired workload=verification slot=slot-1", rows[0])
	}
	if rows[1]["outcome"] != "released" {
		t.Fatalf("released row = %v, want outcome=released", rows[1])
	}

	// Verify the verification slot was released and can be acquired again immediately.
	check, err := buildlease.Acquire(context.Background(), buildlease.Options{
		Dir:      leaseDir,
		Slots:    3,
		Wait:     100 * time.Millisecond,
		Label:    "post-verify-check",
		Workload: buildlease.WorkloadVerification,
		Isolated: true,
	})
	if err != nil {
		t.Fatalf("slot not released after worktreeWorkerGoBuildVerify: %v", err)
	}
	check.Release()
}

func TestWorktreeWorkerGoBuildVerifyRejectsIncompatibleBuildOnlyAncestor(t *testing.T) {
	leaseDir := t.TempDir()
	t.Setenv(buildlease.EnvDir, leaseDir)
	t.Setenv(buildlease.EnvSlots, "3")
	t.Setenv(buildlease.EnvBypass, "")

	buildParent, err := buildlease.Acquire(context.Background(), buildlease.Options{
		Dir:      leaseDir,
		Slots:    3,
		Wait:     100 * time.Millisecond,
		Label:    "build-only-parent",
		Workload: buildlease.WorkloadBuild,
		Isolated: true,
	})
	if err != nil {
		t.Fatalf("acquire build parent: %v", err)
	}
	defer buildParent.Release()

	t.Setenv(buildlease.EnvHeld, strconv.Itoa(os.Getpid()))
	ok, detail := worktreeWorkerGoBuildVerify(t.TempDir())
	if ok || !strings.Contains(detail, buildlease.ErrLeaseScope.Error()) {
		t.Fatalf("got (ok=%v, detail=%q), want failure containing %q", ok, detail, buildlease.ErrLeaseScope.Error())
	}
}
