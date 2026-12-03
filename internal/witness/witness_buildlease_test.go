package witness

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/buildlease"
)

func TestCommandRunnerAcquiresVerificationLeaseForGoTestOnly(t *testing.T) {
	leaseDir := t.TempDir()
	t.Setenv(buildlease.EnvDir, leaseDir)
	t.Setenv(buildlease.EnvSlots, "3")
	t.Setenv(buildlease.EnvHeld, "")
	t.Setenv(buildlease.EnvBypass, "")

	// Non-compiling `go env` must not take a build lease.
	if _, code, err := commandRunner(context.Background(), "", "go", "env", "GOCACHE"); err != nil || code != 0 {
		t.Fatalf("go env failed: code=%d err=%v", code, err)
	}
	if _, err := os.Stat(filepath.Join(leaseDir, "waits.jsonl")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("go env unexpectedly wrote waits.jsonl (err=%v)", err)
	}

	// Compiling `go test` must acquire a WorkloadVerification lease and pass FAK_BUILD_LEASE_HELD to the child.
	modDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(modDir, "go.mod"), []byte("module example.com/witnesslease\n\ngo 1.21\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	testSrc := `package witnesslease

import (
	"os"
	"testing"
)

func TestHeldEnvPresent(t *testing.T) {
	if os.Getenv("FAK_BUILD_LEASE_HELD") == "" {
		t.Fatal("FAK_BUILD_LEASE_HELD not set in witness go test child")
	}
}
`
	if err := os.WriteFile(filepath.Join(modDir, "lease_test.go"), []byte(testSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	out, code, err := commandRunner(context.Background(), modDir, "go", "test", "./...")
	if err != nil || code != 0 {
		t.Fatalf("go test failed: code=%d err=%v out=%s", code, err, out)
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
}

func TestCommandRunnerCanceledWhileQueuedDoesNotSpawn(t *testing.T) {
	leaseDir := t.TempDir()
	t.Setenv(buildlease.EnvDir, leaseDir)
	t.Setenv(buildlease.EnvSlots, "2")
	t.Setenv(buildlease.EnvHeld, "")
	t.Setenv(buildlease.EnvBypass, "")

	// Occupy both slots so Borrow cannot take slot 0 either.
	h1, err := buildlease.Acquire(context.Background(), buildlease.Options{Dir: leaseDir, Slots: 2, Wait: 100 * time.Millisecond, Label: "hold-0", Workload: buildlease.WorkloadBuild, Isolated: true})
	if err != nil {
		t.Fatalf("hold-0: %v", err)
	}
	defer h1.Release()
	h2, err := buildlease.Acquire(context.Background(), buildlease.Options{Dir: leaseDir, Slots: 2, Wait: 100 * time.Millisecond, Label: "hold-1", Workload: buildlease.WorkloadVerification, Isolated: true})
	if err != nil {
		t.Fatalf("hold-1: %v", err)
	}
	defer h2.Release()

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Millisecond)
	defer cancel()
	_, code, err := commandRunner(ctx, t.TempDir(), "go", "test", "./...")
	if !errors.Is(err, context.DeadlineExceeded) || code != -1 {
		t.Fatalf("got (code=%d, err=%v), want (-1, context.DeadlineExceeded)", code, err)
	}
}
