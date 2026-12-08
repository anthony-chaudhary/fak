package wiplifecycle

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/wipinventory"
)

// fak-test:runtime medium est=100ms lane=default
func TestBeginFocusedCaptureKeepsUnrelatedFailuresAdvisory(t *testing.T) {
	for _, failTarget := range []bool{false, true} {
		t.Run(fmt.Sprintf("target-unknown-%t", failTarget), func(t *testing.T) {
			repo := initRepo(t)
			target := t.TempDir()
			runner := lifecycleFocusRunner{target: target, failTarget: failTarget}
			receipt, err := BeginWithRunner(repo, "worker-reap", "focus-test", time.Now(), runner, wipinventory.Options{Focus: target, WorkerRoot: t.TempDir()})
			if err != nil {
				t.Fatal(err)
			}
			if receipt.Before.Known == failTarget || receipt.Before.Focus != filepath.ToSlash(target) {
				t.Fatalf("wrong target admission: %+v", receipt.Before)
			}
			if failTarget && !strings.Contains(receipt.Before.Error, "target status failed") {
				t.Fatalf("unknown target cause lost: %+v", receipt.Before)
			}
			if !strings.Contains(strings.Join(receipt.Before.Advisory, "\n"), "unrelated status failed") {
				t.Fatalf("unrelated capture error not advisory: %+v", receipt.Before)
			}
			stored, err := Read(receipt.ReceiptPath)
			if err != nil || stored.Before.Known != receipt.Before.Known || len(stored.Before.Advisory) == 0 {
				t.Fatalf("focused decision not durably recorded: %+v err=%v", stored, err)
			}
		})
	}
}

type lifecycleFocusRunner struct {
	target     string
	failTarget bool
}

// lifecycleSamePath compares two paths the way the production focus matching does:
// absolute, cleaned, slash-normalized, and case-insensitive (Windows volumes).
func lifecycleSamePath(a, b string) bool {
	norm := func(p string) string {
		if abs, err := filepath.Abs(p); err == nil {
			p = abs
		}
		return strings.ToLower(filepath.Clean(filepath.FromSlash(p)))
	}
	return norm(a) == norm(b)
}

func (r lifecycleFocusRunner) Run(dir string, args ...string) ([]byte, error) {
	if len(args) > 0 && args[0] == "status" {
		if lifecycleSamePath(dir, r.target) {
			if r.failTarget {
				return nil, errors.New("target status failed")
			}
			return nil, nil
		}
		return nil, errors.New("unrelated status failed")
	}
	return (wipinventory.GitRunner{}).Run(dir, args...)
}

func TestBeginFinishCaptureOrderedSnapshotsWithSharedIdentity(t *testing.T) {
	repo := initRepo(t)
	beforePath := filepath.Join(repo, "before.go")
	if err := os.WriteFile(beforePath, []byte("package before\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	started := time.Unix(1700000000, 0)
	receipt, err := Begin(repo, "clear-out", "operation-1", started)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(beforePath); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(repo, "after.go"), []byte("package after\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	finished, err := Finish(repo, receipt.OperationID, started.Add(time.Minute))
	if err != nil {
		t.Fatal(err)
	}
	if finished.OperationID != receipt.OperationID || finished.Kind != "clear-out" {
		t.Fatalf("identity changed: %#v", finished)
	}
	if !finished.Before.Known || !finished.After.Known || finished.Before.Artifact == finished.After.Artifact {
		t.Fatalf("captures not linked: %#v", finished)
	}
	if finished.StartedAt >= finished.FinishedAt {
		t.Fatalf("capture ordering missing: %#v", finished)
	}
	before, err := os.ReadFile(filepath.FromSlash(finished.Before.Artifact))
	if err != nil || !strings.Contains(string(before), `"before.go"`) || strings.Contains(string(before), `"after.go"`) {
		t.Fatalf("bad before snapshot err=%v body=%s", err, before)
	}
	after, err := os.ReadFile(filepath.FromSlash(finished.After.Artifact))
	if err != nil || strings.Contains(string(after), `"before.go"`) || !strings.Contains(string(after), `"after.go"`) {
		t.Fatalf("bad after snapshot err=%v body=%s", err, after)
	}
}

func TestBeginPersistsCaptureFailureAsUnknown(t *testing.T) {
	repo := initRepo(t)
	if err := os.WriteFile(filepath.Join(repo, ".git", "index"), []byte("invalid index"), 0o644); err != nil {
		t.Fatal(err)
	}
	receipt, err := Begin(repo, "crash-recovery", "operation-unknown", time.Now())
	if err != nil {
		t.Fatalf("capture failure should not prevent receipt persistence: %v", err)
	}
	if receipt.Before.Known || receipt.Before.Error == "" || receipt.Before.Artifact == "" {
		t.Fatalf("capture failure was conflated with known zero: %#v", receipt.Before)
	}
	if _, err := os.Stat(filepath.FromSlash(receipt.Before.Artifact)); err != nil {
		t.Fatalf("failed observation artifact missing: %v", err)
	}
}

func TestBeginRejectsUnpersistableReceiptStore(t *testing.T) {
	repo := initRepo(t)
	gitDir := filepath.Join(repo, ".git", "fak-wip-lifecycle")
	if err := os.WriteFile(gitDir, []byte("not a directory"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Begin(repo, "crash-recovery", "operation-2", time.Now()); err == nil {
		t.Fatal("expected receipt persistence failure")
	}
}

func TestListKeepsFinishedHistoryAfterObservedArtifactsDisappear(t *testing.T) {
	repo := initRepo(t)
	started := time.Unix(1700000000, 0)
	first, err := Begin(repo, "checkpoint-reap", "reap-1", started)
	if err != nil {
		t.Fatal(err)
	}
	finished, err := Finish(repo, first.OperationID, started.Add(time.Minute))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(filepath.Join(repo, "base.txt")); err != nil {
		t.Fatal(err)
	}
	second, err := Begin(repo, "worker-reap", "reap-2", started.Add(2*time.Minute))
	if err != nil {
		t.Fatal(err)
	}

	got, err := List(repo)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 {
		t.Fatalf("List()=%#v, want two receipts", got)
	}
	if got[0].OperationID != second.OperationID || got[1].OperationID != finished.OperationID {
		t.Fatalf("List() order=%#v, want newest-first", got)
	}
	if got[1].FinishedAt == "" || got[1].ReceiptPath == "" {
		t.Fatalf("finished history lost completion evidence: %#v", got[1])
	}
}

func initRepo(t *testing.T) string {
	t.Helper()
	repo := t.TempDir()
	for _, args := range [][]string{{"init", "-q"}, {"config", "user.email", "test@example.invalid"}, {"config", "user.name", "Test"}} {
		cmd := exec.Command("git", append([]string{"-C", repo}, args...)...)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v: %s", args, err, out)
		}
	}
	if err := os.WriteFile(filepath.Join(repo, "base.txt"), []byte("base\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, args := range [][]string{{"add", "base.txt"}, {"commit", "-qm", "base"}} {
		cmd := exec.Command("git", append([]string{"-C", repo}, args...)...)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v: %s", args, err, out)
		}
	}
	return repo
}

func TestListWithDiagnosticsRetainsValidHistoryBesideCorruptReceipts(t *testing.T) {
	repo := initRepo(t)
	started := time.Date(2026, 9, 1, 12, 0, 0, 0, time.UTC)
	validID := "20260901T120000.000000000Z-aabbccddeeff"
	if _, err := Begin(repo, "clear-out-wip", validID, started); err != nil {
		t.Fatal(err)
	}

	store := filepath.Join(repo, ".git", storeName)
	missingID := "20260901T120100.000000000Z-112233445566"
	malformedID := "20260901T120200.000000000Z-66778899aabb"
	if err := os.MkdirAll(filepath.Join(store, missingID), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(store, malformedID), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(store, malformedID, receiptFile), []byte("{"), 0o644); err != nil {
		t.Fatal(err)
	}

	result, err := ListWithDiagnostics(repo)
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Receipts) != 1 || result.Receipts[0].OperationID != validID {
		t.Fatalf("valid history not retained: %#v", result.Receipts)
	}
	if len(result.Diagnostics) != 2 {
		t.Fatalf("diagnostics=%#v, want missing and malformed", result.Diagnostics)
	}
	if got, want := result.Diagnostics[0].Code, "MISSING_RECEIPT"; got != want {
		t.Fatalf("first diagnostic code=%q, want %q", got, want)
	}
	if got, want := result.Diagnostics[1].Code, "MALFORMED_RECEIPT"; got != want {
		t.Fatalf("second diagnostic code=%q, want %q", got, want)
	}
	if _, err := List(repo); err == nil || !strings.Contains(err.Error(), missingID) {
		t.Fatalf("strict List error=%v, want malformed evidence refusal", err)
	}
	if _, err := Finish(repo, malformedID, started.Add(time.Minute)); err == nil {
		t.Fatal("Finish accepted malformed lifecycle evidence")
	}
	if _, err := os.Stat(filepath.Join(store, missingID)); err != nil {
		t.Fatalf("listing altered missing receipt directory: %v", err)
	}
	body, err := os.ReadFile(filepath.Join(store, malformedID, receiptFile))
	if err != nil || string(body) != "{" {
		t.Fatalf("listing repaired malformed receipt: body=%q err=%v", body, err)
	}
}

func TestBeginCommitsReceiptDirectoryAtomically(t *testing.T) {
	repo := initRepo(t)
	id := "20260901T130000.000000000Z-aabbccddeeff"
	if _, err := Begin(repo, "clear-out-wip", id, time.Now()); err != nil {
		t.Fatal(err)
	}
	operation := filepath.Join(repo, ".git", storeName, id)
	if _, err := Read(filepath.Join(operation, receiptFile)); err != nil {
		t.Fatalf("committed receipt unreadable: %v", err)
	}
	entries, err := os.ReadDir(filepath.Dir(operation))
	if err != nil {
		t.Fatal(err)
	}
	for _, entry := range entries {
		if strings.HasPrefix(entry.Name(), ".operation-") {
			t.Fatalf("staging directory leaked after atomic commit: %s", entry.Name())
		}
	}
}

func seedStoredOperation(t *testing.T, store, id string, ts time.Time, payloadBytes int) {
	t.Helper()
	dir := filepath.Join(store, id)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	receipt := Receipt{
		Schema:      Schema,
		OperationID: id,
		Kind:        "worker-reap",
		Repository:  filepath.ToSlash(store),
		StartedAt:   ts.UTC().Format(time.RFC3339Nano),
		FinishedAt:  ts.UTC().Format(time.RFC3339Nano),
		ReceiptPath: filepath.ToSlash(filepath.Join(dir, receiptFile)),
	}
	if err := writeReceiptAt(filepath.Join(dir, receiptFile), receipt); err != nil {
		t.Fatal(err)
	}
	if payloadBytes > 0 {
		payload := make([]byte, payloadBytes)
		if err := os.WriteFile(filepath.Join(dir, "before.json"), payload, 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

func TestPruneStoreEnforcesTTLCountAndByteBounds(t *testing.T) {
	now := time.Date(2026, 12, 6, 18, 0, 0, 0, time.UTC)

	t.Run("ttl-expiry", func(t *testing.T) {
		store := t.TempDir()
		seedStoredOperation(t, store, "op-expired", now.Add(-8*24*time.Hour), 64)
		seedStoredOperation(t, store, "op-kept", now.Add(-2*24*time.Hour), 64)
		keepFile := filepath.Join(store, "unrelated.json")
		if err := os.WriteFile(keepFile, []byte("{}\n"), 0o644); err != nil {
			t.Fatal(err)
		}

		res, err := PruneStore(store, now, RetentionPolicy{
			MaxOperations: 10,
			MaxAge:        7 * 24 * time.Hour,
			MaxTotalBytes: 1 << 20,
			MinProtectAge: time.Hour,
		})
		if err != nil {
			t.Fatal(err)
		}
		if res.RemovedOperations != 1 || res.ReclaimedBytes == 0 {
			t.Fatalf("unexpected prune result: %+v", res)
		}
		if _, err := os.Stat(filepath.Join(store, "op-expired")); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("expired operation not pruned: err=%v", err)
		}
		if _, err := os.Stat(filepath.Join(store, "op-kept")); err != nil {
			t.Fatalf("valid operation pruned: %v", err)
		}
		if _, err := os.Stat(keepFile); err != nil {
			t.Fatalf("unrelated top-level file pruned: %v", err)
		}
	})

	t.Run("max-count", func(t *testing.T) {
		store := t.TempDir()
		seedStoredOperation(t, store, "op-1", now.Add(-5*time.Hour), 64)
		seedStoredOperation(t, store, "op-2", now.Add(-4*time.Hour), 64)
		seedStoredOperation(t, store, "op-3", now.Add(-3*time.Hour), 64)
		seedStoredOperation(t, store, "op-4", now.Add(-2*time.Hour), 64)

		res, err := PruneStore(store, now, RetentionPolicy{
			MaxOperations: 2,
			MaxAge:        7 * 24 * time.Hour,
			MaxTotalBytes: 1 << 20,
			MinProtectAge: time.Hour,
		})
		if err != nil {
			t.Fatal(err)
		}
		if res.RemovedOperations != 2 {
			t.Fatalf("RemovedOperations=%d, want 2", res.RemovedOperations)
		}
		for _, kept := range []string{"op-3", "op-4"} {
			if _, err := os.Stat(filepath.Join(store, kept)); err != nil {
				t.Fatalf("newest op %s missing: %v", kept, err)
			}
		}
		for _, gone := range []string{"op-1", "op-2"} {
			if _, err := os.Stat(filepath.Join(store, gone)); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("older op %s still present: err=%v", gone, err)
			}
		}
	})

	t.Run("max-bytes", func(t *testing.T) {
		store := t.TempDir()
		seedStoredOperation(t, store, "op-old-small", now.Add(-5*time.Hour), 32)
		seedStoredOperation(t, store, "op-mid-big", now.Add(-4*time.Hour), 4096)
		seedStoredOperation(t, store, "op-new-fit", now.Add(-2*time.Hour), 2048)

		res, err := PruneStore(store, now, RetentionPolicy{
			MaxOperations: 10,
			MaxAge:        7 * 24 * time.Hour,
			MaxTotalBytes: 3500,
			MinProtectAge: time.Hour,
		})
		if err != nil {
			t.Fatal(err)
		}
		if res.RemovedOperations != 2 {
			t.Fatalf("RemovedOperations=%d, want 2", res.RemovedOperations)
		}
		if _, err := os.Stat(filepath.Join(store, "op-new-fit")); err != nil {
			t.Fatalf("newest op within byte cap missing: %v", err)
		}
		for _, gone := range []string{"op-mid-big", "op-old-small"} {
			if _, err := os.Stat(filepath.Join(store, gone)); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("over-budget op %s still present: err=%v", gone, err)
			}
		}
	})
}

func TestPruneStoreReapsStaleTempDirsAndPreservesFresh(t *testing.T) {
	now := time.Date(2026, 12, 6, 18, 0, 0, 0, time.UTC)
	store := t.TempDir()
	staleDir := filepath.Join(store, ".operation-111111.tmp")
	freshDir := filepath.Join(store, ".operation-222222.tmp")
	for _, dir := range []string{staleDir, freshDir} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "before.json"), []byte("payload"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	staleTime := now.Add(-2 * time.Hour)
	freshTime := now.Add(-10 * time.Minute)
	if err := os.Chtimes(filepath.Join(staleDir, "before.json"), staleTime, staleTime); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(staleDir, staleTime, staleTime); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(freshDir, freshTime, freshTime); err != nil {
		t.Fatal(err)
	}

	res, err := PruneStore(store, now, RetentionPolicy{
		StaleTmpAge: time.Hour,
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.RemovedTempDirs != 1 || res.ReclaimedBytes != int64(len("payload")) {
		t.Fatalf("unexpected temp prune result: %+v", res)
	}
	if _, err := os.Stat(staleDir); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("stale temp dir not reaped: err=%v", err)
	}
	if _, err := os.Stat(freshDir); err != nil {
		t.Fatalf("fresh temp dir was removed: %v", err)
	}
}

func TestPruneStoreProtectsRecentOperationsFromCountAndByteLimits(t *testing.T) {
	now := time.Date(2026, 12, 6, 18, 0, 0, 0, time.UTC)
	store := t.TempDir()
	seedStoredOperation(t, store, "op-recent-1", now.Add(-10*time.Minute), 4096)
	seedStoredOperation(t, store, "op-recent-2", now.Add(-20*time.Minute), 4096)
	seedStoredOperation(t, store, "op-recent-3", now.Add(-30*time.Minute), 4096)
	seedStoredOperation(t, store, "op-old", now.Add(-3*time.Hour), 4096)

	res, err := PruneStore(store, now, RetentionPolicy{
		MaxOperations: 1,
		MaxAge:        7 * 24 * time.Hour,
		MaxTotalBytes: 1,
		MinProtectAge: time.Hour,
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.RemovedOperations != 1 {
		t.Fatalf("RemovedOperations=%d, want 1", res.RemovedOperations)
	}
	for _, kept := range []string{"op-recent-1", "op-recent-2", "op-recent-3"} {
		if _, err := os.Stat(filepath.Join(store, kept)); err != nil {
			t.Fatalf("protected recent op %s was pruned: %v", kept, err)
		}
	}
	if _, err := os.Stat(filepath.Join(store, "op-old")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("old op not pruned: err=%v", err)
	}
}

func TestBeginAndFinishAutomaticallyPruneExpiredAndStaleEntries(t *testing.T) {
	repo := initRepo(t)
	now := time.Date(2026, 12, 6, 18, 0, 0, 0, time.UTC)
	store := filepath.Join(repo, ".git", storeName)
	if err := os.MkdirAll(store, 0o755); err != nil {
		t.Fatal(err)
	}
	seedStoredOperation(t, store, "op-expired-begin", now.Add(-10*24*time.Hour), 256)
	seedStoredOperation(t, store, "op-recent", now.Add(-30*time.Minute), 256)
	staleTmp := filepath.Join(store, ".operation-stale.tmp")
	freshTmp := filepath.Join(store, ".operation-fresh.tmp")
	for _, dir := range []string{staleTmp, freshTmp} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Chtimes(staleTmp, now.Add(-2*time.Hour), now.Add(-2*time.Hour)); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(freshTmp, now.Add(-5*time.Minute), now.Add(-5*time.Minute)); err != nil {
		t.Fatal(err)
	}

	receipt, err := Begin(repo, "worker-reap", "op-current", now)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(store, "op-expired-begin")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("Begin did not prune expired operation: err=%v", err)
	}
	if _, err := os.Stat(staleTmp); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("Begin did not reap stale temp dir: err=%v", err)
	}
	if _, err := os.Stat(freshTmp); err != nil {
		t.Fatalf("Begin removed fresh temp dir: %v", err)
	}
	if _, err := os.Stat(filepath.Join(store, "op-recent")); err != nil {
		t.Fatalf("Begin removed recent operation: %v", err)
	}

	seedStoredOperation(t, store, "op-expired-finish", now.Add(-9*24*time.Hour), 256)
	if _, err := Finish(repo, receipt.OperationID, now.Add(time.Minute)); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(store, "op-expired-finish")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("Finish did not prune expired operation: err=%v", err)
	}
	if _, err := os.Stat(filepath.Join(store, receipt.OperationID)); err != nil {
		t.Fatalf("Finish pruned active operation: %v", err)
	}
}

func TestPruneStoreProtectsInFlightOperationsAndFreshTempDirChildren(t *testing.T) {
	now := time.Date(2026, 12, 6, 18, 0, 0, 0, time.UTC)
	store := t.TempDir()

	inFlightID := "op-inflight"
	inFlightDir := filepath.Join(store, inFlightID)
	if err := os.MkdirAll(inFlightDir, 0o755); err != nil {
		t.Fatal(err)
	}
	inFlightReceipt := Receipt{
		OperationID: inFlightID,
		Kind:        "clear-out",
		StartedAt:   now.Add(-3 * time.Hour).UTC().Format(time.RFC3339Nano),
	}
	rawReceipt, err := json.Marshal(inFlightReceipt)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(inFlightDir, receiptFile), rawReceipt, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(inFlightDir, "payload.bin"), make([]byte, 4096), 0o644); err != nil {
		t.Fatal(err)
	}

	seedStoredOperation(t, store, "op-recent-finished", now.Add(-10*time.Minute), 4096)
	seedStoredOperation(t, store, "op-old-finished", now.Add(-3*time.Hour), 4096)

	activeTmp := filepath.Join(store, ".operation-active.tmp")
	nestedDir := filepath.Join(activeTmp, "nested")
	if err := os.MkdirAll(nestedDir, 0o755); err != nil {
		t.Fatal(err)
	}
	activeChild := filepath.Join(nestedDir, "receipt.json")
	if err := os.WriteFile(activeChild, []byte("{}"), 0o644); err != nil {
		t.Fatal(err)
	}
	oldTime := now.Add(-2 * time.Hour)
	freshTime := now.Add(-5 * time.Minute)
	if err := os.Chtimes(activeTmp, oldTime, oldTime); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(nestedDir, oldTime, oldTime); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(activeChild, freshTime, freshTime); err != nil {
		t.Fatal(err)
	}

	staleTmp := filepath.Join(store, ".operation-stale.tmp")
	if err := os.MkdirAll(staleTmp, 0o755); err != nil {
		t.Fatal(err)
	}
	staleChild := filepath.Join(staleTmp, "before.json")
	if err := os.WriteFile(staleChild, []byte("stale"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(staleChild, oldTime, oldTime); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(staleTmp, oldTime, oldTime); err != nil {
		t.Fatal(err)
	}

	res, err := PruneStore(store, now, RetentionPolicy{
		MaxOperations: 1,
		MaxTotalBytes: 1,
		MinProtectAge: time.Hour,
		StaleTmpAge:   time.Hour,
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.RemovedOperations != 1 || res.RemovedTempDirs != 1 {
		t.Fatalf("unexpected prune result: %+v", res)
	}
	if _, err := os.Stat(inFlightDir); err != nil {
		t.Fatalf("in-flight operation was pruned: %v", err)
	}
	if _, err := os.Stat(activeTmp); err != nil {
		t.Fatalf("temp dir with fresh child was pruned: %v", err)
	}
	if _, err := os.Stat(filepath.Join(store, "op-old-finished")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("old finished operation was not pruned: err=%v", err)
	}
	if _, err := os.Stat(staleTmp); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("stale temp dir was not pruned: err=%v", err)
	}
}
