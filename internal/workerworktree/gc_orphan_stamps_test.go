package workerworktree

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestPruneOrphanOwnerStampsDryRunAndApply(t *testing.T) {
	wtRoot := t.TempDir()
	liveWT := filepath.Join(wtRoot, "fak-worker-wt-cmd-live11111111")
	orphanWT := filepath.Join(wtRoot, "fak-worker-wt-cmd-dead22222222")

	if err := os.MkdirAll(liveWT, 0o755); err != nil {
		t.Fatalf("mkdir liveWT: %v", err)
	}
	if err := writeOwnerStamp(liveWT, OwnerStamp{PID: os.Getpid(), LeaseID: "live", CreatedAt: time.Now().UTC()}); err != nil {
		t.Fatalf("write live stamp: %v", err)
	}
	if err := writeOwnerStamp(orphanWT, OwnerStamp{PID: 999999, LeaseID: "dead", CreatedAt: time.Now().UTC()}); err != nil {
		t.Fatalf("write orphan stamp: %v", err)
	}

	dry, err := PruneOrphanOwnerStamps(wtRoot, false)
	if err != nil {
		t.Fatalf("dry-run PruneOrphanOwnerStamps: %v", err)
	}
	if dry.Scanned != 2 || len(dry.Orphans) != 1 || dry.Pruned != 0 {
		t.Fatalf("dry-run report = %+v, want scanned=2 orphans=1 pruned=0", dry)
	}
	if _, err := os.Stat(OwnerStampPath(orphanWT)); err != nil {
		t.Fatalf("dry-run must not delete orphan stamp: %v", err)
	}

	applied, err := PruneOrphanOwnerStamps(wtRoot, true)
	if err != nil {
		t.Fatalf("apply PruneOrphanOwnerStamps: %v", err)
	}
	if applied.Scanned != 2 || len(applied.Orphans) != 1 || applied.Pruned != 1 {
		t.Fatalf("apply report = %+v, want scanned=2 orphans=1 pruned=1", applied)
	}
	if _, err := os.Stat(OwnerStampPath(orphanWT)); !os.IsNotExist(err) {
		t.Fatalf("expected orphan stamp deleted, stat err=%v", err)
	}
	if _, err := os.Stat(OwnerStampPath(liveWT)); err != nil {
		t.Fatalf("expected live stamp preserved, stat err=%v", err)
	}
}
