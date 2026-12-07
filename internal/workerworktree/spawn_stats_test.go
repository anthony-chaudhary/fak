package workerworktree

import (
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"testing"
	"time"
)

func TestEvaluateSpawnRisks(t *testing.T) {
	t.Run("no risks on ReFS sparse cone off OneDrive", func(t *testing.T) {
		risks := EvaluateSpawnRisks("ReFS", false, 120, "cone")
		if len(risks) != 0 {
			t.Fatalf("expected no risks, got %v", risks)
		}
	})

	t.Run("all four risks flagged", func(t *testing.T) {
		risks := EvaluateSpawnRisks("NTFS", true, 6000, "full")
		for _, want := range []string{"NTFS_NO_COW", "ONEDRIVE_SYNC_CONTENTION", "HIGH_FILE_COUNT_SPAWN", "FULL_NON_SPARSE_SPAWN"} {
			if !slices.Contains(risks, want) {
				t.Fatalf("expected %s in %v", want, risks)
			}
		}
	})
}

func TestDetectOnOneDrivePath(t *testing.T) {
	t.Setenv("OneDrive", "")
	t.Setenv("OneDriveCommercial", "")
	t.Setenv("OneDriveConsumer", "")

	if !detectOnOneDrivePath(`C:\Users\alice\OneDrive\Desktop\work\fak`) {
		t.Fatalf("expected OneDrive path to be detected")
	}
	if !detectOnOneDrivePath(`/home/alice/OneDrive - Contoso/repo`) {
		t.Fatalf("expected OneDrive - Org path to be detected")
	}
	if detectOnOneDrivePath(`C:\dev\worktrees\wt1`) {
		t.Fatalf("unexpected OneDrive detection for C:\\dev\\worktrees\\wt1")
	}
}

func TestSpawnStatsMeasureAndWindowsFS(t *testing.T) {
	dir := t.TempDir()
	for _, skipDir := range []string{".git", ".gocache", ".gotmp"} {
		p := filepath.Join(dir, skipDir)
		if err := os.MkdirAll(p, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(p, "ignored.bin"), make([]byte, 1024), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	sub := filepath.Join(dir, "cmd", "fak")
	if err := os.MkdirAll(sub, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(sub, "main.go"), []byte("package main\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte("module fak\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	stats := MeasureSpawnStats(dir, 25*time.Millisecond, "cone")
	if stats == nil {
		t.Fatalf("expected non-nil SpawnStats")
	}
	if stats.FilesMaterialized != 2 {
		t.Fatalf("FilesMaterialized = %d, want 2", stats.FilesMaterialized)
	}
	if stats.DiskBytes != int64(len("package main\n")+len("module fak\n")) {
		t.Fatalf("DiskBytes = %d", stats.DiskBytes)
	}
	if stats.DurationMS != 25 {
		t.Fatalf("DurationMS = %d, want 25", stats.DurationMS)
	}
	if stats.SparseMode != "cone" {
		t.Fatalf("SparseMode = %q, want cone", stats.SparseMode)
	}
	if runtime.GOOS == "windows" {
		if stats.Filesystem == "" {
			t.Fatalf("expected non-empty Windows filesystem from GetVolumeInformationW")
		}
	}
}
