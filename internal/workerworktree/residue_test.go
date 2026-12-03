package workerworktree

import (
	"archive/zip"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestDefaultWorkerBaseDirRespectsEnv(t *testing.T) {
	custom := filepath.Join(t.TempDir(), "custom-worker-root")
	t.Setenv(WorktreeRootEnv, custom)
	if got := defaultWorkerBaseDir(); got != custom {
		t.Fatalf("defaultWorkerBaseDir() = %q, want %q", got, custom)
	}
}

func TestApplyUnregisteredResidueSkipsGoCacheAndGoTmp(t *testing.T) {
	base := t.TempDir()
	archiveDir := filepath.Join(t.TempDir(), "archives")
	wtDir := filepath.Join(base, DirName("tools", "deadbeef1234"))
	if err := os.MkdirAll(filepath.Join(wtDir, ".gocache", "00"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(wtDir, ".gotmp", "build"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(wtDir, "keep.txt"), []byte("keep\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(wtDir, ".gocache", "00", "cache.bin"), []byte("cache"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(wtDir, ".gotmp", "build", "tmp.bin"), []byte("tmp"), 0o644); err != nil {
		t.Fatal(err)
	}

	now := time.Now().Add(2 * time.Hour)
	items := []ResidueItem{{
		Path:     filepath.ToSlash(wtDir),
		Entries:  3,
		Eligible: true,
	}}
	got, err := ApplyUnregisteredResidue(items, ResidueOptions{
		BaseDir:    base,
		ArchiveDir: archiveDir,
		Now:        now,
		AgeFloor:   time.Hour,
	})
	if err != nil {
		t.Fatalf("ApplyUnregisteredResidue() error = %v", err)
	}
	if len(got) != 1 || !got[0].Removed || got[0].Archive == "" {
		t.Fatalf("unexpected residue result: %+v", got)
	}
	zr, err := zip.OpenReader(filepath.FromSlash(got[0].Archive))
	if err != nil {
		t.Fatalf("open archive: %v", err)
	}
	defer zr.Close()
	var names []string
	for _, f := range zr.File {
		names = append(names, f.Name)
		if strings.HasPrefix(f.Name, ".gocache") || strings.HasPrefix(f.Name, ".gotmp") {
			t.Fatalf("archive unexpectedly contains build cache/temp entry %q", f.Name)
		}
	}
	if len(names) != 1 || names[0] != "keep.txt" {
		t.Fatalf("archive entries = %v, want [keep.txt]", names)
	}
}
