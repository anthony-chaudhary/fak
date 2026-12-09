package recall

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func TestWriteFileAtomicOverwritesCleanlyWithoutTempLeftovers(t *testing.T) {
	dir := t.TempDir()
	target := filepath.Join(dir, "manifest.json")

	if err := writeFileAtomic(target, []byte(`{"v":1}`), 0o644); err != nil {
		t.Fatalf("first writeFileAtomic: %v", err)
	}
	if err := writeFileAtomic(target, []byte(`{"v":2}`), 0o644); err != nil {
		t.Fatalf("overwrite writeFileAtomic: %v", err)
	}
	got, err := os.ReadFile(target)
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}
	if string(got) != `{"v":2}` {
		t.Fatalf("content = %q, want {\"v\":2}", got)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("ReadDir: %v", err)
	}
	if len(entries) != 1 || entries[0].Name() != "manifest.json" {
		t.Fatalf("unexpected directory entries after atomic write: %+v", entries)
	}
}

func TestWriteImageAndIndexAtomicRoundtrip(t *testing.T) {
	ctx := context.Background()
	r := recordAirline(t)
	defer r.Close()
	dir := t.TempDir()

	if err := r.Persist(dir); err != nil {
		t.Fatalf("Persist: %v", err)
	}
	if err := r.Persist(dir); err != nil {
		t.Fatalf("second Persist: %v", err)
	}
	s, err := Load(dir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer s.Close()

	got, err := s.Resolve(ctx, 0)
	if err != nil {
		t.Fatalf("Resolve(0): %v", err)
	}
	if string(got) != benignAccount {
		t.Fatalf("Resolve(0) = %q, want %q", got, benignAccount)
	}

	ix, err := AttachIndex(ctx, s)
	if err != nil {
		t.Fatalf("AttachIndex: %v", err)
	}
	if err := PersistIndex(dir, ix); err != nil {
		t.Fatalf("PersistIndex: %v", err)
	}
	if err := PersistIndex(dir, ix); err != nil {
		t.Fatalf("second PersistIndex: %v", err)
	}
	if _, err := LoadIndex(dir); err != nil {
		t.Fatalf("LoadIndex: %v", err)
	}

	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("ReadDir: %v", err)
	}
	for _, e := range entries {
		if strings.Contains(e.Name(), ".tmp-") {
			t.Fatalf("leftover temp file %q", e.Name())
		}
	}
}

func TestSessionConcurrentAccessAndPersist(t *testing.T) {
	ctx := context.Background()
	r := recordAirline(t)
	defer r.Close()
	dir := t.TempDir()
	if err := r.Persist(dir); err != nil {
		t.Fatalf("Persist: %v", err)
	}
	s, err := Load(dir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer s.Close()

	persistDir := t.TempDir()
	const workers = 6
	const iters = 12
	var wg sync.WaitGroup
	errs := make(chan error, workers*iters)

	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := 0; i < iters; i++ {
				switch (id + i) % 6 {
				case 0:
					s.Clear("q1")
				case 1:
					if _, err := s.Resolve(ctx, 0); err != nil && !strings.Contains(err.Error(), "tombstoned") {
						errs <- err
					}
				case 2:
					_ = s.Recall(ctx, "refund fee flights", 2)
				case 3:
					_, _ = s.RequestContextChange(ContextChangeRequest{
						Action:      ContextActionTombstone,
						Step:        2,
						Reason:      "concurrent-test",
						RequestedBy: "worker",
					})
				case 4:
					_ = s.Stats()
					_ = s.Pages()
					_ = s.ContextChanges()
				case 5:
					if _, err := s.Credit([]int{0}, Outcome{Witness: "test-witness", Reward: 0.1}); err != nil {
						errs <- err
					}
					if i < 4 {
						if err := s.Persist(persistDir); err != nil {
							errs <- err
						}
					}
				}
			}
		}(w)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent Session error: %v", err)
	}

	reloaded, err := Load(persistDir)
	if err != nil {
		t.Fatalf("Load after concurrent Persist: %v", err)
	}
	defer reloaded.Close()
	if !reloaded.Tombstoned(2) {
		t.Fatal("expected step 2 tombstone to persist after concurrent operations")
	}
}
