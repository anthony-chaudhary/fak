package perfledger

import (
	"bytes"
	"os"
	"path/filepath"
	"sync"
	"testing"
)

func TestMmapPrefaultNoFaultInRequest(t *testing.T) {
	const pageSize = 4096
	// 2 full pages + 123 trailing bytes = 3 pages touched.
	data := make([]byte, 2*pageSize+123)
	for i := range data {
		data[i] = byte(i % 251)
	}
	index := []SliceIndexEntry{
		{Offset: 0, Length: 64},
		{Offset: pageSize - 10, Length: 32},
		{Offset: 2*pageSize + 100, Length: 23},
	}

	reader, err := OpenSliceDataset(data, index, SliceDatasetOptions{
		PageSize:     pageSize,
		PrefaultMode: PrefaultPageWalk,
	})
	if err != nil {
		t.Fatalf("OpenSliceDataset failed: %v", err)
	}
	defer reader.Close()

	stats := reader.Stats()
	if stats.PagesTouched != 3 {
		t.Fatalf("expected 3 pages touched, got %d", stats.PagesTouched)
	}
	if stats.BytesTotal != int64(len(data)) {
		t.Fatalf("expected BytesTotal=%d, got %d", len(data), stats.BytesTotal)
	}

	// Concurrent slice-not-seek reads across goroutines must never race or corrupt offsets.
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for iter := 0; iter < 50; iter++ {
				idx := (worker + iter) % reader.Len()
				got, err := reader.ReadRecord(idx)
				if err != nil {
					t.Errorf("ReadRecord(%d) failed: %v", idx, err)
					return
				}
				e := index[idx]
				want := data[e.Offset : e.Offset+e.Length]
				if !bytes.Equal(got, want) {
					t.Errorf("record %d mismatch", idx)
					return
				}
			}
		}(g)
	}
	wg.Wait()
}

func TestMmapPrefaultFileOpenAndBoundsValidation(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "dataset.dat")
	payload := []byte("alpha-record|beta-record|gamma-record")
	if err := os.WriteFile(path, payload, 0o600); err != nil {
		t.Fatalf("WriteFile failed: %v", err)
	}

	idx := []SliceIndexEntry{
		{Offset: 0, Length: 12},
		{Offset: 13, Length: 11},
	}
	r, err := OpenSliceDatasetFile(path, idx, SliceDatasetOptions{PageSize: 16, PrefaultMode: PrefaultPageWalk})
	if err != nil {
		t.Fatalf("OpenSliceDatasetFile failed: %v", err)
	}
	defer r.Close()

	rec, err := r.ReadRecordCopy(1)
	if err != nil {
		t.Fatalf("ReadRecordCopy failed: %v", err)
	}
	if string(rec) != "beta-record" {
		t.Fatalf("expected beta-record, got %q", string(rec))
	}

	// Out-of-bounds index must fail at Open time.
	_, err = OpenSliceDataset(payload, []SliceIndexEntry{{Offset: 30, Length: 20}}, SliceDatasetOptions{})
	if err == nil {
		t.Fatal("expected out-of-bounds error, got nil")
	}
}
