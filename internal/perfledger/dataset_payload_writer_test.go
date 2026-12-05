package perfledger

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestAIPerfData3ZeroCopyVerbatimReplay(t *testing.T) {
	dir := t.TempDir()
	w, err := NewZeroCopyDatasetWriter(dir)
	if err != nil {
		t.Fatalf("NewZeroCopyDatasetWriter: %v", err)
	}

	p0 := []byte(`{"messages":[{"role":"user","content":"hello"}]}`)
	p1 := []byte{0x00, 0x01, 0xfe, 0xff, 'r', 'a', 'w'}
	s0 := []TurnScalarSidecar{{TurnIndex: 0, ISL: 12, OSL: 32, DelayMS: 4.5}}
	s1 := []TurnScalarSidecar{{TurnIndex: 0, ISL: 7, OSL: 16, Extras: map[string]float64{"temp": 0.2}}}

	if _, err := w.Append("req-0", p0, s0); err != nil {
		t.Fatalf("append 0: %v", err)
	}
	if _, err := w.Append("req-1", p1, s1); err != nil {
		t.Fatalf("append 1: %v", err)
	}
	if err := w.Close(); err != nil {
		t.Fatalf("close: %v", err)
	}

	store, err := OpenZeroCopyDatasetStore(dir)
	if err != nil {
		t.Fatalf("OpenZeroCopyDatasetStore: %v", err)
	}
	if store.Len() != 2 {
		t.Fatalf("expected 2 entries, got %d", store.Len())
	}

	got0, gotS0, err := store.ReplayVerbatim(0)
	if err != nil {
		t.Fatalf("replay 0: %v", err)
	}
	if !bytes.Equal(got0, p0) {
		t.Fatalf("payload 0 mismatch: got %q want %q", got0, p0)
	}
	if len(gotS0) != 1 || gotS0[0].ISL != 12 || gotS0[0].DelayMS != 4.5 {
		t.Fatalf("scalar 0 mismatch: %+v", gotS0)
	}

	got1, gotS1, err := store.ReplayVerbatim(1)
	if err != nil {
		t.Fatalf("replay 1: %v", err)
	}
	if !bytes.Equal(got1, p1) {
		t.Fatalf("payload 1 mismatch: got %x want %x", got1, p1)
	}
	if len(gotS1) != 1 || gotS1[0].Extras["temp"] != 0.2 {
		t.Fatalf("scalar 1 mismatch: %+v", gotS1)
	}

	if _, _, err := store.ReplayVerbatim(2); !errors.Is(err, ErrDatasetOutOfRange) {
		t.Fatalf("expected ErrDatasetOutOfRange, got %v", err)
	}
}

func TestAIPerfData3RejectsCorruptIndex(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "dataset.dat"), []byte("abc"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "index.dat"), []byte(`{"format":"PAYLOAD_BYTES","entries":[{"id":"bad","offset":2,"length":5}]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenZeroCopyDatasetStore(dir); !errors.Is(err, ErrDatasetCorruptIndex) {
		t.Fatalf("expected ErrDatasetCorruptIndex, got %v", err)
	}
}
