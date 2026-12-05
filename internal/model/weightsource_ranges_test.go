package model

import (
	"bytes"
	"errors"
	"io"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
)

func makeGGUFLikeBlob(size int) []byte {
	b := make([]byte, size)
	for i := range b {
		b[i] = byte((i*31 + 7) & 0xff)
	}
	return b
}

func tensorSpans(dst []byte) []Range {
	sizes := []int{4, 64, 1, 4096, 17, 1024, 333}
	var ranges []Range
	off := 0
	for _, sz := range sizes {
		if off >= len(dst) {
			break
		}
		if off+sz > len(dst) {
			sz = len(dst) - off
		}
		ranges = append(ranges, Range{Offset: int64(off), Dst: dst[off : off+sz]})
		off += sz
	}
	if off < len(dst) {
		ranges = append(ranges, Range{Offset: int64(off), Dst: dst[off:]})
	}
	return ranges
}

func readRangesSequential(src io.ReaderAt, ranges []Range) error {
	for _, r := range ranges {
		if _, err := src.ReadAt(r.Dst, r.Offset); err != nil {
			return err
		}
	}
	return nil
}

func TestReadRangesMatchesSequential(t *testing.T) {
	const size = 5559
	blob := makeGGUFLikeBlob(size)

	memSrc := bytes.NewReader(blob)

	dir := t.TempDir()
	path := filepath.Join(dir, "weights.bin")
	if err := os.WriteFile(path, blob, 0o644); err != nil {
		t.Fatalf("write temp blob: %v", err)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatalf("open temp blob: %v", err)
	}
	defer f.Close()

	for _, tc := range []struct {
		name string
		src  io.ReaderAt
	}{
		{"memory", memSrc},
		{"tempfile", f},
	} {
		t.Run(tc.name, func(t *testing.T) {
			seqOut := make([]byte, size)
			if err := readRangesSequential(tc.src, tensorSpans(seqOut)); err != nil {
				t.Fatalf("sequential read: %v", err)
			}
			if !bytes.Equal(seqOut, blob) {
				t.Fatalf("sequential read did not reconstruct the blob")
			}

			for _, p := range []int{1, 2, 4, 8, 64} {
				parOut := make([]byte, size)
				if err := ReadRanges(tc.src, tensorSpans(parOut), p); err != nil {
					t.Fatalf("ReadRanges(parallelism=%d): %v", p, err)
				}
				if !bytes.Equal(parOut, seqOut) {
					t.Fatalf("parallelism=%d produced bytes differing from the sequential read", p)
				}
			}
		})
	}
}

func TestReadRangesEmptyIsNoop(t *testing.T) {
	if err := ReadRanges(bytes.NewReader([]byte("x")), nil, 4); err != nil {
		t.Fatalf("empty ranges should be a no-op success, got %v", err)
	}
}

type failAtReader struct {
	blob   []byte
	failAt int64 // fail the failAt-th ReadAt call (1-based)
	calls  int64 // atomic
	boom   error
}

func (f *failAtReader) ReadAt(p []byte, off int64) (int, error) {
	n := atomic.AddInt64(&f.calls, 1)
	if n == f.failAt {
		return 0, f.boom
	}
	return bytes.NewReader(f.blob).ReadAt(p, off)
}

func TestReadRangesFirstErrorCancels(t *testing.T) {
	const size = 4096
	blob := makeGGUFLikeBlob(size)
	boom := errors.New("injected range failure")

	fr := &failAtReader{blob: blob, failAt: 3, boom: boom}
	out := make([]byte, size)
	var ranges []Range
	step := size / 10
	for i := 0; i < 10; i++ {
		off := i * step
		end := off + step
		if i == 9 {
			end = size
		}
		ranges = append(ranges, Range{Offset: int64(off), Dst: out[off:end]})
	}

	err := ReadRanges(fr, ranges, 1)
	if err == nil {
		t.Fatalf("expected the injected error to propagate, got nil")
	}
	if !errors.Is(err, boom) {
		t.Fatalf("expected wrapped injected error, got %v", err)
	}
	if got := atomic.LoadInt64(&fr.calls); got != 3 {
		t.Fatalf("first-error-cancel: expected exactly 3 reads (1,2 ok + 3rd fails, rest cancelled), got %d", got)
	}
}

func TestReadRangesConcurrentErrorPropagates(t *testing.T) {
	const size = 8192
	blob := makeGGUFLikeBlob(size)
	boom := errors.New("injected range failure")
	fr := &failAtReader{blob: blob, failAt: 1, boom: boom} // first read served fails

	out := make([]byte, size)
	var ranges []Range
	step := size / 32
	for i := 0; i < 32; i++ {
		off := i * step
		end := off + step
		if i == 31 {
			end = size
		}
		ranges = append(ranges, Range{Offset: int64(off), Dst: out[off:end]})
	}

	if err := ReadRanges(fr, ranges, 8); !errors.Is(err, boom) {
		t.Fatalf("expected injected error to propagate under parallelism=8, got %v", err)
	}
}
