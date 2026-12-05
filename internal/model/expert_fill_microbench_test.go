package model

import (
	"fmt"
	"io"
	"os"
	"sort"
	"sync"
	"testing"
	"time"
	"unsafe"
)

// fak-test:runtime slow est=8s lane=default

const expertFillStrideBytes = 4_269_056

func expertFillAligned(stride int) []byte {
	const align = 1 << 21
	backing := make([]byte, stride+align)
	base := uintptr(unsafe.Pointer(&backing[0]))
	off := (align - int(base&(align-1))) & (align - 1)
	return backing[off : off+stride]
}

func expertFillPageInStride(f *os.File, off int64, dst []byte) error {
	_, err := f.ReadAt(dst, off)
	return err
}

func expertFillTempSlab(tb testing.TB, nStrides int) (*os.File, int64) {
	tb.Helper()
	f, err := os.CreateTemp(tb.TempDir(), "expert-fill-*.slab")
	if err != nil {
		tb.Fatal(err)
	}
	chunk := make([]byte, 1<<20)
	for i := range chunk {
		chunk[i] = byte(i)
	}
	for i := 0; i < nStrides; i++ {
		remaining := int64(expertFillStrideBytes)
		for remaining > 0 {
			n := int64(len(chunk))
			if n > remaining {
				n = remaining
			}
			if _, err := f.Write(chunk[:n]); err != nil {
				f.Close()
				tb.Fatal(err)
			}
			remaining -= n
		}
	}
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		f.Close()
		tb.Fatal(err)
	}
	info, err := f.Stat()
	if err != nil {
		f.Close()
		tb.Fatal(err)
	}
	return f, info.Size()
}

func expertFillAscendingOffsets(nStrides int) []int64 {
	offs := make([]int64, nStrides)
	for i := range offs {
		offs[i] = int64(i) * expertFillStrideBytes
	}
	return offs
}

func expertFillGBps(bytes int64, d time.Duration) float64 {
	return float64(bytes) / d.Seconds() / 1e9
}

func BenchmarkExpertFillPageInSerial(b *testing.B) {
	const strides = 24
	f, _ := expertFillTempSlab(b, strides)
	defer f.Close()
	offs := expertFillAscendingOffsets(strides)
	dst := expertFillAligned(expertFillStrideBytes)
	b.SetBytes(int64(strides * expertFillStrideBytes))
	b.ResetTimer()
	for n := 0; n < b.N; n++ {
		for _, off := range offs {
			if err := expertFillPageInStride(f, off, dst); err != nil {
				b.Fatal(err)
			}
		}
	}
}

func BenchmarkExpertFillPageInSortedPool(b *testing.B) {
	const strides = 24
	f, _ := expertFillTempSlab(b, strides)
	defer f.Close()
	offs := expertFillAscendingOffsets(strides)
	b.SetBytes(int64(strides * expertFillStrideBytes))
	b.ResetTimer()
	for n := 0; n < b.N; n++ {
		if err := expertFillSortedPool(f, offs, fakExpertPrefetchWorkers); err != nil {
			b.Fatal(err)
		}
	}
}

func expertFillSortedPool(f *os.File, offs []int64, workers int) error {
	if workers < 1 {
		workers = 1
	}
	jobs := make(chan int64, len(offs))
	var (
		wg   sync.WaitGroup
		mu   sync.Mutex
		werr error
	)
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			dst := expertFillAligned(expertFillStrideBytes)
			for off := range jobs {
				if err := expertFillPageInStride(f, off, dst); err != nil {
					mu.Lock()
					if werr == nil {
						werr = err
					}
					mu.Unlock()
				}
			}
		}()
	}
	for _, off := range offs {
		jobs <- off
	}
	close(jobs)
	wg.Wait()
	return werr
}

// fak-test:runtime medium est=2s lane=default
func TestExpertFillMicrobenchReceiptLine(t *testing.T) {
	const strides = 16
	f, _ := expertFillTempSlab(t, strides)
	defer f.Close()
	total := int64(strides * expertFillStrideBytes)
	offs := expertFillAscendingOffsets(strides)

	dst := expertFillAligned(expertFillStrideBytes)
	start := time.Now()
	for _, off := range offs {
		if err := expertFillPageInStride(f, off, dst); err != nil {
			t.Fatal(err)
		}
	}
	serial := time.Since(start)

	start = time.Now()
	if err := expertFillSortedPool(f, offs, fakExpertPrefetchWorkers); err != nil {
		t.Fatal(err)
	}
	pool := time.Since(start)

	if len(dst) != expertFillStrideBytes || uintptr(unsafe.Pointer(&dst[0]))%(1<<21) != 0 {
		t.Fatalf("microbench destination is not %d-byte aligned", 1<<21)
	}
	fmt.Printf("expert-fill-microbench mode=sorted-pool workers=%d strides=%d stride_bytes=%d gbps=%.3f ms_per_stride=%.3f serial_gbps=%.3f\n",
		fakExpertPrefetchWorkers, strides, expertFillStrideBytes, expertFillGBps(total, pool),
		pool.Seconds()*1000/float64(strides), expertFillGBps(total, serial))
}

// fak-test:runtime fast est=100ms lane=default
func TestExpertFillOrderingIsDeterministic(t *testing.T) {
	offs := expertFillAscendingOffsets(24)
	if !sort.SliceIsSorted(offs, func(i, j int) bool { return offs[i] < offs[j] }) {
		t.Fatal("expert fill offsets are not ascending")
	}
}
