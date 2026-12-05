package model

import (
	"fmt"
	"io"
	"sync"
	"sync/atomic"
)

type Range struct {
	Offset int64  // byte offset of the span within the source
	Dst    []byte // destination; exactly len(Dst) bytes are read at Offset
}

func ReadRanges(src io.ReaderAt, ranges []Range, parallelism int) error {
	n := len(ranges)
	if n == 0 {
		return nil
	}
	if parallelism < 1 {
		parallelism = 1
	}
	if parallelism > n {
		parallelism = n
	}

	var (
		cursor   int64
		firstErr error
		errOnce  sync.Once
		abort    = make(chan struct{})
		wg       sync.WaitGroup
	)
	fail := func(err error) {
		errOnce.Do(func() {
			firstErr = err
			close(abort)
		})
	}

	wg.Add(parallelism)
	for w := 0; w < parallelism; w++ {
		go func() {
			defer wg.Done()
			for {
				select {
				case <-abort:
					return
				default:
				}
				i := atomic.AddInt64(&cursor, 1) - 1
				if i >= int64(n) {
					return
				}
				r := ranges[i]
				got, err := src.ReadAt(r.Dst, r.Offset)
				if got == len(r.Dst) && err == io.EOF {
					err = nil
				}
				if err != nil {
					fail(fmt.Errorf("model: ReadRanges: read %d bytes at offset %d: %w", len(r.Dst), r.Offset, err))
					return
				}
				if got != len(r.Dst) {
					fail(fmt.Errorf("model: ReadRanges: short read at offset %d: got %d of %d bytes", r.Offset, got, len(r.Dst)))
					return
				}
			}
		}()
	}
	wg.Wait()
	return firstErr
}
