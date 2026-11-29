//go:build unix

package compute

import (
	"fmt"
	"sync"
	"syscall"
)

func allocOffHeapSlab(size int64) ([]byte, func() error, error) {
	if size <= 0 {
		return nil, nil, fmt.Errorf("compute: off-heap slab size must be positive, got %d", size)
	}
	buf, err := syscall.Mmap(-1, 0, int(size), syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANON)
	if err != nil {
		return nil, nil, fmt.Errorf("compute: mmap(%d) failed: %w", size, err)
	}
	var once sync.Once
	var releaseErr error
	release := func() error {
		once.Do(func() {
			if munmapErr := syscall.Munmap(buf); munmapErr != nil {
				releaseErr = fmt.Errorf("compute: munmap(%d) failed: %w", len(buf), munmapErr)
			}
		})
		return releaseErr
	}
	return buf, release, nil
}
