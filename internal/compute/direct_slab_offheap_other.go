//go:build !windows && !unix

package compute

import "fmt"

func allocOffHeapSlab(size int64) ([]byte, func() error, error) {
	if size <= 0 {
		return nil, nil, fmt.Errorf("compute: off-heap slab size must be positive, got %d", size)
	}
	return make([]byte, size), nil, nil
}
