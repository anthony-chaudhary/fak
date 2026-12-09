//go:build linux

package v41offload

import (
	"fmt"
	"os"
	"syscall"
)

func openShardFile(path string, requireDirect bool, allowFallback bool) (*os.File, bool, error) {
	f, err := os.OpenFile(path, os.O_RDONLY|syscall.O_DIRECT, 0)
	if err == nil {
		return f, true, nil
	}
	if requireDirect && !allowFallback {
		return nil, false, fmt.Errorf("%w: %s: %v", ErrDirectIORequired, path, err)
	}
	f, ferr := os.OpenFile(path, os.O_RDONLY, 0)
	if ferr != nil {
		return nil, false, ferr
	}
	return f, false, nil
}
