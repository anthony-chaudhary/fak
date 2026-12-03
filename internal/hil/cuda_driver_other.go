//go:build !(darwin && arm64 && cgo) && !windows && !(linux && cgo)

package hil

import (
	"fmt"
	"runtime"
)

func openCUDADriver() (cudaDriver, error) {
	return nil, fmt.Errorf("CUDA driver API dynamic loading requires CGo on %s", runtime.GOOS)
}
