//go:build cuda && cgo

package compute

import "sync/atomic"

func cudaHotReloadGraphGenerationNative() uint64 {
	return atomic.LoadUint64(&cudaHRGraphGeneration)
}
