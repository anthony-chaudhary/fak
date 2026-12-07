package compute

import "sync/atomic"

var cudaHRGraphGenTestBump atomic.Uint64

func CUDAHotReloadGraphGeneration() uint64 {
	return cudaHotReloadGraphGenerationNative() + cudaHRGraphGenTestBump.Load()
}

func BumpCUDAHotReloadGraphGenerationForTest() (uint64, func()) {
	bump := cudaHRGraphGenTestBump.Add(1)
	return cudaHotReloadGraphGenerationNative() + bump, func() {
		cudaHRGraphGenTestBump.Add(^uint64(0))
	}
}
