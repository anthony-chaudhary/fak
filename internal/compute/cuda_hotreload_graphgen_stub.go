//go:build !cuda || !cgo

package compute

func cudaHotReloadGraphGenerationNative() uint64 {
	return 0
}
