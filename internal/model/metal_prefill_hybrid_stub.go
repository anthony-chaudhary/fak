//go:build !(darwin && arm64 && cgo)

package model

// cgo-free, exactly like metal_prefill_stub.go does for prefillBatchedMetal.
func (s *Session) prefillBatchedMetalQwen35Hybrid(ids []int) []float32 {
	panic("model: Metal hybrid prefill not compiled in (requires darwin/arm64 with cgo)")
}
