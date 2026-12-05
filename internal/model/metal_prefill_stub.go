//go:build !(darwin && arm64 && cgo)

package model

func (s *Session) prefillBatchedMetal(ids []int) []float32 {
	panic("model: Metal prefill not compiled in (requires darwin/arm64 with cgo)")
}

// PrepareMetalResidency reports that no Metal residency work is available in the non-Metal build.
func (m *Model) PrepareMetalResidency(q4k bool) bool { return false }
