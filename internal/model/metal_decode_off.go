//go:build !(darwin && arm64 && cgo)

package model

func (m *Model) metalDecodeConfig() bool { return false }

func (s *Session) metalDecodeLogitsQ8(id, pos int) []float32 { return nil }
