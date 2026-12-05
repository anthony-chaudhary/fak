//go:build !(darwin && arm64 && cgo)

package model

func (s *Session) tryDenseQ4KMetalDecodeGraph(id, pos int) ([]float32, bool) { return nil, false }
