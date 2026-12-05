package model

import (
	"errors"
	"fmt"
	"math"
)

const tokenLineageBytesPerPosition = 4

var ErrTokenLineageMismatch = errors.New("model: token lineage mismatch")

type TokenLineageVerification struct {
	Positions     int   `json:"positions"`
	MetadataBytes int64 `json:"metadata_bytes"`
}

type tokenLineage struct {
	ids   []uint32
	fault string
}

func (l *tokenLineage) append(tokenID int) {
	if tokenID < 0 || uint64(tokenID) > math.MaxUint32 {
		if l.fault == "" {
			l.fault = fmt.Sprintf("token id %d is outside exact uint32 representation", tokenID)
		}
		l.ids = append(l.ids, 0)
		return
	}
	l.ids = append(l.ids, uint32(tokenID))
}

func (l *tokenLineage) appendSpan(tokenIDs []int) {
	for _, tokenID := range tokenIDs {
		l.append(tokenID)
	}
}

func (l tokenLineage) clone(extraPositions int) tokenLineage {
	if extraPositions < 0 {
		extraPositions = 0
	}
	return tokenLineage{
		ids:   cloneUint32WithReserve(l.ids, extraPositions),
		fault: l.fault,
	}
}

func (l *tokenLineage) reserve(extraPositions int) {
	if extraPositions <= 0 || cap(l.ids) >= len(l.ids)+extraPositions {
		return
	}
	l.ids = cloneUint32WithReserve(l.ids, extraPositions)
}

func (l *tokenLineage) evict(from, end, residentLen int) {
	if from < 0 || end <= from || from >= len(l.ids) {
		return
	}
	if end > residentLen {
		end = residentLen
	}
	if end > len(l.ids) {
		end = len(l.ids)
	}
	l.ids = append(l.ids[:from], l.ids[end:]...)
}

func (l tokenLineage) metadataBytes() int64 {
	return int64(len(l.ids) * tokenLineageBytesPerPosition)
}

func (l tokenLineage) verify(residentPositions, expected []int) (TokenLineageVerification, error) {
	report := TokenLineageVerification{Positions: len(residentPositions), MetadataBytes: l.metadataBytes()}
	if l.fault != "" {
		return report, fmt.Errorf("%w: %s", ErrTokenLineageMismatch, l.fault)
	}
	if len(l.ids) != len(residentPositions) {
		return report, fmt.Errorf("%w: lineage positions=%d resident positions=%d", ErrTokenLineageMismatch, len(l.ids), len(residentPositions))
	}
	if len(expected) != len(residentPositions) {
		return report, fmt.Errorf("%w: expected tokens=%d resident positions=%d", ErrTokenLineageMismatch, len(expected), len(residentPositions))
	}
	for i, pos := range residentPositions {
		if pos != i {
			return report, fmt.Errorf("%w: resident index %d carries position %d", ErrTokenLineageMismatch, i, pos)
		}
		want := expected[i]
		if want < 0 || uint64(want) > math.MaxUint32 || l.ids[i] != uint32(want) {
			return report, fmt.Errorf("%w: position %d token=%d expected=%d", ErrTokenLineageMismatch, i, l.ids[i], want)
		}
	}
	return report, nil
}

func cloneUint32WithReserve(src []uint32, extra int) []uint32 {
	dst := make([]uint32, len(src), len(src)+extra)
	copy(dst, src)
	return dst
}

func (c *KVCache) appendPosition(pos, tokenID int) {
	c.pos = append(c.pos, pos)
	c.lineage.append(tokenID)
}

func (s *Session) beginHALTokenLineageWrite(tokenIDs []int) func() {
	if s == nil || s.halKV == nil {
		return func() {}
	}
	halKV := s.halKV
	before := halKV.Len()
	return func() {
		after := halKV.Len()
		if after < before {
			if s.halLineage.fault == "" {
				s.halLineage.fault = fmt.Sprintf("HAL write reduced resident length from %d to %d", before, after)
			}
			return
		}
		added := after - before
		if added == 0 {
			return
		}
		if len(s.halLineage.ids) != before && s.halLineage.fault == "" {
			s.halLineage.fault = fmt.Sprintf("HAL write began at resident position %d with %d lineage positions", before, len(s.halLineage.ids))
		}
		if added > len(tokenIDs) {
			if s.halLineage.fault == "" {
				s.halLineage.fault = fmt.Sprintf("HAL write added %d positions for %d token ids", added, len(tokenIDs))
			}
			added = len(tokenIDs)
		}
		s.halLineage.appendSpan(tokenIDs[:added])
	}
}

func (s *Session) evictKV(from, n int) int {
	scope := s.beginBackendExecution()
	defer scope.finish()
	return s.evictKVOwned(from, n)
}

func (s *Session) evictKVOwned(from, n int) int {
	if s == nil {
		return 0
	}
	if s.Backend == nil || s.halKV == nil {
		return s.Cache.Evict(from, n)
	}
	residentLen := s.halKV.Len()
	removed := s.halKV.Evict(from, n)
	s.halLineage.evict(from, from+removed, residentLen)
	return removed
}

func (s *Session) VerifyTokenLineage(expected []int) (TokenLineageVerification, error) {
	if s == nil {
		return TokenLineageVerification{}, fmt.Errorf("%w: nil session", ErrTokenLineageMismatch)
	}
	s.cacheGeometryMu.RLock()
	defer s.cacheGeometryMu.RUnlock()
	if s.Backend != nil {
		if s.halKV == nil {
			return TokenLineageVerification{}, fmt.Errorf("%w: backend session has no KV store", ErrTokenLineageMismatch)
		}
		return s.halLineage.verify(s.halKV.Pos(), expected)
	}
	if s.Cache == nil {
		return TokenLineageVerification{}, fmt.Errorf("%w: session has no host KV cache", ErrTokenLineageMismatch)
	}
	return s.Cache.lineage.verify(s.Cache.pos, expected)
}

func (s *Session) RestoreTokenLineage(history []int) (TokenLineageVerification, error) {
	if s == nil {
		return TokenLineageVerification{}, fmt.Errorf("%w: nil session", ErrTokenLineageMismatch)
	}
	s.cacheGeometryMu.Lock()
	defer s.cacheGeometryMu.Unlock()

	candidate := tokenLineage{}
	candidate.appendSpan(history)
	if s.Backend != nil {
		if s.halKV == nil {
			return TokenLineageVerification{}, fmt.Errorf("%w: backend session has no KV store", ErrTokenLineageMismatch)
		}
		report, err := candidate.verify(s.halKV.Pos(), history)
		if err != nil {
			return report, err
		}
		s.halLineage = candidate
		return report, nil
	}
	if s.Cache == nil {
		return TokenLineageVerification{}, fmt.Errorf("%w: session has no host KV cache", ErrTokenLineageMismatch)
	}
	report, err := candidate.verify(s.Cache.pos, history)
	if err != nil {
		return report, err
	}
	s.Cache.lineage = candidate
	return report, nil
}

func (s *Session) TokenLineageMetadataBytes() int64 {
	if s == nil {
		return 0
	}
	s.cacheGeometryMu.RLock()
	defer s.cacheGeometryMu.RUnlock()
	if s.Backend != nil {
		return s.halLineage.metadataBytes()
	}
	if s.Cache == nil {
		return 0
	}
	return s.Cache.lineage.metadataBytes()
}
