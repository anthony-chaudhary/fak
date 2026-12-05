package model

import (
	"fmt"
	"math"
)

type V41EngramLayout struct {
	TokenMap        []uint32
	CompressedVocab uint32
	PadID           uint32
	Rows            []uint32
	Multipliers     [][]uint64
	Primes          [][]uint32
	MaxNgramSize    int
	HeadsPerNgram   int
}

type V41EngramHashState struct {
	layout V41EngramLayout
	tail   []int64
}

func NewV41EngramHashState(layout V41EngramLayout) (*V41EngramHashState, error) {
	if err := layout.validate(); err != nil {
		return nil, err
	}
	layout = cloneV41EngramLayout(layout)
	s := &V41EngramHashState{layout: layout, tail: make([]int64, layout.MaxNgramSize-1)}
	for i := range s.tail {
		s.tail[i] = -1
	}
	return s, nil
}

// Clone returns an independent snapshot suitable for retry or branch decoding.
func (s *V41EngramHashState) Clone() *V41EngramHashState {
	if s == nil {
		return nil
	}
	out := &V41EngramHashState{layout: s.layout, tail: append([]int64(nil), s.tail...)}
	return out
}

func cloneV41EngramLayout(in V41EngramLayout) V41EngramLayout {
	out := in
	out.TokenMap = append([]uint32(nil), in.TokenMap...)
	out.Rows = append([]uint32(nil), in.Rows...)
	out.Multipliers = make([][]uint64, len(in.Multipliers))
	out.Primes = make([][]uint32, len(in.Primes))
	for i := range in.Multipliers {
		out.Multipliers[i] = append([]uint64(nil), in.Multipliers[i]...)
	}
	for i := range in.Primes {
		out.Primes[i] = append([]uint32(nil), in.Primes[i]...)
	}
	return out
}

func (l V41EngramLayout) validate() error {
	if len(l.TokenMap) == 0 || l.CompressedVocab == 0 || l.PadID >= l.CompressedVocab {
		return fmt.Errorf("model: invalid V4.1 Engram token map geometry")
	}
	if l.MaxNgramSize < 2 || l.HeadsPerNgram <= 0 || len(l.Rows) == 0 ||
		len(l.Multipliers) != len(l.Rows) || len(l.Primes) != len(l.Rows) {
		return fmt.Errorf("model: invalid V4.1 Engram hash geometry")
	}
	if l.MaxNgramSize-1 > math.MaxInt/l.HeadsPerNgram {
		return fmt.Errorf("model: V4.1 Engram column geometry overflows")
	}
	wantCols := (l.MaxNgramSize - 1) * l.HeadsPerNgram
	for _, id := range l.TokenMap {
		if id >= l.CompressedVocab {
			return fmt.Errorf("model: V4.1 Engram token map value %d out of range", id)
		}
	}
	for layer := range l.Rows {
		if len(l.Multipliers[layer]) != l.MaxNgramSize || len(l.Primes[layer]) != wantCols {
			return fmt.Errorf("model: invalid V4.1 Engram layer %d geometry", layer)
		}
		var rows uint64
		for _, multiplier := range l.Multipliers[layer] {
			if multiplier&1 == 0 || multiplier > uint64(math.MaxInt64)/uint64(l.CompressedVocab) {
				return fmt.Errorf("model: invalid V4.1 Engram multiplier at layer %d", layer)
			}
		}
		for _, prime := range l.Primes[layer] {
			if prime < 2 {
				return fmt.Errorf("model: invalid V4.1 Engram prime at layer %d", layer)
			}
			rows += uint64(prime)
		}
		if rows != uint64(l.Rows[layer]) {
			return fmt.Errorf("model: V4.1 Engram layer %d rows=%d want %d", layer, l.Rows[layer], rows)
		}
	}
	return nil
}

func (s *V41EngramHashState) Hash(tokens []int, mask []bool) ([]uint32, error) {
	if s == nil {
		return nil, fmt.Errorf("model: nil V4.1 Engram hash state")
	}
	return s.hashLayers(tokens, mask, 0, len(s.layout.Rows))
}

func (s *V41EngramHashState) hashLayers(tokens []int, mask []bool, first, end int) ([]uint32, error) {
	layout := s.layout
	if mask != nil && len(mask) != len(tokens) {
		return nil, fmt.Errorf("model: V4.1 Engram mask length %d != token length %d", len(mask), len(tokens))
	}
	for _, token := range tokens {
		if token < 0 || token >= len(layout.TokenMap) {
			return nil, fmt.Errorf("model: V4.1 Engram token %d out of range", token)
		}
	}

	if first < 0 || first >= end || end > len(layout.Rows) {
		return nil, fmt.Errorf("model: invalid V4.1 Engram hash layer range [%d,%d)", first, end)
	}

	cols := (layout.MaxNgramSize - 1) * layout.HeadsPerNgram
	layers := end - first
	if len(tokens) > math.MaxInt/layers || len(tokens)*layers > math.MaxInt/cols {
		return nil, fmt.Errorf("model: V4.1 Engram output geometry overflows")
	}
	out := make([]uint32, 0, len(tokens)*layers*cols)
	for pos, token := range tokens {
		current := int64(layout.TokenMap[token])
		if mask != nil && !mask[pos] {
			current = -1
		}
		ids := make([]uint32, layout.MaxNgramSize)
		blocked := false
		for shift := range ids {
			id := current
			if shift > 0 {
				id = s.tail[shift-1]
			}
			blocked = blocked || id < 0
			if blocked {
				ids[shift] = layout.PadID
			} else {
				ids[shift] = uint32(id)
			}
		}
		for layer := first; layer < end; layer++ {
			hash := uint64(ids[0]) * layout.Multipliers[layer][0]
			var offset uint64
			for ngram := 1; ngram < layout.MaxNgramSize; ngram++ {
				hash ^= uint64(ids[ngram]) * layout.Multipliers[layer][ngram]
				for head := 0; head < layout.HeadsPerNgram; head++ {
					col := (ngram-1)*layout.HeadsPerNgram + head
					prime := uint64(layout.Primes[layer][col])
					out = append(out, uint32(hash%prime+offset))
					offset += prime
				}
			}
		}
		copy(s.tail[1:], s.tail[:len(s.tail)-1])
		s.tail[0] = current
	}
	return out, nil
}

func GatherV41EngramRows(caches []*V41EngramRowCache, rows []uint32, columnsPerLayer int) ([][]byte, error) {
	if len(caches) == 0 || columnsPerLayer <= 0 || columnsPerLayer > math.MaxInt/len(caches) {
		return nil, fmt.Errorf("model: invalid V4.1 Engram row gather geometry")
	}
	stride := len(caches) * columnsPerLayer
	if len(rows)%stride != 0 {
		return nil, fmt.Errorf("model: invalid V4.1 Engram row gather geometry")
	}
	for layer, cache := range caches {
		if err := cache.validateGatherGeometry(); err != nil {
			return nil, fmt.Errorf("model: gather V4.1 Engram layer %d: %w", layer, err)
		}
	}
	for i, row := range rows {
		layer := i % stride / columnsPerLayer
		if uint64(row) >= uint64(caches[layer].opts.TableRows) {
			return nil, &V41EngramStreamError{Kind: V41EngramStreamOutOfBounds, Row: int(row),
				Err: fmt.Errorf("gather layer %d row outside [0,%d)", layer, caches[layer].opts.TableRows)}
		}
	}
	out := make([][]byte, len(rows))
	for layer, cache := range caches {
		layerRows := make([]uint32, 0, len(rows)/len(caches))
		for token := 0; token < len(rows)/stride; token++ {
			lo := token*stride + layer*columnsPerLayer
			layerRows = append(layerRows, rows[lo:lo+columnsPerLayer]...)
		}
		gathered, err := cache.gatherKnownRows(layerRows)
		if err != nil {
			return nil, fmt.Errorf("model: gather V4.1 Engram layer %d: %w", layer, err)
		}
		for token := 0; token < len(rows)/stride; token++ {
			lo := token*stride + layer*columnsPerLayer
			copy(out[lo:lo+columnsPerLayer], gathered[token*columnsPerLayer:(token+1)*columnsPerLayer])
		}
	}
	return out, nil
}
