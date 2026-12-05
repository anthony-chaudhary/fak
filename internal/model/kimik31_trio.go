package model

import (
	"errors"
	"fmt"
	"math"
)

// ErrKimiK31TrioGeometry marks an invalid paged-indexer host contract.
var ErrKimiK31TrioGeometry = errors.New("model: kimi-k31 trio indexer geometry")

func KimiK31TrioPagedTopK(scores []float32, seqLen, topK, pageSize int, pageTable []int) ([]int, error) {
	if seqLen < 0 || seqLen > len(scores) || topK <= 0 || pageSize <= 0 {
		return nil, fmt.Errorf("%w: sequence, top-k or page size", ErrKimiK31TrioGeometry)
	}
	pages := seqLen / pageSize
	if seqLen%pageSize != 0 {
		pages++
	}
	if len(pageTable) < pages {
		return nil, fmt.Errorf("%w: missing page entries", ErrKimiK31TrioGeometry)
	}
	// Validate the entire visible page table before returning any output.
	maxInt := int(^uint(0) >> 1)
	for page := 0; page < pages; page++ {
		lastOffset := pageSize - 1
		if page == pages-1 && seqLen%pageSize != 0 {
			lastOffset = seqLen%pageSize - 1
		}
		physical := pageTable[page]
		if physical < 0 || physical > (maxInt-lastOffset)/pageSize {
			return nil, fmt.Errorf("%w: physical page %d", ErrKimiK31TrioGeometry, page)
		}
	}
	for _, score := range scores[:seqLen] {
		if math.IsNaN(float64(score)) {
			return nil, fmt.Errorf("%w: NaN score", ErrKimiK31TrioGeometry)
		}
	}
	selected := SelectKimiK31DSATopK(scores[:seqLen], topK)
	out := make([]int, topK)
	for i := range out {
		out[i] = -1
	}
	for i, logical := range selected {
		out[i] = pageTable[logical/pageSize]*pageSize + logical%pageSize
	}
	return out, nil
}

type KimiK31TrioRequirements struct {
	Architecture string
	SparseMLA    bool
	TopKIndexer  bool
}

func KimiK31TrioDescriptor() KimiK31TrioRequirements {
	return KimiK31TrioRequirements{Architecture: "kimik31", SparseMLA: true, TopKIndexer: true}
}

// ErrKimiK31TrioBackend marks unavailable bring-up capabilities.
var ErrKimiK31TrioBackend = errors.New("model: kimi-k31 trio backend unavailable")

func SelectKimiK31TrioBackend(architecture string, sparseMLA, topKIndexer bool) (KimiK31TrioRequirements, error) {
	required := KimiK31TrioDescriptor()
	if architecture != required.Architecture {
		return KimiK31TrioRequirements{}, fmt.Errorf("%w: architecture %q", ErrKimiK31TrioBackend, architecture)
	}
	if !sparseMLA {
		return KimiK31TrioRequirements{}, fmt.Errorf("%w: sparse MLA", ErrKimiK31TrioBackend)
	}
	if !topKIndexer {
		return KimiK31TrioRequirements{}, fmt.Errorf("%w: top-k indexer", ErrKimiK31TrioBackend)
	}
	return required, nil
}

func KimiK31TrioRawTopK(scores []float32, seqLen, topK int) ([]int, error) {
	if seqLen < 0 || seqLen > len(scores) || topK <= 0 {
		return nil, fmt.Errorf("%w: sequence or top-k", ErrKimiK31TrioGeometry)
	}
	for _, score := range scores[:seqLen] {
		if math.IsNaN(float64(score)) {
			return nil, fmt.Errorf("%w: NaN score", ErrKimiK31TrioGeometry)
		}
	}
	selected := SelectKimiK31DSATopK(scores[:seqLen], topK)
	out := make([]int, topK)
	for i := range out {
		out[i] = -1
	}
	for i, logical := range selected {
		out[i] = logical
	}
	return out, nil
}

func KimiK31TrioPagedTopKRows(scores [][]float32, seqLens []int, pageTables [][]int, pageSize, topK int) ([][]int, error) {
	batch := len(scores)
	if batch != len(seqLens) || batch != len(pageTables) {
		return nil, fmt.Errorf("%w: batch shape %d/%d/%d", ErrKimiK31TrioGeometry, batch, len(seqLens), len(pageTables))
	}
	if topK <= 0 || pageSize <= 0 {
		return nil, fmt.Errorf("%w: top-k or page size", ErrKimiK31TrioGeometry)
	}
	out := make([][]int, batch)
	for b := range scores {
		row, err := KimiK31TrioPagedTopK(scores[b], seqLens[b], topK, pageSize, pageTables[b])
		if err != nil {
			return nil, fmt.Errorf("row %d: %w", b, err)
		}
		out[b] = row
	}
	return out, nil
}
