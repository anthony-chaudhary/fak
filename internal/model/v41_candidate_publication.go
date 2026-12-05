package model

import "fmt"

type v41CandidateSource struct {
	layer         int
	kvSourceLayer int
	ratio         int
	queryStart    int
	queryEnd      int
}

type v41CandidatePublication struct {
	source  v41CandidateSource
	width   int
	visible []int
	masks   [][]bool
}

func v41SelectCandidateSource(source v41CandidateSource, scores [][]float32, topKBlocks, blockSize, topK, offset int) (*v41CandidatePublication, [][]int32, error) {
	if source.layer < 0 || source.kvSourceLayer < 0 || source.kvSourceLayer > source.layer || source.ratio <= 0 || source.queryStart < 0 || source.queryEnd < source.queryStart || len(scores) == 0 || source.queryEnd-source.queryStart != len(scores) {
		return nil, nil, fmt.Errorf("model: invalid V41 candidate source or query range")
	}
	if source.queryStart > 0 && len(scores) != 1 {
		return nil, nil, fmt.Errorf("model: V41 candidate publication requires initial prefill or single-query decode")
	}
	if topKBlocks <= 0 || blockSize <= 0 || topK < 0 {
		return nil, nil, fmt.Errorf("model: invalid V41 candidate selection budget")
	}
	width := source.queryEnd / source.ratio
	p := &v41CandidatePublication{
		source: source, width: width,
		visible: make([]int, len(scores)),
		masks:   make([][]bool, len(scores)),
	}
	rows := make([][]int32, len(scores))
	for i, logits := range scores {
		if len(logits) != width {
			return nil, nil, fmt.Errorf("model: V41 candidate query %d score width %d, want %d", source.queryStart+i, len(logits), width)
		}
		visible := (source.queryStart + i + 1) / source.ratio
		mask, err := V41SelectCandidateBlocks(logits, visible, topKBlocks, blockSize)
		if err != nil {
			return nil, nil, err
		}
		// Publishing candidate blocks does not restrict the producer's own top-k.
		selected, err := V41SelectIndexRows(logits, visible, topK, offset, nil)
		if err != nil {
			return nil, nil, err
		}
		p.visible[i], p.masks[i], rows[i] = visible, mask, selected
	}
	return p, rows, nil
}

func (p *v41CandidatePublication) mask(position int) ([]bool, bool) {
	if p == nil || position < p.source.queryStart || position-p.source.queryStart >= len(p.masks) {
		return nil, false
	}
	row := p.masks[position-p.source.queryStart]
	out := make([]bool, len(row))
	copy(out, row)
	return out, true
}

func (p *v41CandidatePublication) selectRows(expected v41CandidateSource, layer, position int, scores []float32, topK, offset int) ([]int32, error) {
	if p == nil || p.source != expected {
		return nil, fmt.Errorf("model: V41 candidate source publication missing or mismatched")
	}
	if layer <= p.source.layer {
		return nil, fmt.Errorf("model: V41 candidate consumer layer %d is not after source %d", layer, p.source.layer)
	}
	if position < p.source.queryStart || position-p.source.queryStart >= len(p.masks) {
		return nil, fmt.Errorf("model: V41 candidate query %d is outside the published range", position)
	}
	if len(scores) != p.width {
		return nil, fmt.Errorf("model: V41 candidate consumer score width %d, want %d", len(scores), p.width)
	}
	i := position - p.source.queryStart
	return V41SelectIndexRows(scores, p.visible[i], topK, offset, p.masks[i])
}
