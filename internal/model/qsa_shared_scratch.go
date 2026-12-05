package model

import (
	"errors"
	"fmt"
)

var ErrQSASharedScratchDimension = errors.New("model: qsa shared scratch dimension is invalid")

var ErrQSASharedScratchRow = errors.New("model: qsa shared scratch row out of range")

type QSASharedScratch struct {
	buf   []int32 // the single backing array, rows x width
	rows  int     // max batched tokens
	width int     // per-row elements: indexer budget + compress ratio
}

func NewQSASharedScratch(maxBatchedTokens, indexerBudget, compressRatio int) (*QSASharedScratch, error) {
	if maxBatchedTokens <= 0 || indexerBudget <= 0 || compressRatio < 0 {
		return nil, fmt.Errorf("%w: max_batched_tokens=%d indexer_budget=%d compress_ratio=%d",
			ErrQSASharedScratchDimension, maxBatchedTokens, indexerBudget, compressRatio)
	}
	width := indexerBudget + compressRatio
	return &QSASharedScratch{
		buf:   make([]int32, maxBatchedTokens*width),
		rows:  maxBatchedTokens,
		width: width,
	}, nil
}

// Rows reports the number of batched-token rows the scratch covers.
func (s *QSASharedScratch) Rows() int { return s.rows }

func (s *QSASharedScratch) Width() int { return s.width }

// Len reports the total element count of the shared buffer.
func (s *QSASharedScratch) Len() int { return len(s.buf) }

func (s *QSASharedScratch) LayerView(l int) []int32 {
	if l < 0 {
		return nil
	}
	return s.buf
}

func (s *QSASharedScratch) DrafterView() []int32 { return s.buf }

func (s *QSASharedScratch) Row(i int) ([]int32, error) {
	if i < 0 || i >= s.rows {
		return nil, fmt.Errorf("%w: row=%d rows=%d", ErrQSASharedScratchRow, i, s.rows)
	}
	return s.buf[i*s.width : (i+1)*s.width], nil
}
