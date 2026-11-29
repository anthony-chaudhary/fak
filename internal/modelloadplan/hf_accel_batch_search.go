// SPDX-License-Identifier: Apache-2.0

package modelloadplan

import (
	"errors"
	"fmt"
	"math"
)

// ErrOutOfMemory is the typed sentinel for recoverable device or host OOM conditions.
var ErrOutOfMemory = errors.New("modelloadplan: out of memory")

// ErrBatchSearchExhausted indicates the executable batch search hit its retry or floor bound.
var ErrBatchSearchExhausted = errors.New("modelloadplan: executable batch search exhausted")

// ShouldReduceBatchSize is the single retry-vs-propagate decision point for batch search.
// It matches typed ErrOutOfMemory errors via errors.Is rather than brittle string matching.
func ShouldReduceBatchSize(err error) bool {
	return err != nil && errors.Is(err, ErrOutOfMemory)
}

// BatchSearchConfig bounds the OOM-reactive executable batch search.
type BatchSearchConfig struct {
	StartingBatchSize int
	MinBatchSize      int
	MaxTrials         int
	ShrinkFactor      float64
	Reducer           func(batchSize int) int
	ReleaseMemory     func()
}

// BatchSearchReceipt records the bounded search outcome and trial history.
type BatchSearchReceipt struct {
	SelectedBatchSize int
	Trials            int
	TriedSizes        []int
	OOMCount          int
}

// FindExecutableBatchSize probes decreasing batch sizes on ErrOutOfMemory up to MaxTrials,
// returning a tuner receipt. Non-OOM errors propagate immediately without shrinking.
func FindExecutableBatchSize(cfg BatchSearchConfig, fn func(batchSize int) error) (BatchSearchReceipt, error) {
	if fn == nil {
		return BatchSearchReceipt{}, errors.New("modelloadplan: batch probe callback is required")
	}
	if cfg.StartingBatchSize <= 0 {
		return BatchSearchReceipt{}, fmt.Errorf("modelloadplan: starting batch size %d must be > 0", cfg.StartingBatchSize)
	}
	if cfg.MinBatchSize <= 0 {
		cfg.MinBatchSize = 1
	}
	if cfg.MinBatchSize > cfg.StartingBatchSize {
		return BatchSearchReceipt{}, fmt.Errorf("modelloadplan: min batch size %d exceeds starting %d", cfg.MinBatchSize, cfg.StartingBatchSize)
	}
	if cfg.MaxTrials <= 0 {
		cfg.MaxTrials = 16
	}
	if cfg.ShrinkFactor <= 0 || cfg.ShrinkFactor >= 1 {
		cfg.ShrinkFactor = 0.9
	}
	reducer := cfg.Reducer
	if reducer == nil {
		reducer = func(bs int) int {
			next := int(math.Floor(float64(bs) * cfg.ShrinkFactor))
			if next >= bs {
				next = bs - 1
			}
			return next
		}
	}

	var receipt BatchSearchReceipt
	bs := cfg.StartingBatchSize
	for trial := 0; trial < cfg.MaxTrials; trial++ {
		if bs < cfg.MinBatchSize {
			return receipt, fmt.Errorf("%w: batch size %d below floor %d", ErrBatchSearchExhausted, bs, cfg.MinBatchSize)
		}
		receipt.Trials++
		receipt.TriedSizes = append(receipt.TriedSizes, bs)

		err := fn(bs)
		if err == nil {
			receipt.SelectedBatchSize = bs
			return receipt, nil
		}
		if !ShouldReduceBatchSize(err) {
			return receipt, err
		}
		receipt.OOMCount++
		if cfg.ReleaseMemory != nil {
			cfg.ReleaseMemory()
		}
		bs = reducer(bs)
	}
	return receipt, fmt.Errorf("%w: reached max trials %d", ErrBatchSearchExhausted, cfg.MaxTrials)
}
