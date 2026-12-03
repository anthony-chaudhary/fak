package mtpbench

import (
	"errors"
	"fmt"
	"slices"
)

var (
	// ErrEmptyAcceptanceVector is returned when an acceptance-length vector has no cycles.
	ErrEmptyAcceptanceVector = errors.New("mtpbench: acceptance vector has no cycles")
	// ErrAcceptanceSumMismatch is returned when sum(accept_lengths) != emitted_tokens.
	ErrAcceptanceSumMismatch = errors.New("mtpbench: acceptance vector sum does not equal emitted tokens")
	// ErrInvalidAcceptanceLength is returned when a cycle acceptance length is negative or exceeds MaxDepth.
	ErrInvalidAcceptanceLength = errors.New("mtpbench: invalid cycle acceptance length")
)

// AcceptanceVector records per-cycle acceptance lengths alongside the total
// emitted token count. Unlike fixed ngram-3 validators, MaxDepth is optional
// (0 means unbounded) so arbitrary speculative depths are supported.
type AcceptanceVector struct {
	AcceptLengths []int `json:"accept_lengths"`
	EmittedTokens int   `json:"emitted_tokens"`
	MaxDepth      int   `json:"max_depth,omitempty"`
}

// AcceptanceSummary summarizes a validated AcceptanceVector.
type AcceptanceSummary struct {
	Cycles        int         `json:"cycles"`
	EmittedTokens int         `json:"emitted_tokens"`
	Mean          float64     `json:"mean"`
	Min           int         `json:"min"`
	Max           int         `json:"max"`
	Histogram     map[int]int `json:"histogram"`
}

// Validate enforces that the acceptance vector is non-empty, every cycle
// length is within bounds, and sum(AcceptLengths) == EmittedTokens.
func (v AcceptanceVector) Validate() error {
	if len(v.AcceptLengths) == 0 {
		return ErrEmptyAcceptanceVector
	}
	if v.MaxDepth < 0 {
		return fmt.Errorf("%w: max_depth %d must be non-negative", ErrInvalidAcceptanceLength, v.MaxDepth)
	}
	if v.EmittedTokens < 0 {
		return fmt.Errorf("%w: emitted_tokens %d must be non-negative", ErrAcceptanceSumMismatch, v.EmittedTokens)
	}

	sum := 0
	for i, n := range v.AcceptLengths {
		if n < 0 {
			return fmt.Errorf("%w: cycle %d has negative length %d", ErrInvalidAcceptanceLength, i, n)
		}
		if v.MaxDepth > 0 && n > v.MaxDepth {
			return fmt.Errorf("%w: cycle %d length %d exceeds max_depth %d", ErrInvalidAcceptanceLength, i, n, v.MaxDepth)
		}
		sum += n
	}

	if sum != v.EmittedTokens {
		return fmt.Errorf("%w: sum(accept_lengths)=%d != emitted_tokens=%d", ErrAcceptanceSumMismatch, sum, v.EmittedTokens)
	}
	return nil
}

// SummarizeAcceptanceVector validates v and computes per-cycle distribution metrics.
func SummarizeAcceptanceVector(v AcceptanceVector) (AcceptanceSummary, error) {
	if err := v.Validate(); err != nil {
		return AcceptanceSummary{}, err
	}

	hist := make(map[int]int)
	minLen := v.AcceptLengths[0]
	maxLen := v.AcceptLengths[0]
	for _, n := range v.AcceptLengths {
		hist[n]++
		if n < minLen {
			minLen = n
		}
		if n > maxLen {
			maxLen = n
		}
	}

	return AcceptanceSummary{
		Cycles:        len(v.AcceptLengths),
		EmittedTokens: v.EmittedTokens,
		Mean:          float64(v.EmittedTokens) / float64(len(v.AcceptLengths)),
		Min:           minLen,
		Max:           maxLen,
		Histogram:     hist,
	}, nil
}

// AcceptanceTracker incrementally records per-cycle acceptance lengths and seals
// an AcceptanceVector.
type AcceptanceTracker struct {
	maxDepth int
	lengths  []int
	emitted  int
}

// NewAcceptanceTracker creates a tracker with an optional maxDepth (0 = unbounded).
func NewAcceptanceTracker(maxDepth int) (*AcceptanceTracker, error) {
	if maxDepth < 0 {
		return nil, fmt.Errorf("%w: max_depth %d must be non-negative", ErrInvalidAcceptanceLength, maxDepth)
	}
	return &AcceptanceTracker{maxDepth: maxDepth}, nil
}

// RecordCycle appends one cycle's accepted/emitted length.
func (t *AcceptanceTracker) RecordCycle(length int) error {
	if t == nil {
		return errors.New("mtpbench: nil acceptance tracker")
	}
	if length < 0 {
		return fmt.Errorf("%w: negative cycle length %d", ErrInvalidAcceptanceLength, length)
	}
	if t.maxDepth > 0 && length > t.maxDepth {
		return fmt.Errorf("%w: cycle length %d exceeds max_depth %d", ErrInvalidAcceptanceLength, length, t.maxDepth)
	}
	t.lengths = append(t.lengths, length)
	t.emitted += length
	return nil
}

// Vector returns a cloned, validated AcceptanceVector snapshot.
func (t *AcceptanceTracker) Vector() (AcceptanceVector, error) {
	if t == nil {
		return AcceptanceVector{}, errors.New("mtpbench: nil acceptance tracker")
	}
	vec := AcceptanceVector{
		AcceptLengths: slices.Clone(t.lengths),
		EmittedTokens: t.emitted,
		MaxDepth:      t.maxDepth,
	}
	if err := vec.Validate(); err != nil {
		return AcceptanceVector{}, err
	}
	return vec, nil
}
