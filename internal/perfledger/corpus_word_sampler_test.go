package perfledger

import (
	"math/rand"
	"testing"
)

func TestAIPerf20261127_3NextWordStart(t *testing.T) {
	tokens := []int{10, 11, 12, 13, 14, 15}
	wordStarts := []bool{true, false, false, true, false, true}

	if got := NextWordStart(tokens, wordStarts, 1); got != 3 {
		t.Fatalf("expected index 3, got %d", got)
	}
	if got := NextWordStart(tokens, wordStarts, 3); got != 3 {
		t.Fatalf("expected index 3 when already at word start, got %d", got)
	}
}

func TestAIPerf20261127_3NextWordStartBounded(t *testing.T) {
	n := MaxWordStartSearch + 32
	tokens := make([]int, n)
	wordStarts := make([]bool, n)
	wordStarts[MaxWordStartSearch+10] = true // beyond 256-token search window

	if got := NextWordStart(tokens, wordStarts, 1); got != 1 {
		t.Fatalf("expected fallback to idx=1 beyond MaxWordStartSearch, got %d", got)
	}
}

func TestAIPerf20261127_3SampleCorpusBlockAligned(t *testing.T) {
	tokens := make([]int, 20)
	wordStarts := make([]bool, 20)
	for i := range tokens {
		tokens[i] = i
		wordStarts[i] = (i % 4) == 0
	}

	rng := rand.New(rand.NewSource(42))
	block := SampleCorpusBlockAligned(tokens, wordStarts, 4, rng)
	if len(block) != 4 {
		t.Fatalf("expected block of len 4, got %d", len(block))
	}
	if block[0]%4 != 0 {
		t.Fatalf("expected block start aligned to word boundary (multiple of 4), got %d", block[0])
	}
}
