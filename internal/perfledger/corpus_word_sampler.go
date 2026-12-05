package perfledger

import "math/rand"

// MaxWordStartSearch bounds the forward scan for a word-boundary token so
// corpus sampling stays O(1) even on adversarial inputs with no word starts.
const MaxWordStartSearch = 256

// NextWordStart advances idx to the nearest token index >= idx where
// wordStarts[j] is true, searching at most MaxWordStartSearch positions.
// If no word start is found within the bound, idx is returned unchanged.
func NextWordStart(tokens []int, wordStarts []bool, idx int) int {
	n := len(tokens)
	if n == 0 || len(wordStarts) != n {
		return idx
	}
	if idx < 0 {
		idx = 0
	}
	if idx >= n {
		return n - 1
	}
	limit := idx + MaxWordStartSearch
	if limit > n {
		limit = n
	}
	for j := idx; j < limit; j++ {
		if wordStarts[j] {
			return j
		}
	}
	return idx
}

// SampleCorpusBlockAligned samples a contiguous block of up to blockLen tokens
// from tokens using a single RNG draw, aligning the start index to a word
// boundary via NextWordStart to prevent mid-word BPE re-split ISL drift.
func SampleCorpusBlockAligned(tokens []int, wordStarts []bool, blockLen int, rng *rand.Rand) []int {
	if len(tokens) == 0 || blockLen <= 0 {
		return nil
	}
	if blockLen >= len(tokens) {
		out := make([]int, len(tokens))
		copy(out, tokens)
		return out
	}

	maxStart := len(tokens) - blockLen
	rawStart := 0
	if maxStart > 0 && rng != nil {
		rawStart = rng.Intn(maxStart + 1)
	}
	start := NextWordStart(tokens, wordStarts, rawStart)
	if start+blockLen > len(tokens) {
		start = len(tokens) - blockLen
	}

	out := make([]int, blockLen)
	copy(out, tokens[start:start+blockLen])
	return out
}
