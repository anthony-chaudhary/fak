package perfledger

import (
	"fmt"
	"sync"
)

// ITLInput captures timing and per-chunk token counts for computing inter-token latency.
// Instead of assuming a single token in the first chunk (hard osl-1), it subtracts the
// first content chunk's actual token count from TotalOutputTokens.
type ITLInput struct {
	FirstTokenNS      int64
	LastTokenNS       int64
	TotalOutputTokens int
	FirstChunkTokens  int
}

// WarnOnce ensures inconsistent server token count diagnostics are emitted at most once.
type WarnOnce struct {
	once sync.Once
}

// Warnf invokes fn at most once with the formatted warning message.
func (w *WarnOnce) Warnf(fn func(string), format string, args ...any) {
	if fn == nil || w == nil {
		return
	}
	w.once.Do(func() {
		fn(fmt.Sprintf(format, args...))
	})
}

// ComputeITL computes inter-token latency in nanoseconds as:
//
//	(LastTokenNS - FirstTokenNS) / (TotalOutputTokens - FirstChunkTokens)
//
// When server-reported counts are inconsistent (e.g., FirstChunkTokens <= 0 or
// FirstChunkTokens > TotalOutputTokens), it emits at most one warning via warnOnce
// and returns (0, false) when the decode span or divisor is non-positive.
func ComputeITL(in ITLInput, warnOnce *WarnOnce, warnFn func(string)) (float64, bool) {
	if in.FirstChunkTokens <= 0 || in.FirstChunkTokens > in.TotalOutputTokens {
		warnOnce.Warnf(
			warnFn,
			"inconsistent server token counts for ITL: total=%d first_chunk=%d",
			in.TotalOutputTokens,
			in.FirstChunkTokens,
		)
	}
	if in.FirstChunkTokens <= 0 {
		return 0, false
	}
	decodeTokens := in.TotalOutputTokens - in.FirstChunkTokens
	spanNS := in.LastTokenNS - in.FirstTokenNS
	if decodeTokens <= 0 || spanNS <= 0 {
		return 0, false
	}
	return float64(spanNS) / float64(decodeTokens), true
}

// TokenChunk represents a single streaming response chunk with timestamp and token count.
type TokenChunk struct {
	TimestampNS int64
	Tokens      int
}

// ComputeITLFromChunks derives FirstTokenNS, LastTokenNS, TotalOutputTokens, and
// FirstChunkTokens from ordered response chunks and delegates to ComputeITL.
// If reportedTotalTokens > 0 and differs from the summed chunk tokens, warnOnce emits
// a single diagnostic while still using the observed first content chunk's token count.
func ComputeITLFromChunks(chunks []TokenChunk, reportedTotalTokens int, warnOnce *WarnOnce, warnFn func(string)) (float64, bool) {
	var firstTokenNS, lastTokenNS int64
	var firstChunkTokens, sumTokens int
	foundFirst := false

	for _, c := range chunks {
		if c.Tokens <= 0 {
			continue
		}
		if !foundFirst {
			foundFirst = true
			firstTokenNS = c.TimestampNS
			firstChunkTokens = c.Tokens
		}
		lastTokenNS = c.TimestampNS
		sumTokens += c.Tokens
	}

	total := sumTokens
	if reportedTotalTokens > 0 {
		if sumTokens > 0 && reportedTotalTokens != sumTokens {
			warnOnce.Warnf(
				warnFn,
				"inconsistent server token counts for ITL: reported_total=%d chunk_sum=%d",
				reportedTotalTokens,
				sumTokens,
			)
		}
		total = reportedTotalTokens
	}

	return ComputeITL(ITLInput{
		FirstTokenNS:      firstTokenNS,
		LastTokenNS:       lastTokenNS,
		TotalOutputTokens: total,
		FirstChunkTokens:  firstChunkTokens,
	}, warnOnce, warnFn)
}
