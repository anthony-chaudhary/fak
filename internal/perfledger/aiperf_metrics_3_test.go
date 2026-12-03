package perfledger

import (
	"math"
	"testing"
)

func TestITLFirstChunkDivisor(t *testing.T) {
	var warns []string
	w := &WarnOnce{}
	warnFn := func(msg string) { warns = append(warns, msg) }

	// 10 total tokens, first content chunk delivered 4 tokens, remaining 6 tokens over 60ms -> 10ms/tok.
	itl, ok := ComputeITL(ITLInput{
		FirstTokenNS:      10_000_000,
		LastTokenNS:       70_000_000,
		TotalOutputTokens: 10,
		FirstChunkTokens:  4,
	}, w, warnFn)
	if !ok {
		t.Fatalf("expected valid ITL")
	}
	if math.Abs(itl-10_000_000) > 1e-6 {
		t.Fatalf("got ITL=%.2f, want 10000000.00", itl)
	}
	if len(warns) != 0 {
		t.Fatalf("unexpected warnings: %v", warns)
	}

	// Single-chunk response (TotalOutputTokens == FirstChunkTokens) has no decode divisor.
	if _, ok := ComputeITL(ITLInput{
		FirstTokenNS:      10_000_000,
		LastTokenNS:       10_000_000,
		TotalOutputTokens: 4,
		FirstChunkTokens:  4,
	}, w, warnFn); ok {
		t.Fatalf("expected ok=false when all tokens arrived in first chunk")
	}
}

func TestITLFromChunksAndWarnOnce(t *testing.T) {
	var warns []string
	w := &WarnOnce{}
	warnFn := func(msg string) { warns = append(warns, msg) }

	chunks := []TokenChunk{
		{TimestampNS: 100, Tokens: 0}, // empty keepalive ignored
		{TimestampNS: 200, Tokens: 3}, // first content chunk has 3 tokens
		{TimestampNS: 500, Tokens: 2},
		{TimestampNS: 800, Tokens: 3},
	}
	// Sum of chunk tokens is 8; firstChunkTokens=3 -> divisor=5, span=600 -> 120ns/tok.
	itl, ok := ComputeITLFromChunks(chunks, 0, w, warnFn)
	if !ok || math.Abs(itl-120) > 1e-6 {
		t.Fatalf("got (%v, %v), want (120, true)", itl, ok)
	}

	// Repeated inconsistent server counts must warn only once.
	_, _ = ComputeITL(ITLInput{FirstTokenNS: 0, LastTokenNS: 100, TotalOutputTokens: 2, FirstChunkTokens: 5}, w, warnFn)
	_, _ = ComputeITL(ITLInput{FirstTokenNS: 0, LastTokenNS: 100, TotalOutputTokens: 1, FirstChunkTokens: 4}, w, warnFn)
	if len(warns) != 1 {
		t.Fatalf("expected warn-once (1 warning), got %d: %v", len(warns), warns)
	}
}
