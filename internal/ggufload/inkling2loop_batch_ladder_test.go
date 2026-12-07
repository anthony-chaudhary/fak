package ggufload

import (
	"reflect"
	"testing"
)

// The shared prefill planner steps down to 64 for the Qwen serve path, but an
// Inkling-2 cohort's budget checks and split plan are sized to a 128-token floor.
func TestInkling2BatchChunkLadderFloorsAt128(t *testing.T) {
	for _, c := range inkling2BatchChunkLadder(1024) {
		if c < 128 {
			t.Fatalf("inkling2BatchChunkLadder(1024) = %v, steps below the 128-token floor", inkling2BatchChunkLadder(1024))
		}
	}
	if got := inkling2BatchChunkLadder(64); !reflect.DeepEqual(got, []int{64}) {
		t.Fatalf("inkling2BatchChunkLadder(64) = %v, want the wanted chunk alone", got)
	}
}
