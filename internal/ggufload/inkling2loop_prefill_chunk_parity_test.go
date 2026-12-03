package ggufload

import "testing"

// A prefill chunk plan covers every prompt token exactly once, in position order,
// with no forward wider than the chunk. The device parity test relies on this
// partition, and this host check runs without a model.
func TestInkling2PrefillChunkPlanCoversPromptInOrder(t *testing.T) {
	for _, T := range []int{64, 256, 512, 1024, 2048} {
		for _, lens := range [][]int{{1300}, {1, 255, 256, 257}, {1300, 700}, {T}} {
			next := make([]int, len(lens))
			for ci, segs := range inkling2PrefillChunks(lens, T) {
				tokens := 0
				for _, sg := range segs {
					if sg.pos0 != next[sg.row] {
						t.Fatalf("T=%d lens=%v chunk %d: row %d segment starts at %d, want %d", T, lens, ci, sg.row, sg.pos0, next[sg.row])
					}
					next[sg.row] += sg.n
					tokens += sg.n
				}
				if tokens > T {
					t.Fatalf("T=%d lens=%v chunk %d forwards %d tokens", T, lens, ci, tokens)
				}
			}
			for row, n := range lens {
				if next[row] != n {
					t.Fatalf("T=%d lens=%v: row %d covered %d of %d tokens", T, lens, row, next[row], n)
				}
			}
		}
	}
}
