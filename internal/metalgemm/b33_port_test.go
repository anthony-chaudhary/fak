package metalgemm

import (
	"math"
	"sort"
	"testing"
)

func TestB33FusedSelectionWalk(t *testing.T) {
	nodes := []SelectionWalkNode{
		{ParentIdx: -1, TokenID: 10, LogProb: -0.2}, // 0: cum -0.2 (keep)
		{ParentIdx: 0, TokenID: 11, LogProb: -0.3},  // 1: cum -0.5 (keep)
		{ParentIdx: 0, TokenID: 12, LogProb: -1.5},  // 2: cum -1.7 (pruned)
		{ParentIdx: 1, TokenID: 13, LogProb: -0.4},  // 3: cum -0.9 (keep)
		{ParentIdx: 2, TokenID: 14, LogProb: -0.1},  // 4: parent pruned -> skipped
	}

	res, err := FusedSelectionWalk(nodes, -1.0)
	if err != nil {
		t.Fatalf("FusedSelectionWalk failed: %v", err)
	}
	wantIdx := []int{0, 1, 3}
	wantScores := []float32{-0.2, -0.5, -0.9}
	if len(res.SelectedIndices) != len(wantIdx) {
		t.Fatalf("got %d selected, want %d: %+v", len(res.SelectedIndices), len(wantIdx), res)
	}
	for i := range wantIdx {
		if res.SelectedIndices[i] != wantIdx[i] {
			t.Fatalf("idx[%d]=%d want %d", i, res.SelectedIndices[i], wantIdx[i])
		}
		if math.Abs(float64(res.PathScores[i]-wantScores[i])) > 1e-6 {
			t.Fatalf("score[%d]=%v want %v", i, res.PathScores[i], wantScores[i])
		}
	}
}

func TestB33FusedTopKParity(t *testing.T) {
	scores := []float32{0.1, 2.5, -1.0, 2.5, 0.9, 3.2, 1.4}
	idx, vals, err := FusedTopK(scores, 4)
	if err != nil {
		t.Fatalf("FusedTopK failed: %v", err)
	}

	type pair struct {
		i int32
		v float32
	}
	ref := make([]pair, len(scores))
	for i, s := range scores {
		ref[i] = pair{int32(i), s}
	}
	sort.Slice(ref, func(a, b int) bool {
		if ref[a].v != ref[b].v {
			return ref[a].v > ref[b].v
		}
		return ref[a].i < ref[b].i
	})

	for k := 0; k < 4; k++ {
		if idx[k] != ref[k].i || vals[k] != ref[k].v {
			t.Fatalf("pos %d: got (%d, %v), want (%d, %v)", k, idx[k], vals[k], ref[k].i, ref[k].v)
		}
	}

	if _, _, err := FusedTopK(scores, 0); err == nil {
		t.Fatal("expected error for k=0")
	}
	if _, _, err := FusedTopK([]float32{1.0, float32(math.NaN())}, 1); err == nil {
		t.Fatal("expected error for NaN score")
	}
}

func TestB33FusedContextBlockKVConcat(t *testing.T) {
	numHeads, ctxLen, blockLen, headDim := 2, 3, 2, 2
	ctxKV := []float32{
		1, 2, 3, 4, 5, 6,
		11, 12, 13, 14, 15, 16,
	}
	blockKV := []float32{
		7, 8, 9, 10,
		17, 18, 19, 20,
	}

	out, rcpt, err := FusedContextBlockKVConcat(numHeads, ctxLen, blockLen, headDim, ctxKV, blockKV)
	if err != nil {
		t.Fatalf("FusedContextBlockKVConcat failed: %v", err)
	}
	if rcpt.SavedLaunches != 1 || rcpt.CopiedBytes != int64(2*5*2*4) {
		t.Fatalf("unexpected receipt: %+v", rcpt)
	}
	want := []float32{
		1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
		11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
	}
	for i := range want {
		if out[i] != want[i] {
			t.Fatalf("out[%d]=%v want %v", i, out[i], want[i])
		}
	}
}
