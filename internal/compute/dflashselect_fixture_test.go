package compute

import (
	"math"
	"slices"
	"sort"
	"testing"
)

const (
	dfSelectRows   = 3
	dfSelectVocab  = 2048
	dfSelectStride = dfSelectVocab + 3
	dfSelectTopK   = 16
	dfSelectRank   = 2
	dfSelectAnchor = 3
)

func dfSelectFixture() (logits, proj, pred, succ []float32) {
	logits = make([]float32, dfSelectRows*dfSelectStride)
	for row := 0; row < dfSelectRows; row++ {
		for i := range dfSelectStride {
			v := float32(-20)
			if i >= dfSelectVocab {
				v = float32(math.NaN())
			}
			logits[row*dfSelectStride+i] = v
		}
	}
	for i := 1; i <= dfSelectTopK; i++ {
		logits[i] = 20 - float32((i+1)/2)
	}
	logits[dfSelectStride+100], logits[dfSelectStride+101], logits[dfSelectStride+102] = 10, 10, 9
	logits[2*dfSelectStride+199], logits[2*dfSelectStride+200] = 9, 10
	proj = []float32{1, 0, 0, 1, 1, 0}
	pred, succ = make([]float32, dfSelectVocab*dfSelectRank), make([]float32, dfSelectVocab*dfSelectRank)
	pred[dfSelectAnchor*dfSelectRank] = 1
	pred[2*dfSelectRank+1] = -1
	pred[101*dfSelectRank] = 1
	succ[2*dfSelectRank] = 2
	succ[100*dfSelectRank+1] = 1
	succ[199*dfSelectRank] = 1
	return
}

func dfSelectFinite(v float32) bool {
	return !math.IsNaN(float64(v)) && !math.IsInf(float64(v), 0)
}

func dfSelectReference(logits, proj, pred, succ []float32, softcap float32) (path, candidates []int32) {
	path = make([]int32, dfSelectRows)
	candidates = make([]int32, dfSelectRows*dfSelectTopK)
	clearTail := func(row int) {
		for i := row; i < len(path); i++ {
			path[i] = -1
		}
		for i := row * dfSelectTopK; i < len(candidates); i++ {
			candidates[i] = -1
		}
	}
	predecessor := dfSelectAnchor
	for row := range dfSelectRows {
		unary := logits[row*dfSelectStride : row*dfSelectStride+dfSelectVocab]
		ids := make([]int, len(unary))
		for i, v := range unary {
			if !dfSelectFinite(v) {
				clearTail(row)
				return
			}
			ids[i] = i
		}
		sort.SliceStable(ids, func(i, j int) bool { return unary[ids[i]] > unary[ids[j]] })
		best, bestScore := 0, float32(math.Inf(-1))
		for i, tok := range ids[:dfSelectTopK] {
			var correction float32
			for column := range dfSelectRank {
				left := float32(pred[predecessor*dfSelectRank+column] * proj[row*dfSelectRank+column])
				right := float32(left * succ[tok*dfSelectRank+column])
				correction = float32(correction + right)
			}
			score := float32(unary[tok] + correction)
			if !dfSelectFinite(score) {
				clearTail(row)
				return
			}
			if softcap > 0 {
				score = softcap * float32(math.Tanh(float64(score/softcap)))
			}
			if score > bestScore {
				best, bestScore = tok, score
			}
			candidates[row*dfSelectTopK+i] = int32(tok)
		}
		path[row], predecessor = int32(best), best
	}
	return
}

func TestInk2DFlashSelectFixture(t *testing.T) {
	logits, proj, pred, succ := dfSelectFixture()
	for _, cap := range []float32{0, 4} {
		path, candidates := dfSelectReference(logits, proj, pred, succ, cap)
		if !slices.Equal(path, []int32{2, 101, 200}) {
			t.Fatalf("cap %g: unexpected host path %v", cap, path)
		}
		for i, id := range candidates[:dfSelectTopK] {
			if id != int32(i+1) {
				t.Fatalf("first shortlist: %v", candidates[:dfSelectTopK])
			}
		}
		if !slices.Equal(candidates[2*dfSelectTopK:2*dfSelectTopK+2], []int32{200, 199}) {
			t.Fatalf("tie test must put higher token ID first by unary: %v", candidates[2*dfSelectTopK:])
		}
	}
	logits[dfSelectStride+dfSelectVocab-1] = float32(math.NaN())
	path, candidates := dfSelectReference(logits, proj, pred, succ, 4)
	if !slices.Equal(path, []int32{2, -1, -1}) || !slices.EqualFunc(candidates[dfSelectTopK:], make([]int32, dfSelectTopK*2), func(id, _ int32) bool { return id == -1 }) {
		t.Fatalf("non-finite suffix: %v %v", path, candidates)
	}
}
