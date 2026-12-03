package metalgemm

import (
	"fmt"
	"math"
)

// SelectionWalkNode represents a node in a speculative draft tree.
type SelectionWalkNode struct {
	ParentIdx int
	TokenID   int32
	LogProb   float32
}

// SelectionWalkResult holds the surviving paths from a fused selection walk.
type SelectionWalkResult struct {
	SelectedIndices []int
	PathScores      []float32
}

// DrafterFusionReceipt summarizes drafter-side kernel fusions.
type DrafterFusionReceipt struct {
	SavedLaunches int
	CopiedBytes   int64
}

// FusedSelectionWalk traverses a speculative draft tree in a single pass,
// accumulating cumulative path log-probabilities from parent pointers and
// selecting nodes whose cumulative score meets minCumLogProb.
func FusedSelectionWalk(nodes []SelectionWalkNode, minCumLogProb float32) (SelectionWalkResult, error) {
	if len(nodes) == 0 {
		return SelectionWalkResult{}, nil
	}
	if math.IsNaN(float64(minCumLogProb)) {
		return SelectionWalkResult{}, fmt.Errorf("metalgemm: selection walk minCumLogProb is NaN")
	}

	cumScores := make([]float32, len(nodes))
	alive := make([]bool, len(nodes))
	selected := make([]int, 0, len(nodes))
	pathScores := make([]float32, 0, len(nodes))

	for i, n := range nodes {
		if math.IsNaN(float64(n.LogProb)) || math.IsInf(float64(n.LogProb), 0) {
			return SelectionWalkResult{}, fmt.Errorf("metalgemm: selection walk non-finite LogProb at node %d", i)
		}
		if n.ParentIdx < -1 || n.ParentIdx >= i {
			return SelectionWalkResult{}, fmt.Errorf("metalgemm: selection walk invalid parent %d at node %d", n.ParentIdx, i)
		}
		var score float32
		if n.ParentIdx == -1 {
			score = n.LogProb
		} else {
			if !alive[n.ParentIdx] {
				continue
			}
			score = cumScores[n.ParentIdx] + n.LogProb
		}
		cumScores[i] = score
		if score >= minCumLogProb {
			alive[i] = true
			selected = append(selected, i)
			pathScores = append(pathScores, score)
		}
	}

	return SelectionWalkResult{
		SelectedIndices: selected,
		PathScores:      pathScores,
	}, nil
}

// FusedTopK selects the top-k highest-scoring elements in descending order
// (breaking ties by smaller index) in a single pass without full-vocab sorting.
func FusedTopK(scores []float32, k int) ([]int32, []float32, error) {
	if k <= 0 {
		return nil, nil, fmt.Errorf("metalgemm: top-k requires k > 0, got %d", k)
	}
	if k > len(scores) {
		return nil, nil, fmt.Errorf("metalgemm: top-k k=%d exceeds len(scores)=%d", k, len(scores))
	}

	topIdx := make([]int32, 0, k)
	topVal := make([]float32, 0, k)

	for i, v := range scores {
		if math.IsNaN(float64(v)) {
			return nil, nil, fmt.Errorf("metalgemm: top-k non-finite score at index %d", i)
		}
		// Find insertion point in descending order (tie-break: smaller index first).
		pos := len(topVal)
		for pos > 0 {
			if v > topVal[pos-1] {
				pos--
				continue
			}
			if v == topVal[pos-1] && int32(i) < topIdx[pos-1] {
				pos--
				continue
			}
			break
		}
		if pos >= k {
			continue
		}
		if len(topVal) < k {
			topVal = append(topVal, 0)
			topIdx = append(topIdx, 0)
		}
		copy(topVal[pos+1:], topVal[pos:])
		copy(topIdx[pos+1:], topIdx[pos:])
		topVal[pos] = v
		topIdx[pos] = int32(i)
	}

	return topIdx, topVal, nil
}

// FusedContextBlockKVConcat concatenates context K/V cache [numHeads][ctxLen][headDim]
// with block K/V [numHeads][blockLen][headDim] into [numHeads][ctxLen+blockLen][headDim]
// in a single fused pass.
func FusedContextBlockKVConcat(
	numHeads, ctxLen, blockLen, headDim int,
	ctxKV, blockKV []float32,
) ([]float32, DrafterFusionReceipt, error) {
	var rcpt DrafterFusionReceipt
	if numHeads <= 0 || ctxLen < 0 || blockLen < 0 || headDim <= 0 {
		return nil, rcpt, fmt.Errorf("metalgemm: kv concat invalid dims heads=%d ctx=%d block=%d dim=%d",
			numHeads, ctxLen, blockLen, headDim)
	}
	wantCtx := numHeads * ctxLen * headDim
	wantBlock := numHeads * blockLen * headDim
	if len(ctxKV) != wantCtx {
		return nil, rcpt, fmt.Errorf("metalgemm: kv concat ctxKV len %d != %d", len(ctxKV), wantCtx)
	}
	if len(blockKV) != wantBlock {
		return nil, rcpt, fmt.Errorf("metalgemm: kv concat blockKV len %d != %d", len(blockKV), wantBlock)
	}

	totalLen := ctxLen + blockLen
	out := make([]float32, numHeads*totalLen*headDim)
	ctxStride := ctxLen * headDim
	blockStride := blockLen * headDim
	outStride := totalLen * headDim

	for h := 0; h < numHeads; h++ {
		dstBase := h * outStride
		if ctxStride > 0 {
			src := ctxKV[h*ctxStride : (h+1)*ctxStride]
			copy(out[dstBase:dstBase+ctxStride], src)
		}
		if blockStride > 0 {
			src := blockKV[h*blockStride : (h+1)*blockStride]
			copy(out[dstBase+ctxStride:dstBase+outStride], src)
		}
	}

	rcpt = DrafterFusionReceipt{
		SavedLaunches: 1,
		CopiedBytes:   int64(len(out)) * 4,
	}
	return out, rcpt, nil
}
