// SPDX-License-Identifier: Apache-2.0
// DFly2 KV Share and Index Share sparse attention primitives.

package model

import (
	"errors"
	"fmt"
	"math"
)

// DFly2TargetKVView is a read-only view of the target model's cached KV
// latents or K/V tensors for one layer. DFly2 KV Share allocates zero
// standalone draft KV cache: draft layers attend directly over these borrowed
// target rows plus the current block's ephemeral draft K/V.
//
// If IsLatent is true, Latents is row-major [SeqLen, Width] and serves as both
// key and value (MLA latent attention). Otherwise Keys and Values are each
// row-major [SeqLen, KVHeads*HeadDim].
type DFly2TargetKVView struct {
	Layer    int
	SeqLen   int
	KVHeads  int
	HeadDim  int
	Width    int
	IsLatent bool
	Latents  []float32
	Keys     []float32
	Values   []float32
}

// Validate checks that the borrowed target KV view is consistent and finite.
func (v DFly2TargetKVView) Validate() error {
	if v.SeqLen < 0 {
		return fmt.Errorf("dfly2: negative target KV seqlen %d", v.SeqLen)
	}
	if v.IsLatent {
		if v.Width <= 0 {
			return fmt.Errorf("dfly2: target latent KV width must be positive, got %d", v.Width)
		}
		if len(v.Latents) != v.SeqLen*v.Width {
			return fmt.Errorf("dfly2: target latent KV length %d, want %d", len(v.Latents), v.SeqLen*v.Width)
		}
		for i, x := range v.Latents {
			if !finite32(x) {
				return fmt.Errorf("dfly2: non-finite target latent KV element %d", i)
			}
		}
		return nil
	}
	if v.KVHeads <= 0 || v.HeadDim <= 0 {
		return fmt.Errorf("dfly2: invalid target KV geometry heads=%d dim=%d", v.KVHeads, v.HeadDim)
	}
	want := v.SeqLen * v.KVHeads * v.HeadDim
	if len(v.Keys) != want || len(v.Values) != want {
		return fmt.Errorf("dfly2: target KV length k=%d v=%d, want %d", len(v.Keys), len(v.Values), want)
	}
	for i, x := range v.Keys {
		if !finite32(x) {
			return fmt.Errorf("dfly2: non-finite target key element %d", i)
		}
	}
	for i, x := range v.Values {
		if !finite32(x) {
			return fmt.Errorf("dfly2: non-finite target value element %d", i)
		}
	}
	return nil
}

// DFly2IndexShareOptions configures how target top-k indices and intra-block
// draft positions are combined into per-query sparse KV index lists.
type DFly2IndexShareOptions struct {
	AnchorPos   int
	CtxLen      int
	BlockSize   int
	TopK        int
	LocalWindow int
	Causal      bool
	CtxDocIDs   []int32
}

// BuildDFly2SparseKVIndices ports _create_dflash_sparse_kv_indices for one
// draft block. Each returned row i in [0, BlockSize) lists the valid key
// positions into [context | draft_block] for query slot i, padded with -1:
//   - Target top-k candidates (< AnchorPos, in the anchor's document, capped to TopK)
//   - Optional LocalWindow tokens [max(0, AnchorPos-LocalWindow), AnchorPos), with
//     candidates inside the local window deduplicated in favor of the window
//   - Current block's draft keys [CtxLen .. CtxLen+BlockSize), either
//     block-parallel (all visible) or causal (kvInBlock <= qInBlock).
func BuildDFly2SparseKVIndices(targetTopK []int32, opt DFly2IndexShareOptions) ([][]int32, error) {
	if opt.CtxLen < 0 || opt.AnchorPos < 0 || opt.AnchorPos > opt.CtxLen {
		return nil, fmt.Errorf("dfly2: invalid context/anchor geometry ctxLen=%d anchorPos=%d", opt.CtxLen, opt.AnchorPos)
	}
	if opt.BlockSize <= 0 {
		return nil, fmt.Errorf("dfly2: block_size must be positive, got %d", opt.BlockSize)
	}
	if opt.TopK < 0 || opt.LocalWindow < 0 {
		return nil, fmt.Errorf("dfly2: topK=%d and localWindow=%d must be non-negative", opt.TopK, opt.LocalWindow)
	}
	if opt.CtxDocIDs != nil && len(opt.CtxDocIDs) != opt.CtxLen {
		return nil, fmt.Errorf("dfly2: ctx_doc_ids length %d, want %d", len(opt.CtxDocIDs), opt.CtxLen)
	}

	var anchorDoc int32
	ctxKeep := true
	if opt.CtxDocIDs != nil && opt.CtxLen > 0 && opt.AnchorPos < opt.CtxLen {
		anchorDoc = opt.CtxDocIDs[opt.AnchorPos]
		if anchorDoc < 0 {
			ctxKeep = false
		}
	}

	visible := func(pos int) bool {
		if !ctxKeep || pos < 0 || pos >= opt.CtxLen || pos >= opt.AnchorPos {
			return false
		}
		if opt.CtxDocIDs != nil && opt.CtxDocIDs[pos] != anchorDoc {
			return false
		}
		return true
	}

	candLimit := len(targetTopK)
	if opt.TopK > 0 && candLimit > opt.TopK {
		candLimit = opt.TopK
	}
	for i := 0; i < candLimit; i++ {
		idx := int(targetTopK[i])
		if idx < -1 || idx >= opt.CtxLen {
			return nil, fmt.Errorf("dfly2: target top-k index %d out of bounds [0,%d) at slot %d", idx, opt.CtxLen, i)
		}
	}

	windowStart := opt.AnchorPos - opt.LocalWindow
	ctxRow := make([]int32, 0, candLimit+opt.LocalWindow)

	// Deduplicate candidates against the local window, matching AngelSpec's
	// cand_ok & (candidates < start) so no key is weighed twice.
	seen := make(map[int32]struct{}, candLimit)
	for i := 0; i < candLimit; i++ {
		idx := targetTopK[i]
		if idx < 0 {
			continue
		}
		if !visible(int(idx)) {
			continue
		}
		if opt.LocalWindow > 0 && int(idx) >= windowStart {
			continue
		}
		if _, dup := seen[idx]; dup {
			continue
		}
		seen[idx] = struct{}{}
		ctxRow = append(ctxRow, idx)
	}

	if opt.LocalWindow > 0 {
		for offset := 0; offset < opt.LocalWindow; offset++ {
			pos := windowStart + offset
			if visible(pos) {
				ctxRow = append(ctxRow, int32(pos))
			} else {
				ctxRow = append(ctxRow, -1)
			}
		}
	}

	rows := make([][]int32, opt.BlockSize)
	rowWidth := len(ctxRow) + opt.BlockSize
	for q := 0; q < opt.BlockSize; q++ {
		row := make([]int32, rowWidth)
		copy(row, ctxRow)
		for k := 0; k < opt.BlockSize; k++ {
			if opt.Causal && k > q {
				row[len(ctxRow)+k] = -1
			} else {
				row[len(ctxRow)+k] = int32(opt.CtxLen + k)
			}
		}
		rows[q] = row
	}
	return rows, nil
}

// DFly2AttentionOptions configures one DFly2 sparse shared-KV attention pass.
type DFly2AttentionOptions struct {
	BlockSize int
	Heads     int
	KVHeads   int
	HeadDim   int
	Scale     float32
	Sink      []float32 // optional [Heads] per-head learnable sink
}

// DFly2SharedSparseAttention computes exact float32 attention for one draft
// block over borrowed target KV rows (targetKV) concatenated with the current
// block's ephemeral draft K/V (draftK, draftV), attending only to the positions
// in indices[q]. Zero standalone draft KV cache is allocated or retained.
//
// q is row-major [BlockSize, Heads, HeadDim].
// draftK and draftV are row-major [BlockSize, KVHeads, HeadDim] (or for MLA
// latent mode, draftK is [BlockSize, HeadDim] and draftV may be nil).
func DFly2SharedSparseAttention(
	q, draftK, draftV []float32,
	targetKV DFly2TargetKVView,
	indices [][]int32,
	opt DFly2AttentionOptions,
) ([]float32, error) {
	if opt.BlockSize <= 0 || opt.Heads <= 0 || opt.HeadDim <= 0 {
		return nil, fmt.Errorf("dfly2: invalid attention geometry block=%d heads=%d dim=%d", opt.BlockSize, opt.Heads, opt.HeadDim)
	}
	if !finite32(opt.Scale) || opt.Scale == 0 {
		return nil, fmt.Errorf("dfly2: attention scale must be finite and non-zero, got %g", opt.Scale)
	}
	if len(q) != opt.BlockSize*opt.Heads*opt.HeadDim {
		return nil, fmt.Errorf("dfly2: query length %d, want %d", len(q), opt.BlockSize*opt.Heads*opt.HeadDim)
	}
	if len(indices) != opt.BlockSize {
		return nil, fmt.Errorf("dfly2: sparse index rows %d, want %d", len(indices), opt.BlockSize)
	}
	if opt.Sink != nil && len(opt.Sink) != opt.Heads {
		return nil, fmt.Errorf("dfly2: sink length %d, want %d", len(opt.Sink), opt.Heads)
	}
	if err := targetKV.Validate(); err != nil {
		return nil, err
	}

	kvHeads := opt.KVHeads
	if targetKV.IsLatent {
		if targetKV.Width != opt.HeadDim {
			return nil, fmt.Errorf("dfly2: target latent width %d != head_dim %d", targetKV.Width, opt.HeadDim)
		}
		kvHeads = 1
		if len(draftK) != opt.BlockSize*opt.HeadDim {
			return nil, fmt.Errorf("dfly2: draft latent length %d, want %d", len(draftK), opt.BlockSize*opt.HeadDim)
		}
		if draftV == nil {
			draftV = draftK
		} else if len(draftV) != opt.BlockSize*opt.HeadDim {
			return nil, fmt.Errorf("dfly2: draft value latent length %d, want %d", len(draftV), opt.BlockSize*opt.HeadDim)
		}
	} else {
		if kvHeads <= 0 || opt.Heads%kvHeads != 0 {
			return nil, fmt.Errorf("dfly2: heads %d must be divisible by kv_heads %d", opt.Heads, kvHeads)
		}
		if targetKV.KVHeads != kvHeads || targetKV.HeadDim != opt.HeadDim {
			return nil, fmt.Errorf("dfly2: target KV geometry (%d,%d) != (%d,%d)", targetKV.KVHeads, targetKV.HeadDim, kvHeads, opt.HeadDim)
		}
		wantDraft := opt.BlockSize * kvHeads * opt.HeadDim
		if len(draftK) != wantDraft || len(draftV) != wantDraft {
			return nil, fmt.Errorf("dfly2: draft KV length k=%d v=%d, want %d", len(draftK), len(draftV), wantDraft)
		}
	}

	for i, v := range q {
		if !finite32(v) {
			return nil, fmt.Errorf("dfly2: non-finite query element %d", i)
		}
	}
	for i, v := range draftK {
		if !finite32(v) {
			return nil, fmt.Errorf("dfly2: non-finite draft key element %d", i)
		}
	}
	for i, v := range draftV {
		if !finite32(v) {
			return nil, fmt.Errorf("dfly2: non-finite draft value element %d", i)
		}
	}
	if opt.Sink != nil {
		for i, v := range opt.Sink {
			if !finite32(v) {
				return nil, fmt.Errorf("dfly2: non-finite sink element %d", i)
			}
		}
	}

	totalKV := targetKV.SeqLen + opt.BlockSize
	for qi, row := range indices {
		for si, idx := range row {
			if idx < -1 || int(idx) >= totalKV {
				return nil, fmt.Errorf("dfly2: sparse index %d out of bounds [0,%d) at query %d slot %d", idx, totalKV, qi, si)
			}
		}
	}

	out := make([]float32, len(q))
	kvStride := kvHeads * opt.HeadDim
	groupSize := opt.Heads / kvHeads
	negInf := float32(math.Inf(-1))

	keySlice := func(pos, kvHead int) []float32 {
		if pos < targetKV.SeqLen {
			if targetKV.IsLatent {
				base := pos * opt.HeadDim
				return targetKV.Latents[base : base+opt.HeadDim]
			}
			base := pos*kvStride + kvHead*opt.HeadDim
			return targetKV.Keys[base : base+opt.HeadDim]
		}
		dPos := pos - targetKV.SeqLen
		base := dPos*kvStride + kvHead*opt.HeadDim
		return draftK[base : base+opt.HeadDim]
	}

	valSlice := func(pos, kvHead int) []float32 {
		if pos < targetKV.SeqLen {
			if targetKV.IsLatent {
				base := pos * opt.HeadDim
				return targetKV.Latents[base : base+opt.HeadDim]
			}
			base := pos*kvStride + kvHead*opt.HeadDim
			return targetKV.Values[base : base+opt.HeadDim]
		}
		dPos := pos - targetKV.SeqLen
		base := dPos*kvStride + kvHead*opt.HeadDim
		return draftV[base : base+opt.HeadDim]
	}

	for qIdx := 0; qIdx < opt.BlockSize; qIdx++ {
		idxRow := indices[qIdx]
		scores := make([]float32, len(idxRow))
		for h := 0; h < opt.Heads; h++ {
			kvHead := h / groupSize
			qBase := (qIdx*opt.Heads + h) * opt.HeadDim
			qVec := q[qBase : qBase+opt.HeadDim]

			maxScore := negInf
			if opt.Sink != nil {
				maxScore = opt.Sink[h]
			}
			for s, rawPos := range idxRow {
				if rawPos < 0 {
					scores[s] = negInf
					continue
				}
				kVec := keySlice(int(rawPos), kvHead)
				var dot float32
				for d := 0; d < opt.HeadDim; d++ {
					dot += float32(qVec[d] * kVec[d])
				}
				score := dot * opt.Scale
				if !finite32(score) {
					return nil, errors.New("dfly2: non-finite attention score")
				}
				scores[s] = score
				if score > maxScore {
					maxScore = score
				}
			}
			if maxScore == negInf {
				continue
			}

			var denom float32
			if opt.Sink != nil {
				denom = exp32(opt.Sink[h] - maxScore)
			}
			for s, rawPos := range idxRow {
				if rawPos < 0 {
					scores[s] = 0
					continue
				}
				w := exp32(scores[s] - maxScore)
				if !finite32(w) {
					return nil, errors.New("dfly2: non-finite softmax weight")
				}
				scores[s] = w
				denom += w
			}
			if !finite32(denom) {
				return nil, errors.New("dfly2: non-finite softmax denominator")
			}
			if denom == 0 {
				continue
			}

			oVec := out[qBase : qBase+opt.HeadDim]
			for s, rawPos := range idxRow {
				if rawPos < 0 || scores[s] == 0 {
					continue
				}
				weight := scores[s] / denom
				vVec := valSlice(int(rawPos), kvHead)
				for d := 0; d < opt.HeadDim; d++ {
					oVec[d] += float32(weight * vVec[d])
					if !finite32(oVec[d]) {
						return nil, errors.New("dfly2: non-finite attention output")
					}
				}
			}
		}
	}
	return out, nil
}
