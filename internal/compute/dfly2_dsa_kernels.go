// SPDX-License-Identifier: Apache-2.0

package compute

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"slices"
)

const (
	// DFly2DSALatentDim is the absorbed MLA latent width (d_v).
	DFly2DSALatentDim = 512
	// DFly2DSARoPEDim is the decoupled RoPE tail width.
	DFly2DSARoPEDim = 64
	// DFly2DSAIndexAlignment is the block alignment for sparse key index lists.
	DFly2DSAIndexAlignment = 64
)

// DFly2SparseMLAConfig configures DFly2SparseMLAFwd.
type DFly2SparseMLAConfig struct {
	Batch    int
	SeqLen   int
	SeqLenKV int
	Heads    int
	Dim      int
	TailDim  int
	TopK     int
	SMScale  float32
}

// DFly2LightningIndexerConfig configures DFly2LightningIndexerLogits.
type DFly2LightningIndexerConfig struct {
	QueryLen int
	KeyLen   int
	Heads    int
	IndexDim int
}

// DFly2SparseMLAFwd computes sparse multi-head latent attention over an absorbed
// KV latent (default D=512, D_tail=64) at -1-padded key indices, with optional
// per-head attention sink logits. It returns output [Batch, SeqLen, Heads, Dim]
// and base-2 log-sum-exp normalizers [Batch, SeqLen, Heads].
func DFly2SparseMLAFwd(
	q, kv []float32,
	indices []int32,
	sink []float32,
	cfg DFly2SparseMLAConfig,
) (out []float32, lse []float32, err error) {
	dim := cfg.Dim
	if dim == 0 {
		dim = DFly2DSALatentDim
	}
	tailDim := cfg.TailDim
	if cfg.Batch < 0 || cfg.SeqLen < 0 || cfg.SeqLenKV < 0 || cfg.Heads <= 0 || dim <= 0 || tailDim < 0 || cfg.TopK < 0 {
		return nil, nil, errors.New("dfly2 dsa: invalid negative or zero sparse MLA dimension")
	}
	totalDim := dim + tailDim
	if len(q) != cfg.Batch*cfg.SeqLen*cfg.Heads*totalDim {
		return nil, nil, fmt.Errorf("dfly2 dsa: q length %d, want %d", len(q), cfg.Batch*cfg.SeqLen*cfg.Heads*totalDim)
	}
	if len(kv) != cfg.Batch*cfg.SeqLenKV*totalDim {
		return nil, nil, fmt.Errorf("dfly2 dsa: kv length %d, want %d", len(kv), cfg.Batch*cfg.SeqLenKV*totalDim)
	}
	if len(indices) != cfg.Batch*cfg.SeqLen*cfg.TopK {
		return nil, nil, fmt.Errorf("dfly2 dsa: indices length %d, want %d", len(indices), cfg.Batch*cfg.SeqLen*cfg.TopK)
	}
	if sink != nil && len(sink) != cfg.Heads {
		return nil, nil, fmt.Errorf("dfly2 dsa: sink length %d, want %d", len(sink), cfg.Heads)
	}

	outLen := cfg.Batch * cfg.SeqLen * cfg.Heads * dim
	lseLen := cfg.Batch * cfg.SeqLen * cfg.Heads
	out = make([]float32, outLen)
	lse = make([]float32, lseLen)
	if outLen == 0 {
		return out, lse, nil
	}

	smScale := float64(cfg.SMScale)
	if smScale == 0 {
		smScale = 1.0 / math.Sqrt(float64(totalDim))
	}
	smScaleLog2 := smScale * math.Log2E

	sinkLog2 := make([]float64, cfg.Heads)
	for h := 0; h < cfg.Heads; h++ {
		if sink != nil {
			sinkLog2[h] = float64(sink[h]) * math.Log2E
		} else {
			sinkLog2[h] = math.Inf(-1)
		}
	}

	accO := make([]float64, dim)
	const initMax = -float64(1 << 30)

	for b := 0; b < cfg.Batch; b++ {
		kvBatchBase := b * cfg.SeqLenKV * totalDim
		for s := 0; s < cfg.SeqLen; s++ {
			idxBase := (b*cfg.SeqLen + s) * cfg.TopK
			for kSlot := 0; kSlot < cfg.TopK; kSlot++ {
				idx := int(indices[idxBase+kSlot])
				if idx >= cfg.SeqLenKV || idx < -1 {
					return nil, nil, fmt.Errorf("dfly2 dsa: index %d out of bounds [-1, %d) at batch=%d seq=%d slot=%d", idx, cfg.SeqLenKV, b, s, kSlot)
				}
			}

			for h := 0; h < cfg.Heads; h++ {
				qOff := ((b*cfg.SeqLen+s)*cfg.Heads + h) * totalDim
				qVec := q[qOff : qOff+totalDim]

				m := initMax
				sumExp := 0.0
				for d := 0; d < dim; d++ {
					accO[d] = 0
				}

				for kSlot := 0; kSlot < cfg.TopK; kSlot++ {
					idx := int(indices[idxBase+kSlot])
					if idx < 0 {
						continue
					}
					kvOff := kvBatchBase + idx*totalDim
					kvVec := kv[kvOff : kvOff+totalDim]

					var score float64
					for d := 0; d < totalDim; d++ {
						score += float64(qVec[d]) * float64(kvVec[d])
					}

					mPrev := m
					if score > m {
						m = score
					}
					alpha := math.Exp2((mPrev - m) * smScaleLog2)
					p := math.Exp2((score - m) * smScaleLog2)
					sumExp = sumExp*alpha + p
					for d := 0; d < dim; d++ {
						accO[d] = accO[d]*alpha + p*float64(kvVec[d])
					}
				}

				mScaled := m * smScaleLog2
				top := math.Max(mScaled, sinkLog2[h])
				denom := sumExp*math.Exp2(mScaled-top) + math.Exp2(sinkLog2[h]-top)

				outOff := ((b*cfg.SeqLen+s)*cfg.Heads + h) * dim
				lseOff := (b*cfg.SeqLen+s)*cfg.Heads + h
				if denom > 0 {
					invDenom := math.Exp2(mScaled-top) / denom
					for d := 0; d < dim; d++ {
						out[outOff+d] = float32(accO[d] * invDenom)
					}
					lse[lseOff] = float32(math.Log2(denom) + top)
				} else {
					lse[lseOff] = float32(math.Inf(-1))
				}
			}
		}
	}

	return out, lse, nil
}

// DFly2LightningIndexerLogits computes indexer logits
// sum_h weights[q, h] * relu(q[q, h] . k[k]) over keyStarts[q] <= k < keyEnds[q],
// writing -Inf outside the valid range.
func DFly2LightningIndexerLogits(
	q, k, weights []float32,
	keyStarts, keyEnds []int32,
	cfg DFly2LightningIndexerConfig,
) ([]float32, error) {
	if cfg.QueryLen < 0 || cfg.KeyLen < 0 || cfg.Heads <= 0 || cfg.IndexDim <= 0 {
		return nil, errors.New("dfly2 dsa: invalid lightning indexer config")
	}
	if len(q) != cfg.QueryLen*cfg.Heads*cfg.IndexDim {
		return nil, fmt.Errorf("dfly2 dsa: indexer q length %d, want %d", len(q), cfg.QueryLen*cfg.Heads*cfg.IndexDim)
	}
	if len(k) != cfg.KeyLen*cfg.IndexDim {
		return nil, fmt.Errorf("dfly2 dsa: indexer k length %d, want %d", len(k), cfg.KeyLen*cfg.IndexDim)
	}
	if len(weights) != cfg.QueryLen*cfg.Heads {
		return nil, fmt.Errorf("dfly2 dsa: indexer weights length %d, want %d", len(weights), cfg.QueryLen*cfg.Heads)
	}
	if len(keyStarts) != cfg.QueryLen || len(keyEnds) != cfg.QueryLen {
		return nil, fmt.Errorf("dfly2 dsa: keyStarts/keyEnds length (%d, %d), want %d", len(keyStarts), len(keyEnds), cfg.QueryLen)
	}

	logits := make([]float32, cfg.QueryLen*cfg.KeyLen)
	if len(logits) == 0 {
		return logits, nil
	}

	negInf := float32(math.Inf(-1))
	for qi := 0; qi < cfg.QueryLen; qi++ {
		ks := int(keyStarts[qi])
		ke := int(keyEnds[qi])
		if ks < 0 {
			ks = 0
		}
		if ke > cfg.KeyLen {
			ke = cfg.KeyLen
		}
		rowOff := qi * cfg.KeyLen
		wOff := qi * cfg.Heads
		qRowOff := qi * cfg.Heads * cfg.IndexDim

		for ki := 0; ki < cfg.KeyLen; ki++ {
			if ki < ks || ki >= ke {
				logits[rowOff+ki] = negInf
				continue
			}
			kVec := k[ki*cfg.IndexDim : (ki+1)*cfg.IndexDim]
			var sum float64
			for hi := 0; hi < cfg.Heads; hi++ {
				qVec := q[qRowOff+hi*cfg.IndexDim : qRowOff+(hi+1)*cfg.IndexDim]
				var dot float64
				for di := 0; di < cfg.IndexDim; di++ {
					dot += float64(qVec[di]) * float64(kVec[di])
				}
				if dot > 0 {
					sum += float64(weights[wOff+hi]) * dot
				}
			}
			logits[rowOff+ki] = float32(sum)
		}
	}

	return logits, nil
}

// DFly2TopKFromIndexerLogits selects up to topK highest-scoring key indices
// per query row from [Q, keyLen] logits, padding invalid or -Inf slots with -1.
func DFly2TopKFromIndexerLogits(logits []float32, keyLen, topK int) ([]int32, error) {
	if keyLen < 0 || topK < 0 {
		return nil, errors.New("dfly2 dsa: keyLen and topK must be non-negative")
	}
	if keyLen == 0 {
		if len(logits) != 0 {
			return nil, fmt.Errorf("dfly2 dsa: non-empty logits (%d) with keyLen=0", len(logits))
		}
		return []int32{}, nil
	}
	if len(logits)%keyLen != 0 {
		return nil, fmt.Errorf("dfly2 dsa: logits length %d not divisible by keyLen=%d", len(logits), keyLen)
	}
	queryLen := len(logits) / keyLen
	if topK == 0 || queryLen == 0 {
		return []int32{}, nil
	}

	out := make([]int32, queryLen*topK)
	for i := range out {
		out[i] = -1
	}

	negInf := float32(math.Inf(-1))
	if topK < keyLen/2 {
		heap := make([]dfly2ScoredKey, 0, topK)
		for qi := 0; qi < queryLen; qi++ {
			heap = heap[:0]
			row := logits[qi*keyLen : (qi+1)*keyLen]
			for ki, v := range row {
				if v > negInf && !math.IsNaN(float64(v)) {
					cand := dfly2ScoredKey{idx: ki, score: v}
					if len(heap) < topK {
						heap = append(heap, cand)
						dfly2SiftUp(heap, len(heap)-1)
					} else if dfly2KeyBetter(cand, heap[0]) {
						heap[0] = cand
						dfly2SiftDown(heap, 0)
					}
				}
			}
			slices.SortFunc(heap, dfly2CompareDesc)
			for j, c := range heap {
				out[qi*topK+j] = int32(c.idx)
			}
		}
		return out, nil
	}

	candidates := make([]dfly2ScoredKey, 0, keyLen)
	for qi := 0; qi < queryLen; qi++ {
		candidates = candidates[:0]
		row := logits[qi*keyLen : (qi+1)*keyLen]
		for ki, v := range row {
			if v > negInf && !math.IsNaN(float64(v)) {
				candidates = append(candidates, dfly2ScoredKey{idx: ki, score: v})
			}
		}
		slices.SortFunc(candidates, dfly2CompareDesc)
		limit := min(topK, len(candidates))
		for j := 0; j < limit; j++ {
			out[qi*topK+j] = int32(candidates[j].idx)
		}
	}

	return out, nil
}

type dfly2ScoredKey struct {
	idx   int
	score float32
}

func dfly2KeyBetter(a, b dfly2ScoredKey) bool {
	if a.score != b.score {
		return a.score > b.score
	}
	return a.idx < b.idx
}

func dfly2KeyWorse(a, b dfly2ScoredKey) bool {
	if a.score != b.score {
		return a.score < b.score
	}
	return a.idx > b.idx
}

func dfly2CompareDesc(a, b dfly2ScoredKey) int {
	if a.score > b.score {
		return -1
	}
	if a.score < b.score {
		return 1
	}
	return cmp.Compare(a.idx, b.idx)
}

func dfly2SiftUp(h []dfly2ScoredKey, i int) {
	for i > 0 {
		p := (i - 1) / 2
		if !dfly2KeyWorse(h[i], h[p]) {
			break
		}
		h[i], h[p] = h[p], h[i]
		i = p
	}
}

func dfly2SiftDown(h []dfly2ScoredKey, i int) {
	n := len(h)
	for {
		c := 2*i + 1
		if c >= n {
			break
		}
		if c+1 < n && dfly2KeyWorse(h[c+1], h[c]) {
			c++
		}
		if !dfly2KeyWorse(h[c], h[i]) {
			break
		}
		h[i], h[c] = h[c], h[i]
		i = c
	}
}
