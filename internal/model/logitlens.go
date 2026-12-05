package model

import (
	"math"
	"sort"
)

func (m *Model) LayerLogits(act *Activations, pos int) [][]float32 {
	if act == nil || pos < 0 || pos >= act.Seq {
		return nil
	}
	cfg := m.Cfg
	H := cfg.HiddenSize
	mat := residentKernel{m}
	head := m.headName()
	out := make([][]float32, len(act.Hidden))
	for l, hidden := range act.Hidden {
		// hidden is flattened [seq*hidden]; slice out this position's vector.
		hv := hidden[pos*H : (pos+1)*H]
		xf := m.finalNorm(hv)
		logits := mat.mul(head, mat.prep(xf), cfg.VocabSize, H)
		logitScaleInPlace(logits, cfg)
		out[l] = logits
	}
	return out
}

type TokenProb struct {
	ID    int
	Logit float32
	Prob  float32
}

func TopK(logits []float32, k int) []TokenProb {
	n := len(logits)
	if n == 0 || k <= 0 {
		return nil
	}
	if k > n {
		k = n
	}
	// Softmax over the full vocab (numerically stable).
	var max float32 = logits[0]
	for _, v := range logits {
		if v > max {
			max = v
		}
	}
	probs := make([]float32, n)
	var sum float64
	for i, v := range logits {
		e := math.Exp(float64(v - max))
		probs[i] = float32(e)
		sum += e
	}
	if sum > 0 {
		inv := float32(1 / sum)
		for i := range probs {
			probs[i] *= inv
		}
	}
	idx := make([]int, n)
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool { return logits[idx[a]] > logits[idx[b]] })
	out := make([]TokenProb, k)
	for i := 0; i < k; i++ {
		id := idx[i]
		out[i] = TokenProb{ID: id, Logit: logits[id], Prob: probs[id]}
	}
	return out
}
