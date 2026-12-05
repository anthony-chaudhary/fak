package model

import "math"

type KimiK31AttnResBank struct {
	Hidden   int
	Tokens   int
	Residual []float32
	// NumValidBlocks is the write cursor (nvb): snapshots [0, NumValidBlocks).
	NumValidBlocks int
}

func NewKimiK31AttnResBank(tokens, hidden, blockNum int) *KimiK31AttnResBank {
	if tokens < 0 {
		tokens = 0
	}
	if hidden < 0 {
		hidden = 0
	}
	if blockNum < 0 {
		blockNum = 0
	}
	return &KimiK31AttnResBank{
		Hidden:   hidden,
		Tokens:   tokens,
		Residual: make([]float32, tokens*blockNum*hidden),
	}
}

// blockNum is the bank capacity (snapshots along the middle axis).
func (b *KimiK31AttnResBank) blockNum() int {
	if b.Tokens == 0 || b.Hidden == 0 {
		return 0
	}
	return len(b.Residual) / (b.Tokens * b.Hidden)
}

// row returns the [Hidden] view of snapshot j for token t.
func (b *KimiK31AttnResBank) row(t, j int) []float32 {
	off := (t*b.blockNum() + j) * b.Hidden
	return b.Residual[off : off+b.Hidden]
}

func (b *KimiK31AttnResBank) Write(prefix []float32) {
	nb := b.blockNum()
	if b.NumValidBlocks >= nb {
		panic("model: kimi-k31 attn-res: bank is full")
	}
	if len(prefix) != b.Tokens*b.Hidden {
		panic("model: kimi-k31 attn-res: prefix length != Tokens*Hidden")
	}
	for t := 0; t < b.Tokens; t++ {
		copy(b.row(t, b.NumValidBlocks), prefix[t*b.Hidden:(t+1)*b.Hidden])
	}
	b.NumValidBlocks++
}

func (b *KimiK31AttnResBank) NumValidBlocksFor() int {
	if b == nil {
		return 0
	}
	return b.NumValidBlocks
}

func KimiK31AttnResScore(prefix []float32, b *KimiK31AttnResBank, scoreProjW, scoreNormW []float32, eps float32) []float32 {
	if b == nil || len(prefix) != b.Tokens*b.Hidden {
		panic("model: kimi-k31 attn-res: prefix shape does not match the bank")
	}
	if len(scoreNormW) != b.Hidden || len(scoreProjW) != b.Hidden {
		panic("model: kimi-k31 attn-res: score weights must be [Hidden]")
	}
	nvb := b.NumValidBlocks
	out := make([]float32, len(prefix))
	if nvb == 0 {
		copy(out, prefix)
		return out
	}
	R := nvb + 1
	normed := make([]float32, b.Hidden)
	scores := make([]float32, R)
	for t := 0; t < b.Tokens; t++ {
		for r := 0; r < R; r++ {
			var v []float32
			if r < nvb {
				v = b.row(t, r)
			} else {
				v = prefix[t*b.Hidden : (t+1)*b.Hidden]
			}
			rmsnormInto(normed, v, scoreNormW, eps)
			scores[r] = dot(normed, scoreProjW)
		}
		probs := softmaxCopyF32(scores)
		acc := out[t*b.Hidden : (t+1)*b.Hidden]
		for r := 0; r < R; r++ {
			p := probs[r]
			if p == 0 {
				continue
			}
			var v []float32
			if r < nvb {
				v = b.row(t, r)
			} else {
				v = prefix[t*b.Hidden : (t+1)*b.Hidden]
			}
			for h := 0; h < b.Hidden; h++ {
				acc[h] += p * v[h]
			}
		}
	}
	return out
}

func KimiK31AttnResAggregate(prefix []float32, b *KimiK31AttnResBank, scoreProjW, scoreNormW, outNormW []float32, eps float32) []float32 {
	if b == nil || len(outNormW) != b.Hidden {
		panic("model: kimi-k31 attn-res: out-norm weight must be [Hidden]")
	}
	mixed := KimiK31AttnResScore(prefix, b, scoreProjW, scoreNormW, eps)
	normed := make([]float32, len(mixed))
	rmsnormInto(normed, mixed, outNormW, eps)
	return normed
}

func softmaxCopyF32(s []float32) []float32 {
	out := append([]float32(nil), s...)
	if len(out) == 0 {
		return out
	}
	m := out[0]
	for _, v := range out[1:] {
		if v > m {
			m = v
		}
	}
	var sum float64
	for i, v := range out {
		e := math.Exp(float64(v - m))
		out[i] = float32(e)
		sum += e
	}
	inv := 1.0 / sum
	for i := range out {
		out[i] *= float32(inv)
	}
	return out
}
