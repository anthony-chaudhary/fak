package model

import "math"

const NumDraftLayers = 5

type DSparkStats struct {
	Proposals int
	Accepted  int
	Drafted   int
}

func (s DSparkStats) AcceptanceRate() float64 {
	if s.Drafted == 0 {
		return 0
	}
	return float64(s.Accepted) / float64(s.Drafted)
}

type M4DSparkDraft struct {
	NumLayers int
	Stats     DSparkStats
}

func NewM4DSparkDraft() *M4DSparkDraft {
	return &M4DSparkDraft{NumLayers: NumDraftLayers}
}

func FuseDSparkTaps(taps [][]float32, alphas []float32, normWeight []float32, eps float32, normGain1p bool) []float32 {
	n := len(normWeight)
	if n == 0 || len(taps) == 0 || len(alphas) != len(taps) {
		return nil
	}
	for _, tap := range taps {
		if len(tap) != n {
			return nil
		}
	}

	out := make([]float32, n)
	var ss float64
	for i := 0; i < n; i++ {
		var v float32
		for t := range taps {
			v += alphas[t] * taps[t][i]
		}
		out[i] = v
		ss += float64(v) * float64(v)
	}

	s := float32(1.0 / math.Sqrt(ss/float64(n)+float64(eps)))
	for i := 0; i < n; i++ {
		w := normWeight[i]
		if normGain1p {
			w = 1 + w
		}
		out[i] = out[i] * s * w
	}
	return out
}

func (d *M4DSparkDraft) Propose(ctxHidden [][]float32, k int, stepFn func(pos int, prevTok int) []float32) []int {
	if k <= 0 || stepFn == nil {
		return nil
	}
	draft := make([]int, 0, k)
	prevTok := 0
	basePos := len(ctxHidden)
	for i := 0; i < k; i++ {
		logits := stepFn(basePos+i, prevTok)
		if len(logits) == 0 {
			break
		}
		tok := int(argmaxFloat32(logits))
		draft = append(draft, tok)
		prevTok = tok
	}
	if d != nil {
		d.Stats.Proposals++
		d.Stats.Drafted += len(draft)
	}
	return draft
}

func (d *M4DSparkDraft) VerifyDSparkDraft(draftToks []int, targetLogitsFn func(tokens []int) [][]float32) (accepted []int, bonusTok int, acceptCount int) {
	if targetLogitsFn == nil {
		return nil, -1, 0
	}
	logitsPerPos := targetLogitsFn(draftToks)
	bonusTok = -1
	for i := 0; i < len(draftToks) && i < len(logitsPerPos); i++ {
		if len(logitsPerPos[i]) == 0 {
			break
		}
		targetTok := int(argmaxFloat32(logitsPerPos[i]))
		if targetTok != draftToks[i] {
			bonusTok = targetTok
			if d != nil {
				d.Stats.Accepted += acceptCount
			}
			return accepted, bonusTok, acceptCount
		}
		accepted = append(accepted, targetTok)
		acceptCount++
	}
	if acceptCount == len(draftToks) && len(logitsPerPos) > len(draftToks) && len(logitsPerPos[len(draftToks)]) > 0 {
		bonusTok = int(argmaxFloat32(logitsPerPos[len(draftToks)]))
	}
	if d != nil {
		d.Stats.Accepted += acceptCount
	}
	return accepted, bonusTok, acceptCount
}
