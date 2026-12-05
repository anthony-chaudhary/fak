package model

import (
	"math"

	"github.com/anthony-chaudhary/fak/internal/mathx"
)

type ChoiceScore struct {
	SumLogprob  float64
	ContLen     int
	GreedyExact bool
}

func (c ChoiceScore) NormLogprob() float64 {
	if c.ContLen == 0 {
		return 0
	}
	return c.SumLogprob / float64(c.ContLen)
}

func (m *Model) ScoreChoice(promptIDs, contIDs []int) ChoiceScore {
	full := make([]int, 0, len(promptIDs)+len(contIDs))
	full = append(full, promptIDs...)
	full = append(full, contIDs...)
	act := m.Forward(full)
	sum, n, greedy := scoreContinuation(act.Logits, len(promptIDs), contIDs)
	return ChoiceScore{SumLogprob: sum, ContLen: n, GreedyExact: greedy}
}

func scoreContinuation(logits [][]float32, promptLen int, contIDs []int) (sumLogprob float64, contLen int, greedyExact bool) {
	if promptLen < 1 || len(contIDs) == 0 {
		return 0, len(contIDs), false
	}
	greedyExact = true
	for i, tok := range contIDs {
		pos := promptLen + i // position of this continuation token in the full sequence
		row := pos - 1       // the logits that predict it
		if row < 0 || row >= len(logits) {
			return 0, len(contIDs), false
		}
		sumLogprob += logSoftmaxAt(logits[row], tok)
		if mathx.ArgmaxF32(logits[row]) != tok {
			greedyExact = false
		}
	}
	return sumLogprob, len(contIDs), greedyExact
}

func logSoftmaxAt(row []float32, tok int) float64 {
	if tok < 0 || tok >= len(row) {
		return math.Inf(-1)
	}
	maxv := row[0]
	for _, v := range row[1:] {
		if v > maxv {
			maxv = v
		}
	}
	var sumExp float64
	for _, v := range row {
		sumExp += math.Exp(float64(v - maxv))
	}
	return float64(row[tok]-maxv) - math.Log(sumExp)
}

func AccNorm(choices []ChoiceScore) (predicted int, norm []float64) {
	if len(choices) == 0 {
		return -1, nil
	}
	norm = make([]float64, len(choices))
	best, bestScore := 0, math.Inf(-1)
	for i, c := range choices {
		norm[i] = c.NormLogprob()
		if norm[i] > bestScore {
			best, bestScore = i, norm[i]
		}
	}
	return best, norm
}
