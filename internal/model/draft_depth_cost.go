package model

import (
	"errors"
	"math"
)

// DraftDepthMaxRows is the widest verify window a draft-depth cost table holds.
const DraftDepthMaxRows = 32

var (
	ErrDraftDepthVerifyTable = errors.New("model: draft depth verify table out of shape")
	// ErrDraftDepthRegimeInvalid refuses a kernel-regime width below 1.
	ErrDraftDepthRegimeInvalid  = errors.New("model: draft depth regime must be at least 1")
	ErrDraftDepthMostOutOfRange = errors.New("model: draft depth most out of range")
	// ErrDraftDepthPowerInvalid refuses a non-positive confidence power.
	ErrDraftDepthPowerInvalid = errors.New("model: draft depth power must be positive")
)

func roundDraftDepth4(v float64) float64 {
	return math.Round(v*1e4) / 1e4
}

type DraftDepthCosts struct {
	Verify [DraftDepthMaxRows + 1]float64
	Rows   int
	Level  float64
}

func NewDraftDepthCosts(verify []float64, level float64, regime int) (DraftDepthCosts, error) {
	rows := len(verify) - 1
	if rows < 2 || rows > DraftDepthMaxRows {
		return DraftDepthCosts{}, ErrDraftDepthVerifyTable
	}
	if regime < 1 {
		return DraftDepthCosts{}, ErrDraftDepthRegimeInvalid
	}
	if level < 0 {
		level = 0
	}
	sums := make([]float64, 0, rows-1)
	counts := make([]int, 0, rows-1)
	first := 0 // index of the first pool a row may join; a regime's first row keeps its own ms
	for r := 2; r <= rows; r++ {
		if (r-1)%regime == 0 {
			first = len(sums) + 1
		}
		sums = append(sums, verify[r]-verify[r-1])
		counts = append(counts, 1)
		for len(sums) > first+1 && sums[len(sums)-2]*float64(counts[len(sums)-1]) < sums[len(sums)-1]*float64(counts[len(sums)-2]) {
			i := len(sums) - 2
			sums[i] += sums[i+1]
			counts[i] += counts[i+1]
			sums = sums[:i+1]
			counts = counts[:i+1]
		}
	}
	c := DraftDepthCosts{Rows: rows, Level: roundDraftDepth4(level)}
	c.Verify[1] = verify[1]
	at := 2
	for i := range sums {
		base := c.Verify[at-1]
		for j := 0; j < counts[i]; j++ {
			c.Verify[at] = base + sums[i]/float64(counts[i])*float64(j+1)
			at++
		}
	}
	for i := 1; i < at; i++ {
		c.Verify[i] = roundDraftDepth4(c.Verify[i])
	}
	return c, nil
}

func (c DraftDepthCosts) Row(k int) float64 {
	if c.Rows < 2 || c.Rows > DraftDepthMaxRows || k < 1 || k >= c.Rows {
		return 0
	}
	d := c.Verify[k+1] - c.Verify[k]
	if d < 0 {
		return 0
	}
	return d
}

type DraftDepthRule struct {
	costs  DraftDepthCosts
	most   int
	floor  *float64
	power  float64
	weight float64
	tokens float64
	ms     float64
}

func NewDraftDepthRule(costs DraftDepthCosts, most int, floor *float64, power float64) (*DraftDepthRule, error) {
	if costs.Rows < 2 || costs.Rows > DraftDepthMaxRows {
		return nil, ErrDraftDepthVerifyTable
	}
	if most < 1 || most > costs.Rows-1 {
		return nil, ErrDraftDepthMostOutOfRange
	}
	if !(power > 0) {
		return nil, ErrDraftDepthPowerInvalid
	}
	return &DraftDepthRule{
		costs:  costs,
		most:   most,
		floor:  floor,
		power:  power,
		weight: 0.125,
		tokens: 2.0,
		ms:     costs.Verify[2] + costs.Level,
	}, nil
}

// Rate is the tokens a ms the recent rounds earned, by the cost model.
func (r *DraftDepthRule) Rate() float64 {
	return r.tokens / r.ms
}

// Tokens reports the current tokens-per-round EMA.
func (r *DraftDepthRule) Tokens() float64 {
	return r.tokens
}

// MS reports the current modeled round-cost EMA in ms.
func (r *DraftDepthRule) MS() float64 {
	return r.ms
}

func (r *DraftDepthRule) Keep(k int, run float64) bool {
	if k < 1 || k >= r.costs.Rows {
		return false
	}
	if k == 1 {
		return true
	}
	if r.floor != nil {
		return run >= *r.floor
	}
	return math.Pow(run, r.power) >= r.Rate()*r.costs.Row(k)
}

func (r *DraftDepthRule) More(k int, run float64) bool {
	if k >= r.most {
		return false
	}
	if r.floor != nil {
		return run >= *r.floor
	}
	return math.Pow(run, r.power) >= r.Rate()*(r.costs.Row(k+1)+r.costs.Level)
}

func (r *DraftDepthRule) Done(tokens, rows, levels int) {
	if rows < 1 || rows > r.costs.Rows {
		return
	}
	if levels < 0 {
		levels = 0
	}
	r.tokens += r.weight * (float64(tokens) - r.tokens)
	r.ms += r.weight * (r.costs.Verify[rows] + float64(levels)*r.costs.Level - r.ms)
}

const (
	SpeculationBackoffMinPlain = 8
	SpeculationBackoffMaxPlain = 256
	SpeculationBackoffResetWin = 1.10
)

type SpeculationBackoff struct {
	next  int // plain steps the next loss buys; 0 reads as the minimum
	left  int // plain steps still owed before the next probe
	loses int
}

func (b *SpeculationBackoff) Speculate() bool {
	if b.left > 0 {
		b.left--
		return false
	}
	return true
}

func (b *SpeculationBackoff) Observe(speedup float64) {
	if b.next == 0 {
		b.next = SpeculationBackoffMinPlain
	}
	switch {
	case math.IsNaN(speedup) || math.IsInf(speedup, 0) || speedup < 1:
		b.left = b.next
		b.next = min(2*b.next, SpeculationBackoffMaxPlain)
		b.loses++
	case speedup >= SpeculationBackoffResetWin:
		b.next = SpeculationBackoffMinPlain
	}
}

// PlainLeft reports the plain steps still owed before the next probe.
func (b *SpeculationBackoff) PlainLeft() int { return b.left }

// NextPlain reports the plain interval the next loss will buy.
func (b *SpeculationBackoff) NextPlain() int {
	if b.next == 0 {
		return SpeculationBackoffMinPlain
	}
	return b.next
}

// Losses reports how many speculative steps lost to plain decode.
func (b *SpeculationBackoff) Losses() int { return b.loses }
