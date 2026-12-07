package ggufload

import "fmt"

type PrefillChunkBounds struct {
	FlagName string
	Default  int
	Min      int
	Max      int
}

var DefaultPrefillChunkBounds = PrefillChunkBounds{
	FlagName: "native-qwen-q4k-prefill-chunk-tokens",
	Default:  512,
	Min:      64,
	Max:      8192,
}

func ContextScaledPrefillChunk(ctxTokens, requested int) int {
	if requested > 0 {
		return requested
	}
	if ctxTokens >= 1048576 {
		return 64
	}
	if ctxTokens >= 524288 {
		return 256
	}
	return DefaultPrefillChunkBounds.Default
}

func ValidatePrefillChunkTokens(flagName string, tokens, minTokens, maxTokens int) error {
	if tokens < minTokens || tokens > maxTokens {
		return fmt.Errorf("--%s=%d: want %d..%d", flagName, tokens, minTokens, maxTokens)
	}
	return nil
}

func (b PrefillChunkBounds) Validate(tokens int) error {
	return ValidatePrefillChunkTokens(b.FlagName, tokens, b.Min, b.Max)
}

type PrefillSegment struct {
	Row  int
	Pos0 int
	Off  int
	N    int
	Last bool
}

type PrefillChunkPlanner struct {
	ChunkTokens     int
	MixedPromptCap  int
	BaseChunkTokens int
}

func (p PrefillChunkPlanner) NextChunk(lens, cursor []int) []PrefillSegment {
	T := p.ChunkTokens
	if T <= 0 {
		return nil
	}
	var segs []PrefillSegment
	used := 0
	for row, n := range lens {
		for cursor[row] < n && used < T {
			done := cursor[row]
			take := min(T-used, n-done)
			segs = append(segs, PrefillSegment{Row: row, Pos0: done, Off: used, N: take, Last: done+take == n})
			used += take
			cursor[row] = done + take
		}
	}
	return segs
}

func (p PrefillChunkPlanner) PlanAll(lens []int) [][]PrefillSegment {
	cursor := make([]int, len(lens))
	var chunks [][]PrefillSegment
	for segs := p.NextChunk(lens, cursor); len(segs) > 0; segs = p.NextChunk(lens, cursor) {
		chunks = append(chunks, segs)
	}
	return chunks
}

func (p PrefillChunkPlanner) PlanMixed(lens, cursor, decoding []int) []PrefillSegment {
	T := p.ChunkTokens
	limit := p.MixedPromptCap
	budget := T - len(decoding)
	if len(decoding) > 0 {
		budget = min(limit, budget)
	}
	left := max(budget, 0)
	take := make([]int, len(lens))
	for row := range lens {
		if rem := lens[row] - cursor[row]; rem > 0 {
			take[row] = min(rem, limit, left)
			left -= take[row]
		}
	}
	for row := range lens {
		if rem := lens[row] - cursor[row] - take[row]; rem > 0 && left > 0 {
			extra := min(rem, left)
			take[row] += extra
			left -= extra
		}
	}
	var segs []PrefillSegment
	off := 0
	for row, n := range take {
		if n == 0 {
			continue
		}
		segs = append(segs, PrefillSegment{Row: row, Pos0: cursor[row], Off: off, N: n, Last: cursor[row]+n == lens[row]})
		off += n
	}
	for _, row := range decoding {
		segs = append(segs, PrefillSegment{Row: row, Pos0: cursor[row], Off: off, N: 1, Last: true})
		off++
	}
	return segs
}

func (p PrefillChunkPlanner) ChunkLadder(want int) []int {
	base := p.BaseChunkTokens
	if base <= 0 {
		base = 512
	}
	ladder := []int{want}
	for _, rung := range []int{1024, base, 256, 128, 64} {
		if rung < want {
			ladder = append(ladder, rung)
		}
	}
	return ladder
}

type CohortMemoryShape struct {
	ModelFamily   string
	Layers        int
	Hidden        int
	ExpertWidth   int
	Vocab         int
	Rows          int
	ContextTokens int
	ChunkTokens   int
	KVHalf        bool
}

type BatchMemoryPricer interface {
	CohortStateBytes(shape CohortMemoryShape) (int64, error)
	PrefillArenaBytes(shape CohortMemoryShape) (int64, error)
}
