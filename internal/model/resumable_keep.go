package model

type GroupShape int

const (
	ShapeFull GroupShape = iota
	// ShapeSlidingWindow reads only the trailing window of blocks.
	ShapeSlidingWindow
	ShapeRecurrent
)

type CacheGroup struct {
	// Shape selects the hit rule.
	Shape          GroupShape
	BlocksInWindow int
	// Published holds the per-block publication flags for the request's row.
	Published []bool
}

func (g CacheGroup) LongestHit(numBlocks int) int {
	if numBlocks <= 0 {
		return 0
	}
	n := numBlocks
	if n > len(g.Published) {
		n = len(g.Published)
	}
	switch g.Shape {
	case ShapeFull:
		return fullLongestHit(g.Published[:n])
	case ShapeSlidingWindow:
		return slidingWindowLongestHit(g.Published[:n], g.BlocksInWindow)
	case ShapeRecurrent:
		return recurrentLongestHit(g.Published[:n])
	default:
		return 0
	}
}

func (g CacheGroup) HasFullPrefixDependency() bool {
	return g.Shape == ShapeFull
}

func fullLongestHit(published []bool) int {
	for i, ok := range published {
		if !ok {
			return i
		}
	}
	return len(published)
}

func slidingWindowLongestHit(published []bool, blocksInWindow int) int {
	if blocksInWindow < 1 {
		blocksInWindow = 1
	}
	run := 0
	for idx := len(published) - 1; idx >= 0; idx-- {
		if !published[idx] {
			run = 0
			continue
		}
		run++
		if run >= blocksInWindow {
			return idx + run
		}
	}
	return run
}

func recurrentLongestHit(published []bool) int {
	for idx := len(published) - 1; idx >= 0; idx-- {
		if published[idx] {
			return idx + 1
		}
	}
	return 0
}

type ResumableKeepPolicy struct {
	// BlockSize is tokens per page/block.
	BlockSize            int
	HandlesEndOfPrompt   bool
	HandlesAnyCheckpoint bool
}

func NewResumableKeepPolicy(blockSize int, handlesEndOfPrompt, handlesAnyCheckpoint bool) *ResumableKeepPolicy {
	if blockSize <= 0 {
		blockSize = 1
	}
	return &ResumableKeepPolicy{
		BlockSize:            blockSize,
		HandlesEndOfPrompt:   handlesEndOfPrompt,
		HandlesAnyCheckpoint: handlesAnyCheckpoint,
	}
}

// ResumableState is where a request can currently resume.
type ResumableState struct {
	Boundaries   []int
	CommittedIdx int
}

// NewResumableState returns the initial per-request state.
func NewResumableState() ResumableState {
	return ResumableState{CommittedIdx: -1}
}

func (p *ResumableKeepPolicy) Step(req *ResumableState, committedIdx, promptLength int, groups ...CacheGroup) []int {
	if req.CommittedIdx == committedIdx && len(req.Boundaries) <= 1 {
		return req.Boundaries
	}
	committedBlocks := committedIdx / p.BlockSize
	candidates := make([]int, 0, 2)
	if p.HandlesEndOfPrompt {
		if replay, ok := DistinctReplayBoundary(promptLength, req.CommittedIdx, committedIdx, p.BlockSize); ok {
			candidates = append(candidates, replay)
		}
	}
	candidates = append(candidates, committedBlocks)
	keep := make([]int, 0, len(candidates))
	for _, b := range candidates {
		if p.ResumableAt(b, committedBlocks, groups...) {
			keep = append(keep, b)
		}
	}
	req.Boundaries = keep
	req.CommittedIdx = committedIdx
	return keep
}

func (p *ResumableKeepPolicy) ResumableAt(numBlocks, committedBlocks int, groups ...CacheGroup) bool {
	if numBlocks <= 0 || numBlocks > committedBlocks {
		return false
	}
	for _, g := range groups {
		if g.LongestHit(numBlocks) != numBlocks {
			return false
		}
	}
	return true
}

func DistinctReplayBoundary(promptLength, start, end, blockSize int) (boundary int, ok bool) {
	if promptLength%blockSize != 0 || !(start < promptLength && promptLength <= end) {
		return 0, false
	}
	b := promptLength/blockSize - 1
	if b <= 0 {
		return 0, false
	}
	return b, true
}

func (p *ResumableKeepPolicy) PublishesStates(req *ResumableState, committedIdx, processedLength, promptLength int) bool {
	if !p.HandlesEndOfPrompt {
		return true
	}
	replay, ok := DistinctReplayBoundary(promptLength, committedIdx, processedLength, p.BlockSize)
	if !ok {
		return true
	}
	for _, b := range req.Boundaries {
		if b == replay {
			return false
		}
	}
	return true
}

func SlidingWindowTrim(blocksInWindow, committedDepth int, keep ...int) (firstNeeded, end int) {
	end = committedDepth
	for _, k := range keep {
		if k < end {
			end = k
		}
	}
	firstNeeded = end - blocksInWindow
	if firstNeeded < 0 {
		firstNeeded = 0
	}
	return firstNeeded, end
}

func FullGroupTrim(committedDepth int, keep ...int) (firstNeeded, end int) {
	return 0, committedDepth
}

func (p *ResumableKeepPolicy) StreamedLeaves(groups ...CacheGroup) []bool {
	streamed := make([]bool, len(groups))
	for i, g := range groups {
		streamed[i] = g.HasFullPrefixDependency() || !p.HandlesAnyCheckpoint
	}
	return streamed
}
