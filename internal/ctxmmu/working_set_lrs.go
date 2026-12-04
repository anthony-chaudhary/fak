package ctxmmu

import (
	"errors"
	"math"
	"sort"
	"sync"
)

var (
	ErrInvalidWorkingSetPartition = errors.New("ctxmmu: invalid working-set layout")
	ErrWorkingSetOutOfBounds      = errors.New("ctxmmu: working-set block index out of bounds")
)

type WorkingSetPartition struct {
	W              int
	SinkBlocks     int
	LocalBlocks    int
	LocalSlotStart int
	TailSlot       int
}

func NewWorkingSetPartition(w, sinkBlocks, localBlocks int) (WorkingSetPartition, error) {
	if w <= 0 || sinkBlocks < 0 || localBlocks < 1 || sinkBlocks+localBlocks > w {
		return WorkingSetPartition{}, ErrInvalidWorkingSetPartition
	}
	return WorkingSetPartition{
		W:              w,
		SinkBlocks:     sinkBlocks,
		LocalBlocks:    localBlocks,
		LocalSlotStart: w - localBlocks,
		TailSlot:       w - 1,
	}, nil
}

func (l WorkingSetPartition) SparseCount() int {
	return l.LocalSlotStart - l.SinkBlocks
}

func (l WorkingSetPartition) LocalRingLen() int {
	return l.TailSlot - l.LocalSlotStart
}

func (l WorkingSetPartition) IsSinkSlot(slot int) bool {
	return slot >= 0 && slot < l.SinkBlocks
}

func (l WorkingSetPartition) IsSparseSlot(slot int) bool {
	return slot >= l.SinkBlocks && slot < l.LocalSlotStart
}

func (l WorkingSetPartition) IsLocalRingSlot(slot int) bool {
	return slot >= l.LocalSlotStart && slot < l.TailSlot
}

func (l WorkingSetPartition) IsTailSlot(slot int) bool {
	return slot == l.TailSlot
}

type TransferBatch struct {
	SrcCPUBlocks  []int
	DstGPUSlots   []int
	PredictedTopK []int
	CacheHits     int
	TotalMisses   int
	Admitted      int
}

func PropagateSuccessorScores(scores []float64) []float64 {
	out := make([]float64, len(scores))
	copy(out, scores)
	PropagateSuccessorScoresInPlace(out)
	return out
}

func PropagateSuccessorScoresInPlace(scores []float64) {
	if len(scores) <= 1 {
		return
	}
	prev := make([]float64, len(scores)-1)
	copy(prev, scores[:len(scores)-1])
	negInf := math.Inf(-1)
	for i, p := range prev {
		cur := scores[i+1]
		if !isFiniteScore(p) || !isFiniteScore(cur) {
			continue
		}
		prop := math.Nextafter(p, negInf)
		if prop > cur {
			scores[i+1] = prop
		}
	}
}

func isFiniteScore(v float64) bool {
	return !math.IsInf(v, 0) && !math.IsNaN(v)
}

type WorkingSetLRS struct {
	mu               sync.Mutex
	layout           WorkingSetPartition
	gpuToCPU         []int
	cpuToGPU         []int
	lastSelectedStep []int64
}

func NewWorkingSetLRS(layout WorkingSetPartition, maxCPUBlocks int) (*WorkingSetLRS, error) {
	if layout.W <= 0 || layout.SinkBlocks < 0 || layout.LocalBlocks < 1 || layout.SinkBlocks+layout.LocalBlocks > layout.W {
		return nil, ErrInvalidWorkingSetPartition
	}
	if maxCPUBlocks < 0 {
		return nil, ErrWorkingSetOutOfBounds
	}
	g2c := make([]int, layout.W)
	for i := range g2c {
		g2c[i] = -1
	}
	c2g := make([]int, maxCPUBlocks)
	for i := range c2g {
		c2g[i] = -1
	}
	return &WorkingSetLRS{
		layout:           layout,
		gpuToCPU:         g2c,
		cpuToGPU:         c2g,
		lastSelectedStep: make([]int64, layout.W),
	}, nil
}

func (ws *WorkingSetLRS) Partition() WorkingSetPartition {
	return ws.layout
}

func (ws *WorkingSetLRS) GPUToCPU() []int {
	ws.mu.Lock()
	defer ws.mu.Unlock()
	out := make([]int, len(ws.gpuToCPU))
	copy(out, ws.gpuToCPU)
	return out
}

func (ws *WorkingSetLRS) CPUToGPU() []int {
	ws.mu.Lock()
	defer ws.mu.Unlock()
	out := make([]int, len(ws.cpuToGPU))
	copy(out, ws.cpuToGPU)
	return out
}

func (ws *WorkingSetLRS) LastSelectedStep() []int64 {
	ws.mu.Lock()
	defer ws.mu.Unlock()
	out := make([]int64, len(ws.lastSelectedStep))
	copy(out, ws.lastSelectedStep)
	return out
}

type scoredBlock struct {
	block int
	score float64
}

type victimSlot struct {
	slot  int
	empty bool
	lrs   int64
}

func (ws *WorkingSetLRS) DeltaSelectAndEvict(
	scores []float64,
	step int64,
	localStartBlk int,
	numValidBlocks int,
	transferCapC int,
) (TransferBatch, error) {
	if ws == nil {
		return TransferBatch{}, ErrInvalidWorkingSetPartition
	}
	ws.mu.Lock()
	defer ws.mu.Unlock()

	if numValidBlocks < 0 || numValidBlocks > len(scores) || numValidBlocks > len(ws.cpuToGPU) {
		return TransferBatch{}, ErrWorkingSetOutOfBounds
	}

	sinkBlocks := ws.layout.SinkBlocks
	localSlotStart := ws.layout.LocalSlotStart
	sCnt := ws.layout.SparseCount()

	eligibleEnd := numValidBlocks
	if localStartBlk < eligibleEnd {
		eligibleEnd = localStartBlk
	}
	if eligibleEnd < sinkBlocks {
		eligibleEnd = sinkBlocks
	}
	numEligible := eligibleEnd - sinkBlocks
	k := minInt(sCnt, numEligible)
	if k == 0 {
		return TransferBatch{}, nil
	}

	candidates := make([]scoredBlock, 0, numEligible)
	for b := sinkBlocks; b < eligibleEnd; b++ {
		sc := scores[b]
		if math.IsNaN(sc) {
			sc = math.Inf(-1)
		}
		candidates = append(candidates, scoredBlock{block: b, score: sc})
	}
	sort.Slice(candidates, func(i, j int) bool {
		if candidates[i].score != candidates[j].score {
			return candidates[i].score > candidates[j].score
		}
		return candidates[i].block < candidates[j].block
	})

	topkCPU := make([]int, k)
	for i := 0; i < k; i++ {
		topkCPU[i] = candidates[i].block
	}

	protected := make([]bool, sCnt)
	var missCandidates []int
	hits := 0
	misses := 0

	for _, blk := range topkCPU {
		resSlot := ws.cpuToGPU[blk]
		if resSlot >= sinkBlocks && resSlot < localSlotStart {
			protected[resSlot-sinkBlocks] = true
			ws.lastSelectedStep[resSlot] = step
			hits++
		} else if resSlot < 0 {
			misses++
			missCandidates = append(missCandidates, blk)
		}
	}

	if transferCapC <= 0 {
		return TransferBatch{
			PredictedTopK: topkCPU,
			CacheHits:     hits,
			TotalMisses:   misses,
			Admitted:      0,
		}, nil
	}

	cEff := minInt(transferCapC, minInt(k, sCnt))
	if len(missCandidates) > cEff {
		missCandidates = missCandidates[:cEff]
	}

	var victims []victimSlot
	for rel := 0; rel < sCnt; rel++ {
		slot := sinkBlocks + rel
		if ws.gpuToCPU[slot] < 0 {
			victims = append(victims, victimSlot{slot: slot, empty: true})
		} else if !protected[rel] {
			victims = append(victims, victimSlot{slot: slot, empty: false, lrs: ws.lastSelectedStep[slot]})
		}
	}
	sort.Slice(victims, func(i, j int) bool {
		if victims[i].empty != victims[j].empty {
			return victims[i].empty
		}
		if victims[i].lrs != victims[j].lrs {
			return victims[i].lrs < victims[j].lrs
		}
		return victims[i].slot < victims[j].slot
	})

	admitCount := minInt(len(missCandidates), len(victims))
	srcBlocks := make([]int, admitCount)
	dstSlots := make([]int, admitCount)
	for i := 0; i < admitCount; i++ {
		srcCPU := missCandidates[i]
		dstSlot := victims[i].slot
		oldCPU := ws.gpuToCPU[dstSlot]
		if oldCPU >= 0 && oldCPU < len(ws.cpuToGPU) {
			ws.cpuToGPU[oldCPU] = -1
		}
		ws.cpuToGPU[srcCPU] = dstSlot
		ws.gpuToCPU[dstSlot] = srcCPU
		ws.lastSelectedStep[dstSlot] = step
		srcBlocks[i] = srcCPU
		dstSlots[i] = dstSlot
	}

	return TransferBatch{
		SrcCPUBlocks:  srcBlocks,
		DstGPUSlots:   dstSlots,
		PredictedTopK: topkCPU,
		CacheHits:     hits,
		TotalMisses:   misses,
		Admitted:      admitCount,
	}, nil
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
