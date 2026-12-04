package model

import (
	"container/list"
	"math"
	"sort"
	"sync"
)

const (
	M4FP4BlockSize     = 16
	M4HiddenSize       = 7168
	M4IntermediateSize = 5120
	M4NumExperts       = 384
	M4TopK             = 4
)

var m4E2M1AbsTable = [8]float32{0, 0.5, 1, 1.5, 2, 3, 4, 6}

func quantizeE2M1Abs(a float32) byte {
	switch {
	case a < 0.25:
		return 0
	case a < 0.75:
		return 1
	case a < 1.25:
		return 2
	case a < 1.75:
		return 3
	case a < 2.5:
		return 4
	case a < 3.5:
		return 5
	case a < 5.0:
		return 6
	default:
		return 7
	}
}

func Quantize1DFP4Block(src []float32) (codes []byte, scales []float32) {
	if len(src) == 0 {
		return nil, nil
	}
	numBlocks := (len(src) + M4FP4BlockSize - 1) / M4FP4BlockSize
	codes = make([]byte, numBlocks*(M4FP4BlockSize/2))
	scales = make([]float32, numBlocks)

	for b := 0; b < numBlocks; b++ {
		start := b * M4FP4BlockSize
		end := start + M4FP4BlockSize
		if end > len(src) {
			end = len(src)
		}
		var amax float32
		for i := start; i < end; i++ {
			if a := float32(math.Abs(float64(src[i]))); a > amax {
				amax = a
			}
		}
		scale := amax / 6.0
		scales[b] = scale
		if scale == 0 {
			continue
		}
		invScale := float32(1.0) / scale
		baseByte := b * (M4FP4BlockSize / 2)
		for i := start; i < end; i++ {
			v := src[i] * invScale
			var sign byte
			if v < 0 {
				sign = 0x08
				v = -v
			}
			nib := sign | quantizeE2M1Abs(v)
			local := i - start
			codes[baseByte+(local>>1)] |= nib << ((local & 1) * 4)
		}
	}
	return codes, scales
}

func Dequantize1DFP4Block(codes []byte, scales []float32, n int) []float32 {
	if n <= 0 {
		return nil
	}
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		nib := (codes[i>>1] >> ((i & 1) * 4)) & 0x0F
		mag := m4E2M1AbsTable[nib&0x07]
		if nib&0x08 != 0 {
			mag = -mag
		}
		out[i] = mag * scales[i>>4]
	}
	return out
}

type M4ExpertKey struct {
	Layer  int
	Expert int
}

type M4ExpertRingStats struct {
	Hits      int64
	Misses    int64
	PageIns   int64
	Evictions int64
}

func (s M4ExpertRingStats) HitRate() float64 {
	total := s.Hits + s.Misses
	if total == 0 {
		return 0
	}
	return float64(s.Hits) / float64(total)
}

type M4ExpertRing struct {
	mu        sync.Mutex
	pinnedCap int
	lruCap    int
	pinned    map[M4ExpertKey]struct{}
	lruMap    map[M4ExpertKey]*list.Element
	lruList   *list.List
	stats     M4ExpertRingStats
}

func NewM4ExpertRing(pinnedCap, lruCap int) *M4ExpertRing {
	if pinnedCap < 0 {
		pinnedCap = 0
	}
	if lruCap < 0 {
		lruCap = 0
	}
	return &M4ExpertRing{
		pinnedCap: pinnedCap,
		lruCap:    lruCap,
		pinned:    make(map[M4ExpertKey]struct{}, pinnedCap),
		lruMap:    make(map[M4ExpertKey]*list.Element, lruCap),
		lruList:   list.New(),
	}
}

func (r *M4ExpertRing) Pin(layer, expert int) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	k := M4ExpertKey{Layer: layer, Expert: expert}
	if _, ok := r.pinned[k]; ok {
		return true
	}
	if len(r.pinned) >= r.pinnedCap {
		return false
	}
	if elem, ok := r.lruMap[k]; ok {
		r.lruList.Remove(elem)
		delete(r.lruMap, k)
	}
	r.pinned[k] = struct{}{}
	return true
}

func (r *M4ExpertRing) admitLocked(k M4ExpertKey) {
	if r.lruCap <= 0 {
		return
	}
	if r.lruList.Len() >= r.lruCap {
		tail := r.lruList.Back()
		if tail != nil {
			evicted := tail.Value.(M4ExpertKey)
			r.lruList.Remove(tail)
			delete(r.lruMap, evicted)
			r.stats.Evictions++
		}
	}
	elem := r.lruList.PushFront(k)
	r.lruMap[k] = elem
	r.stats.PageIns++
}

func (r *M4ExpertRing) PrefetchBatch(layer int, experts []int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, e := range experts {
		k := M4ExpertKey{Layer: layer, Expert: e}
		if _, ok := r.pinned[k]; ok {
			continue
		}
		if elem, ok := r.lruMap[k]; ok {
			r.lruList.MoveToFront(elem)
			continue
		}
		r.admitLocked(k)
	}
}

func (r *M4ExpertRing) Acquire(layer, expert int) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	k := M4ExpertKey{Layer: layer, Expert: expert}
	if _, ok := r.pinned[k]; ok {
		r.stats.Hits++
		return true
	}
	if elem, ok := r.lruMap[k]; ok {
		r.lruList.MoveToFront(elem)
		r.stats.Hits++
		return true
	}
	r.stats.Misses++
	r.admitLocked(k)
	return false
}

func (r *M4ExpertRing) Stats() M4ExpertRingStats {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.stats
}

func RunM4BatchedMoEPrefillPanel(m *Model, layer int, x [][]float32) [][]float32 {
	P := len(x)
	if P == 0 {
		return nil
	}
	cfg := m.Cfg
	H := cfg.HiddenSize
	I := cfg.expertIntermediate()
	mat := f32Kernel{m}

	deltas := make([][]float32, P)
	for q := range deltas {
		deltas[q] = make([]float32, H)
	}

	type routedPos struct {
		pos    int
		weight float32
	}
	gathered := make(map[int][]routedPos)
	for q := 0; q < P; q++ {
		for _, pk := range glmRoute(m, layer, x[q], mat) {
			gathered[pk.expert] = append(gathered[pk.expert], routedPos{pos: q, weight: pk.weight})
		}
	}

	experts := make([]int, 0, len(gathered))
	for e := range gathered {
		experts = append(experts, e)
	}
	sort.Ints(experts)

	for _, e := range experts {
		grp := gathered[e]
		n := len(grp)
		xg := make([]float32, n*H)
		for r, g := range grp {
			copy(xg[r*H:(r+1)*H], x[g.pos])
		}
		gOut := matMulBatch(m.tensor(expertName(layer, e, "gate_proj.weight")), xg, I, H, n)
		uOut := matMulBatch(m.tensor(expertName(layer, e, "up_proj.weight")), xg, I, H, n)
		for i := range gOut {
			gOut[i] = act(gOut[i], cfg) * uOut[i]
		}
		dOut := matMulBatch(m.tensor(expertName(layer, e, "down_proj.weight")), gOut, H, I, n)
		for r, g := range grp {
			drow := dOut[r*H : (r+1)*H]
			dst := deltas[g.pos]
			w := g.weight
			for i := 0; i < H; i++ {
				dst[i] += w * drow[i]
			}
		}
	}

	if cfg.NSharedExperts > 0 && m.hasWeight(layerName(layer, "mlp.shared_experts.gate_proj.weight")) {
		for q := 0; q < P; q++ {
			shared := glmSharedExperts(m, layer, x[q], mat)
			for i := 0; i < H; i++ {
				deltas[q][i] += shared[i]
			}
		}
	}
	return deltas
}
