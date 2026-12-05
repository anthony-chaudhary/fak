package model

import (
	"fmt"
	"math"
)

type V41AttentionRole int

const (
	V41AttentionRolePerLayer V41AttentionRole = iota
	V41AttentionRoleKVSource
	V41AttentionRoleReader
)

func v41AttentionRoles(cfg Config) map[int]V41AttentionRole {
	roles := make(map[int]V41AttentionRole, cfg.NumLayers)
	d41 := cfg.DeepSeekV41
	if d41 == nil {
		return roles
	}
	for _, src := range d41.KVSourceLayerIDs {
		if src >= 0 && src < cfg.NumLayers && v41CompressRatioAt(cfg, src) != 0 {
			roles[src] = V41AttentionRoleKVSource
		}
	}
	nearest := -1
	for l := 0; l < cfg.NumLayers; l++ {
		if v41CompressRatioAt(cfg, l) == 0 {
			continue
		}
		if roles[l] == V41AttentionRoleKVSource {
			nearest = l
			continue
		}
		if _, isSource := roles[l]; isSource {
			continue
		}
		if nearest >= 0 {
			roles[l] = V41AttentionRoleReader
		}
	}
	return roles
}

func v41CompressRatioAt(cfg Config, layer int) int {
	if cfg.DeepSeekV41 == nil || layer < 0 || layer >= len(cfg.DeepSeekV41.CompressRatios) {
		return 0
	}
	return cfg.DeepSeekV41.CompressRatios[layer]
}

func v41AttentionRatioImplemented(ratio int) bool {
	switch ratio {
	case 0, 1, 2:
		return true
	default:
		return false
	}
}

type V41AttentionPlan struct {
	Layer              int
	Role               V41AttentionRole
	Ratio              int
	KVSourceLayer      int
	IndexSourceLayer   int
	CandidateSource    int
	CandidateTopKBlock int
	CandidateBlockSize int
	TopKWidth          int
}

func (p V41AttentionPlan) topKWidth() int { return p.TopKWidth }

func (p V41AttentionPlan) kvGroupSize(cfg Config) int {
	ratio := p.Ratio
	if p.Role == V41AttentionRoleReader && p.KVSourceLayer >= 0 {
		ratio = v41CompressRatioAt(cfg, p.KVSourceLayer)
	}
	return maxInt(ratio, 1)
}

func v41AttentionPlanFor(cfg Config, layer int, roles map[int]V41AttentionRole) (V41AttentionPlan, error) {
	p := V41AttentionPlan{
		Layer:            layer,
		Role:             V41AttentionRolePerLayer,
		Ratio:            v41CompressRatioAt(cfg, layer),
		KVSourceLayer:    -1,
		IndexSourceLayer: -1,
		CandidateSource:  -1,
	}
	if p.Ratio < 0 {
		return p, v41StageErr(v41StageCompress, layer,
			fmt.Errorf("%w: layer %d declares malformed compressor ratio %d", ErrV41ForwardStage, layer, p.Ratio))
	}
	if !v41AttentionRatioImplemented(p.Ratio) {
		return p, v41StageErr(v41StageCompress, layer,
			fmt.Errorf("%w: layer %d declares compressor ratio %d, which is not an implemented V4.1 attention variant", ErrV41ForwardStage, layer, p.Ratio))
	}
	if p.Ratio == 0 {
		return p, nil
	}
	if role, ok := roles[layer]; ok {
		p.Role = role
	}
	d41 := cfg.DeepSeekV41
	if d41 != nil {
		for _, src := range d41.KVSourceLayerIDs {
			if src >= 0 && src <= layer && v41CompressRatioAt(cfg, src) != 0 && (p.KVSourceLayer < 0 || src > p.KVSourceLayer) {
				p.KVSourceLayer = src
			}
		}
		for _, src := range d41.IndexSourceLayerIDs {
			if src >= 0 && src <= layer && indexSourceAt(d41, src) && (p.IndexSourceLayer < 0 || src > p.IndexSourceLayer) {
				p.IndexSourceLayer = src
			}
		}
		if d41.CandidateSourceLayerID >= 0 && d41.CandidateSourceLayerID <= layer {
			p.CandidateSource = d41.CandidateSourceLayerID
			p.CandidateTopKBlock = d41.CandidateTopKBlocks
			p.CandidateBlockSize = d41.CandidateBlockSize
		}
		if indexSourceAt(d41, layer) || p.IndexSourceLayer >= 0 {
			if cfg.IndexTopK > 0 {
				p.TopKWidth = cfg.IndexTopK
			}
		}
	}
	return p, nil
}

func indexSourceAt(d41 *DeepSeekV41Config, layer int) bool {
	if d41 == nil || layer < 0 || layer >= len(d41.CompressRatios) || d41.CompressRatios[layer] == 0 {
		return false
	}
	for _, src := range d41.IndexSourceLayerIDs {
		if src == layer {
			return true
		}
	}
	return false
}

func v41CompressedCausalMaskAt(seq, ratio, groups, offset int) [][]bool {
	mask := make([][]bool, seq)
	for t := 0; t < seq; t++ {
		row := make([]bool, groups)
		for g := 0; g < groups; g++ {
			position := offset + t
			row[g] = position >= ratio-1 && g <= (position-(ratio-1))/ratio
		}
		mask[t] = row
	}
	return mask
}

type V41AttentionSharedKVOptions struct {
	Layer       int
	Ratio       int
	QueryOffset int
	Groups      int
	HeadDim     int
	Heads       int
	TopK        int
	Softmax     float32
	Sink        []float32
	RopeDim     int
	Inverse     func(ropeDim int, o []float32) error
	Idx         []int32 // caller-supplied row selection (len seq*TopK); nil => causal
	IndexTopK   int
	SourceRows  [][]float32 // resolved shared compressed KV stream (row-major [Groups][HeadDim])
}

func V41AttentionCompressedForward(q []float32, values [][]float32, opt V41AttentionSharedKVOptions) ([]float32, error) {
	if opt.Ratio < 1 {
		return nil, v41StageErr(v41StageAttention, opt.Layer,
			fmt.Errorf("%w: compressed attention needs ratio >= 1, got %d", ErrV41ForwardStage, opt.Ratio))
	}
	if opt.Heads <= 0 || opt.HeadDim <= 0 {
		return nil, v41StageErr(v41StageAttention, opt.Layer,
			fmt.Errorf("%w: compressed attention geometry heads=%d dim=%d", ErrV41ForwardStage, opt.Heads, opt.HeadDim))
	}
	queryWidth, queryOK := checkedMulInt(opt.Heads, opt.HeadDim)
	if !queryOK {
		return nil, v41StageErr(v41StageAttention, opt.Layer,
			fmt.Errorf("%w: compressed attention query geometry overflows heads=%d dim=%d", ErrV41ForwardStage, opt.Heads, opt.HeadDim))
	}
	if opt.TopK < 0 || opt.Groups < 0 {
		return nil, v41StageErr(v41StageAttention, opt.Layer,
			fmt.Errorf("%w: compressed attention topk=%d groups=%d", ErrV41ForwardStage, opt.TopK, opt.Groups))
	}
	if !finite32(opt.Softmax) || opt.Softmax == 0 {
		return nil, v41StageErr(v41StageAttention, opt.Layer,
			fmt.Errorf("%w: compressed attention softmax scale must be finite and non-zero, got %g", ErrV41ForwardStage, opt.Softmax))
	}
	if opt.Inverse != nil && (opt.RopeDim <= 0 || opt.RopeDim > opt.HeadDim || opt.RopeDim%2 != 0) {
		return nil, v41StageErr(v41StageAttention, opt.Layer,
			fmt.Errorf("%w: compressed attention inverse rotation needs an even rope dim in (0,%d], got %d", ErrV41ForwardStage, opt.HeadDim, opt.RopeDim))
	}
	if opt.HeadDim != v41KVHeadDim(opt) {
		return nil, v41StageErr(v41StageAttention, opt.Layer,
			fmt.Errorf("%w: compressed attention head dim %d does not match the compressed row width", ErrV41ForwardStage, opt.HeadDim))
	}
	if len(values) != opt.Groups {
		return nil, v41StageErr(v41StageAttention, opt.Layer,
			fmt.Errorf("%w: compressed stream has %d rows, want %d", ErrV41ForwardStage, len(values), opt.Groups))
	}
	for g, row := range values {
		if len(row) != opt.HeadDim {
			return nil, v41StageErr(v41StageAttention, opt.Layer,
				fmt.Errorf("%w: compressed row %d width %d, want %d", ErrV41ForwardStage, g, len(row), opt.HeadDim))
		}
		for i, v := range row {
			if !finite32(v) {
				return nil, v41StageErr(v41StageAttention, opt.Layer,
					fmt.Errorf("%w: compressed row %d element %d is non-finite", ErrV41ForwardStage, g, i))
			}
		}
	}
	if opt.SourceRows != nil && len(opt.SourceRows) != opt.Groups {
		return nil, v41StageErr(v41StageAttention, opt.Layer,
			fmt.Errorf("%w: shared KV stream has %d rows, want %d", ErrV41ForwardStage, len(opt.SourceRows), opt.Groups))
	}
	if len(q)%queryWidth != 0 {
		return nil, v41StageErr(v41StageAttention, opt.Layer,
			fmt.Errorf("%w: compressed attention query length %d not a multiple of heads*dim %d", ErrV41ForwardStage, len(q), queryWidth))
	}
	seq := len(q) / queryWidth
	for i, v := range q {
		if !finite32(v) {
			return nil, v41StageErr(v41StageAttention, opt.Layer,
				fmt.Errorf("%w: compressed attention query element %d is non-finite", ErrV41ForwardStage, i))
		}
	}
	if opt.Sink != nil {
		if len(opt.Sink) != opt.Heads {
			return nil, v41StageErr(v41StageAttention, opt.Layer,
				fmt.Errorf("%w: compressed attention sink length %d, want %d", ErrV41ForwardStage, len(opt.Sink), opt.Heads))
		}
		for i, v := range opt.Sink {
			if !finite32(v) {
				return nil, v41StageErr(v41StageAttention, opt.Layer,
					fmt.Errorf("%w: compressed attention sink element %d is non-finite", ErrV41ForwardStage, i))
			}
		}
	}

	if opt.QueryOffset < 0 || opt.QueryOffset > math.MaxInt-seq {
		return nil, v41StageErr(v41StageAttention, opt.Layer,
			fmt.Errorf("%w: compressed attention query offset %d overflows %d rows", ErrV41ForwardStage, opt.QueryOffset, seq))
	}
	if opt.Idx != nil {
		if opt.IndexTopK <= 0 {
			return nil, v41StageErr(v41StageAttention, opt.Layer,
				fmt.Errorf("%w: compressed attention index list supplied with non-positive top-k %d", ErrV41ForwardStage, opt.IndexTopK))
		}
		indexCount, indexOK := checkedMulInt(seq, opt.IndexTopK)
		if !indexOK || len(opt.Idx) != indexCount {
			return nil, v41StageErr(v41StageAttention, opt.Layer,
				fmt.Errorf("%w: compressed attention index list length %d does not match seq=%d top-k=%d", ErrV41ForwardStage, len(opt.Idx), seq, opt.IndexTopK))
		}
		for i, row := range opt.Idx {
			if row < -1 || int(row) >= opt.Groups {
				return nil, v41StageErr(v41StageAttention, opt.Layer,
					fmt.Errorf("%w: compressed attention row index %d out of range at %d", ErrV41ForwardStage, row, i))
			}
		}
	}

	if _, maskOK := checkedMulInt(seq, opt.Groups); !maskOK {
		return nil, v41StageErr(v41StageAttention, opt.Layer,
			fmt.Errorf("%w: compressed attention mask geometry overflows seq=%d groups=%d", ErrV41ForwardStage, seq, opt.Groups))
	}
	mask := v41CompressedCausalMaskAt(seq, opt.Ratio, opt.Groups, opt.QueryOffset)
	out := make([]float32, len(q))
	for t := 0; t < seq; t++ {
		qBase := t * opt.Heads * opt.HeadDim
		var visible []int
		if opt.Idx != nil {
			idxBase := t * opt.IndexTopK
			for i := 0; i < opt.IndexTopK; i++ {
				row := int(opt.Idx[idxBase+i])
				if row < 0 || !mask[t][row] {
					continue
				}
				visible = append(visible, row)
			}
		} else {
			for g := 0; g < opt.Groups; g++ {
				if mask[t][g] {
					visible = append(visible, g)
				}
			}
		}

		for h := 0; h < opt.Heads; h++ {
			hBase := qBase + h*opt.HeadDim

			maxScore := float32(negInf32)
			if opt.Sink != nil {
				maxScore = opt.Sink[h]
			}
			for _, g := range visible {
				var dot float32
				row := values[g]
				for d := 0; d < opt.HeadDim; d++ {
					dot += float32(q[hBase+d] * row[d])
				}
				dot *= opt.Softmax
				if !finite32(dot) {
					return nil, v41CompressedNonFinite(opt.Layer, v41CompressedStageScore, t, h, g, -1, dot)
				}
				if dot > maxScore {
					maxScore = dot
				}
			}
			if maxScore == float32(negInf32) {
				continue
			}
			var sum float32
			if opt.Sink != nil {
				sum = exp32(opt.Sink[h] - maxScore)
			}
			for _, g := range visible {
				var dot float32
				row := values[g]
				for d := 0; d < opt.HeadDim; d++ {
					dot += float32(q[hBase+d] * row[d])
				}
				term := exp32(dot*opt.Softmax - maxScore)
				if !finite32(term) {
					return nil, v41CompressedNonFinite(opt.Layer, v41CompressedStageSoftmax, t, h, g, -1, term)
				}
				sum += term
			}
			if !finite32(sum) {
				return nil, v41CompressedNonFinite(opt.Layer, v41CompressedStageSoftmax, t, h, -1, -1, sum)
			}
			if sum == 0 {
				continue
			}
			for _, g := range visible {
				var dot float32
				row := values[g]
				for d := 0; d < opt.HeadDim; d++ {
					dot += float32(q[hBase+d] * row[d])
				}
				weight := exp32(dot*opt.Softmax-maxScore) / sum
				if !finite32(weight) {
					return nil, v41CompressedNonFinite(opt.Layer, v41CompressedStageValue, t, h, g, -1, weight)
				}
				for d := 0; d < opt.HeadDim; d++ {
					out[hBase+d] += float32(weight * row[d])
					if !finite32(out[hBase+d]) {
						return nil, v41CompressedNonFinite(opt.Layer, v41CompressedStageValue, t, h, g, d, out[hBase+d])
					}
				}
			}
		}
	}
	if opt.Inverse != nil {
		for t := 0; t < seq; t++ {
			for h := 0; h < opt.Heads; h++ {
				headBase := (t*opt.Heads + h) * opt.HeadDim
				tail := out[headBase+opt.HeadDim-opt.RopeDim : headBase+opt.HeadDim]
				if err := opt.Inverse(opt.RopeDim, tail); err != nil {
					return nil, v41StageErr(v41StageAttention, opt.Layer, err)
				}
			}
		}
	}
	return out, nil
}

func v41KVHeadDim(opt V41AttentionSharedKVOptions) int { return opt.HeadDim }

// ---- the forward seam: plan caching, shared KV/index resolution --------------

// v41AttentionRolesCached resolves the KV/index execution role per layer for the
// model's config. The schedule is a pure function of the config, so it is
// computed once and memoized on the model; the map is returned read-only and is
// never mutated by a caller. A nil DeepSeekV41 metadata yields an empty map, so
// the reduced non-shared path stays runnable.
func (m *Model) v41AttentionRolesCached() map[int]V41AttentionRole {
	if m == nil {
		return nil
	}
	if m.v41Roles != nil {
		return m.v41Roles
	}
	roles := v41AttentionRoles(m.Cfg)
	m.v41Roles = roles
	return roles
}

func (m *Model) v41AttentionIndexList(plan V41AttentionPlan, st *v41ForwardState, localIdx []int32, headDim, groups, seq int) ([]int32, error) {
	if plan.Ratio == 0 || plan.TopKWidth <= 0 || seq <= 0 {
		return nil, nil
	}
	isSource := indexSourceAt(m.Cfg.DeepSeekV41, plan.Layer)
	if !isSource && plan.IndexSourceLayer < 0 {
		return nil, nil
	}

	one := func(row, normalized []int32) ([]int32, error) {
		if len(row) > plan.TopKWidth {
			return nil, v41StageErr(v41StageIndexer, plan.Layer,
				fmt.Errorf("%w: layer %d index row width %d exceeds stride %d", ErrV41ForwardStage, plan.Layer, len(row), plan.TopKWidth))
		}
		if normalized == nil {
			normalized = make([]int32, plan.TopKWidth)
		}
		for i := range normalized {
			normalized[i] = -1
		}
		for i, id := range row {
			if id < -1 || int(id) >= groups {
				return nil, v41StageErr(v41StageIndexer, plan.Layer,
					fmt.Errorf("%w: layer %d index row %d out of range for %d groups", ErrV41ForwardStage, plan.Layer, id, groups))
			}
			normalized[i] = id
		}
		return normalized, nil
	}

	if isSource {
		if localIdx == nil && !(plan.Ratio > 0 && groups == 0) {
			return nil, nil
		}
		row, err := one(localIdx, nil)
		if err != nil {
			return nil, err
		}
		if seq == 1 {
			return row, nil
		}
		flat := make([]int32, 0, seq*plan.TopKWidth)
		for t := 0; t < seq; t++ {
			flat = append(flat, row...)
		}
		return flat, nil
	}

	// Reader: reuse the source's published, per-position selection.
	if st == nil {
		return nil, v41StageErr(v41StageIndexer, plan.Layer,
			fmt.Errorf("%w: layer %d reads index source %d but no session state carries the publication", ErrV41ForwardStage, plan.Layer, plan.IndexSourceLayer))
	}
	attn, err := st.attentionState(headDim, 8)
	if err != nil {
		return nil, v41StageErr(v41StageIndexer, plan.Layer, err)
	}
	published, _, ok := attn.topKReadOnly()
	if !ok || len(published) == 0 {
		return nil, v41StageErr(v41StageIndexer, plan.Layer,
			fmt.Errorf("%w: layer %d reads index source %d but no top-k selection was published", ErrV41ForwardStage, plan.Layer, plan.IndexSourceLayer))
	}
	flat := make([]int32, len(published)*plan.TopKWidth)
	for i, row := range published {
		lo, hi := i*plan.TopKWidth, (i+1)*plan.TopKWidth
		if _, err := one(row, flat[lo:hi:hi]); err != nil {
			return nil, err
		}
	}
	return flat, nil
}

func (m *Model) v41AttentionSourceUpdates(plan V41AttentionPlan, compressedKV [][]float32, qLatRows [][]float32, projectedKeys ...[][]float32) []V41AttentionStateUpdate {
	if plan.Ratio == 0 {
		return nil
	}
	var indexKeys [][]float32
	if len(projectedKeys) > 0 {
		indexKeys = projectedKeys[0]
	}
	if plan.Ratio > 0 && len(compressedKV) == 0 {
		return nil
	}
	isKV := plan.KVSourceLayer == plan.Layer
	isIndex := indexSourceAt(m.Cfg.DeepSeekV41, plan.Layer)
	if !isKV && !isIndex {
		return nil
	}
	ref := V41AttentionStateRef{
		LayerID:       plan.Layer,
		Ratio:         plan.Ratio,
		IsKVSource:    isKV,
		IsIndexSource: isIndex,
	}
	if len(compressedKV) == 0 {
		if !isIndex {
			return nil
		}
		updates := make([]V41AttentionStateUpdate, 0, len(qLatRows))
		for _, row := range qLatRows {
			if row == nil {
				continue
			}
			updates = append(updates, V41AttentionStateUpdate{
				Ref:      ref,
				IndexKey: append([]float32(nil), row...),
			})
		}
		return updates
	}
	updates := make([]V41AttentionStateUpdate, 0, len(compressedKV))
	for i, row := range compressedKV {
		up := V41AttentionStateUpdate{Ref: ref}
		if isKV {
			if plan.Ratio > 0 && len(row) > 0 {
				up.Latent = row[:len(row):len(row)]
			} else {
				up.Latent = append([]float32(nil), row...)
			}
		}
		if isIndex {
			key := row
			if indexKeys != nil {
				key = indexKeys[i]
			}
			if plan.Ratio > 0 && len(key) > 0 {
				up.IndexKey = key[:len(key):len(key)]
			} else {
				up.IndexKey = append([]float32(nil), key...)
			}
		}
		updates = append(updates, up)
	}
	return updates
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// negInf32 is the sink's "no visible group" seed.
const negInf32 = float32(-3.4028234e38)

type v41CompressedStage string

const (
	v41CompressedStageScore v41CompressedStage = "score accumulate"
	// v41CompressedStageSoftmax is the softmax denominator sum of exp terms.
	v41CompressedStageSoftmax v41CompressedStage = "softmax denominator"
	v41CompressedStageValue   v41CompressedStage = "weighted value accumulate"
)

func v41CompressedNonFinite(layer int, stage v41CompressedStage, t, h, g, d int, v float32) error {
	where := fmt.Sprintf("compressed attention %s produced a non-finite value t=%d h=%d", stage, t, h)
	if g >= 0 {
		where += fmt.Sprintf(" group=%d", g)
	}
	if d >= 0 {
		where += fmt.Sprintf(" element=%d", d)
	}
	return v41StageErr(v41StageAttention, layer,
		fmt.Errorf("%w: %s value=%v", ErrV41ForwardStage, where, v))
}
