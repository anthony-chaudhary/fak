package model

import (
	"fmt"
	"math"
)

func v41IndexerProjectionLeaf(leaf string) bool {
	return leaf == "indexer.wq_b.weight" || leaf == "indexer.wk.weight" || leaf == "indexer.weights_proj.weight"
}

func (m *Model) v41IndexKeys(l int, rows [][]float32, project v41DenseProjectionFunc) ([][]float32, error) {
	return m.v41IndexKeysWithOperations(l, rows, project, nil)
}

func (m *Model) v41IndexKeysWithOperations(l int, rows [][]float32, project v41DenseProjectionFunc, normalize v41IndexKeyNormFunc) ([][]float32, error) {
	return m.v41IndexKeysPublished(l, rows, project, normalize, nil)
}

func (m *Model) v41IndexKeysPublished(l int, rows [][]float32, project v41DenseProjectionFunc, normalize v41IndexKeyNormFunc, publish v41BF16BoundaryFunc) ([][]float32, error) {
	dim := m.Cfg.IndexHeadDim
	if dim <= 0 {
		return nil, v41StageErr(v41StageIndexer, l, fmt.Errorf("%w: invalid index head width", ErrV41ForwardStage))
	}
	keys := make([][]float32, len(rows))
	if len(rows) == 0 {
		return keys, nil
	}
	norm := m.tensor(layerName(l, "indexer.k_norm.weight"))
	for i, row := range rows {
		key, err := m.v41ProjMatRowsWithProjection(l, "indexer.wk.weight", row, dim, len(row), project)
		if err != nil {
			return nil, err
		}
		// The reference's BF16 wk output is widened for RMSNorm arithmetic.
		key, err = v41IndexBF16Publish(l, "indexer.wk.weight", "projection", key, publish)
		if err != nil {
			return nil, err
		}
		key, err = m.v41IndexKeyNorm(l, key, norm, float32(m.Cfg.RMSNormEps), normalize)
		if err != nil {
			return nil, err
		}
		// RMSNorm multiplies its learned gain in F32, then casts once.
		key, err = v41IndexBF16Publish(l, "indexer.k_norm.weight", "normalization", key, publish)
		if err != nil {
			return nil, err
		}
		keys[i] = key
	}
	return keys, nil
}

func (m *Model) v41IndexRowsProjected(l, pos int, qLat, hidden []float32, keys [][]float32, project v41DenseProjectionFunc) ([]int32, error) {
	return m.v41IndexRowsWithOperations(l, pos, qLat, hidden, keys, project, nil, nil)
}

func (m *Model) v41IndexRowsWithOperations(l, pos int, qLat, hidden []float32, keys [][]float32, project v41DenseProjectionFunc, score v41IndexerScoreFunc, health v41IndexerScoreHealthFunc) ([]int32, error) {
	return m.v41IndexRowsWithDeviceOps(l, pos, qLat, hidden, keys, project, score, health, nil)
}

func (m *Model) v41IndexRowsWithDeviceOps(l, pos int, qLat, hidden []float32, keys [][]float32, project v41DenseProjectionFunc, score v41IndexerScoreFunc, health v41IndexerScoreHealthFunc, ops *v41DeviceGatherOps, views ...*v41IndexerKeyView) ([]int32, error) {
	return m.v41IndexRowsWithPreparedKeys(l, pos, qLat, hidden, keys, project, score, health, ops, nil, views...)
}

func v41ColdIndexerKeyPanel(keys [][]float32, dim int) []float32 {
	elements, valid := checkedMulInt(len(keys), dim)
	if dim <= 0 || !valid || elements == 0 {
		return nil
	}
	for _, key := range keys {
		if len(key) != dim {
			return nil
		}
	}
	panel := make([]float32, elements)
	for i, key := range keys {
		copy(panel[i*dim:(i+1)*dim], key)
	}
	return panel
}

func (m *Model) v41IndexRowsWithPreparedKeys(l, pos int, qLat, hidden []float32, keys [][]float32, project v41DenseProjectionFunc, score v41IndexerScoreFunc, health v41IndexerScoreHealthFunc, ops *v41DeviceGatherOps, prepared []float32, views ...*v41IndexerKeyView) ([]int32, error) {
	ordinary := v41IndexerScoreBinding{ordinary: score}
	return m.v41IndexRowsWithPreparedBinding(l, pos, qLat, hidden, keys, project, &ordinary, health, ops, prepared, nil, views...)
}

func (m *Model) v41IndexRowsWithPreparedBinding(l, pos int, qLat, hidden []float32, keys [][]float32, project v41DenseProjectionFunc, binding *v41IndexerScoreBinding, health v41IndexerScoreHealthFunc, ops *v41DeviceGatherOps, prepared []float32, borrow *v41IndexerScoreBorrow, views ...*v41IndexerKeyView) ([]int32, error) {
	return m.v41IndexRowsWithPreparedProjection(l, pos, qLat, hidden, keys, project, binding, health, ops, prepared, borrow, nil, views...)
}

func (m *Model) v41IndexRowsWithPreparedProjection(l, pos int, qLat, hidden []float32, keys [][]float32, project v41DenseProjectionFunc, binding *v41IndexerScoreBinding, health v41IndexerScoreHealthFunc, ops *v41DeviceGatherOps, prepared []float32, borrow *v41IndexerScoreBorrow, projection *v41ProjectionRouteBinding, views ...*v41IndexerKeyView) ([]int32, error) {
	return m.v41IndexRowsWithPanelRow(l, pos, qLat, hidden, keys, project, binding, health, ops, prepared, borrow, projection, v41IndexerPanelRow{}, views...)
}

func (m *Model) v41IndexRowsWithPanelRow(l, pos int, qLat, hidden []float32, keys [][]float32, project v41DenseProjectionFunc, binding *v41IndexerScoreBinding, health v41IndexerScoreHealthFunc, ops *v41DeviceGatherOps, prepared []float32, borrow *v41IndexerScoreBorrow, projection *v41ProjectionRouteBinding, panel v41IndexerPanelRow, views ...*v41IndexerKeyView) ([]int32, error) {
	return m.v41IndexRowsWithPanelRowCapture(l, pos, qLat, hidden, keys, project, binding, health, ops, prepared, borrow, projection, panel, nil, nil, views...)
}

func (m *Model) v41IndexRowsWithPanelRowCapture(l, pos int, qLat, hidden []float32, keys [][]float32, project v41DenseProjectionFunc, binding *v41IndexerScoreBinding, health v41IndexerScoreHealthFunc, ops *v41DeviceGatherOps, prepared []float32, borrow *v41IndexerScoreBorrow, projection *v41ProjectionRouteBinding, panel v41IndexerPanelRow, captured *[]float32, captureState *v41ForwardState, views ...*v41IndexerKeyView) ([]int32, error) {
	if projection != nil {
		project = projection.projectionFunc()
	}

	score := binding.scoreFunc()
	scalar := score == nil
	if captured != nil {
		ordinary := score
		score = func(layer int, q, keys, weights []float32, heads, headDim, rows int) ([]float32, error) {
			var values []float32
			var err error
			if ordinary == nil {
				var observe func(string)
				if captureState != nil && captureState.callbackOwner != nil {
					observe = captureState.callbackOwner.observeHostArm
				}
				values, err = v41IndexerScoreObserved(q, keys, weights, heads, headDim, rows, observe)
			} else {
				values, err = ordinary(layer, q, keys, weights, heads, headDim, rows)
			}
			if err == nil {
				*captured = v41CandidateScoreSnapshot(values, ordinary == nil)
			}
			return values, err
		}
		borrow = nil
	}
	if borrow == nil || borrow.binding != binding || !borrow.valid() {
		borrow = nil
	}
	d41 := m.Cfg.DeepSeekV41
	if !indexSourceAt(d41, l) {
		return nil, nil
	}
	cfg := m.Cfg
	nHeads, dim := cfg.IndexNHeads, cfg.IndexHeadDim
	width, valid := checkedMulInt(nHeads, dim)
	if nHeads <= 0 || dim <= 0 || !valid {
		return nil, v41StageErr(v41StageIndexer, l, fmt.Errorf("%w: invalid index geometry", ErrV41ForwardStage))
	}
	elements, valid := checkedMulInt(len(keys), dim)
	if !valid {
		return nil, v41StageErr(v41StageIndexer, l, fmt.Errorf("%w: index key geometry overflow", ErrV41ForwardStage))
	}
	for _, key := range keys {
		if len(key) != dim {
			return nil, v41StageErr(v41StageIndexer, l, fmt.Errorf("%w: invalid index key width", ErrV41ForwardStage))
		}
	}
	resident := false
	if score != nil && len(views) == 1 {
		if selected := ops.residentIndexerScore(m, l, pos, keys, views[0], score); selected != nil {
			score, resident = selected, true
			borrow = nil
		}
	}
	var flat []float32
	if !resident && (scalar || borrow != nil) && prepared != nil && len(prepared) == elements {
		flat = prepared[:elements:elements]
	} else if !resident {
		borrow = nil
		flat = make([]float32, 0, elements)
		for _, key := range keys {
			flat = append(flat, key...)
		}
	}
	q, published := panel.query, false
	var err error
	if q == nil {
		q, published, err = m.v41IndexQueryProjection(l, qLat, width, cfg.QLoraRank, project, projection, ops)
		if err != nil {
			return nil, err
		}
	}
	publish := ops.bf16PublishFunc()
	if !published {
		q, err = v41IndexBF16Publish(l, "indexer.wq_b.weight", "projection", q, publish)
		if err != nil {
			return nil, err
		}
	}
	var observe func(string)
	if ops != nil && ops.owner != nil {
		observe = ops.owner.observeHostArm
	}
	if err := m.v41IndexRoPEPublishedObserved(l, pos, q, nHeads, ops.indexRoPEFunc(), publish, observe); err != nil {
		return nil, err
	}
	weights := panel.weights
	if weights == nil {
		weights, err = m.v41ProjMatRowsWithProjection(l, "indexer.weights_proj.weight", hidden, nHeads, cfg.HiddenSize, project)
		if err != nil {
			return nil, err
		}
	}
	weights, err = v41IndexWeightsBF16Device(l, weights, dim, nHeads, publish, ops.indexWeightScaleFunc())
	if err != nil {
		return nil, err
	}
	topKBlocks, blockSize := 0, 0
	if d41.CandidateSourceLayerID == l {
		topKBlocks, blockSize = d41.CandidateTopKBlocks, d41.CandidateBlockSize
	}
	opened := m.v41NowNanos()
	defer m.v41NoteIndexerScoring(opened)
	return v41IndexRowsSelectedWithBorrowObserved(l, q, flat, weights, nHeads, dim, len(keys), topKBlocks, blockSize, cfg.IndexTopK, score, health, ops.indexSelectFunc(), borrow, observe)
}

func (m *Model) v41CompressedPublicationRoPE(l, pos int, latent, indexKey []float32) error {
	return m.v41CompressedPublicationRoPEWithDevice(l, pos, latent, indexKey, nil)
}

func (m *Model) v41CompressedPublicationRoPEWithDevice(l, pos int, latent, indexKey []float32, rotate v41CompressedPublicationRoPEFunc) error {
	return m.v41CompressedPublicationRoPEWithDeviceObserved(l, pos, latent, indexKey, rotate, nil)
}

func (m *Model) v41CompressedPublicationRoPEWithDeviceObserved(l, pos int, latent, indexKey []float32, rotate v41CompressedPublicationRoPEFunc, observe func(string)) error {
	cfg := m.Cfg
	rd := cfg.QKRopeHeadDim
	if pos < 0 || rd <= 0 || rd%2 != 0 || rd > cfg.HeadDim || len(latent) != cfg.HeadDim {
		return v41StageErr(v41StageCompress, l, fmt.Errorf("%w: invalid compressed rotary geometry or position", ErrV41ForwardStage))
	}
	if indexKey != nil && (rd > cfg.IndexHeadDim || len(indexKey) != cfg.IndexHeadDim) {
		return v41StageErr(v41StageIndexer, l, fmt.Errorf("%w: index rotary width %d exceeds or disagrees with key width %d", ErrV41ForwardStage, rd, cfg.IndexHeadDim))
	}
	cos, sin := v41RopeTableForLayer(cfg, l, pos)
	if rotate != nil {
		rows := 1
		if indexKey != nil {
			rows = 2
		}
		tails := make([]float32, 0, rows*rd)
		if indexKey != nil {
			tails = append(tails, indexKey[len(indexKey)-rd:]...)
		}
		tails = append(tails, latent[len(latent)-rd:]...)
		// This call owns the fresh tables and never uses them after dispatch.
		finished, err := rotate(l, tails, cos, sin, rows, rd)
		if err == nil && len(finished) != len(tails) {
			err = errV41TailRoPEResult
		}
		if err != nil {
			return &V41TailRoPEOperationError{Layer: l, Cause: v41StageErr(v41StageCompress, l, err)}
		}
		if indexKey != nil {
			copy(indexKey[len(indexKey)-rd:], finished[:rd])
		}
		copy(latent[len(latent)-rd:], finished[(rows-1)*rd:])
		return nil
	}
	if observe != nil {
		observe("compressed-publication-rope")
	}
	if indexKey != nil {
		applyRopeTailInterleaved(indexKey, cos, sin, rd)
		tail, err := v41IndexBF16CopybackIntoObserved(l, "indexer.k_norm.weight", "rotary", indexKey[len(indexKey)-rd:], make([]float32, rd), observe)
		if err != nil {
			return err
		}
		copy(indexKey[len(indexKey)-rd:], tail)
	}
	applyRopeTailInterleaved(latent, cos, sin, rd)
	for i := len(latent) - rd; i < len(latent); i++ {
		latent[i] = v41RoundBF16(latent[i])
	}
	if observe != nil {
		observe("bf16-boundary")
	}
	return nil
}

func (m *Model) v41IndexRoPE(l, pos int, values []float32, heads int) error {
	return m.v41IndexRoPEWithDevice(l, pos, values, heads, nil)
}

func (m *Model) v41IndexRoPEWithDevice(l, pos int, values []float32, heads int, rotate v41IndexRoPEFunc) error {
	return m.v41IndexRoPEPublished(l, pos, values, heads, rotate, nil)
}

func (m *Model) v41IndexRoPEPublished(l, pos int, values []float32, heads int, rotate v41IndexRoPEFunc, publish v41BF16BoundaryFunc) error {
	return m.v41IndexRoPEPublishedObserved(l, pos, values, heads, rotate, publish, nil)
}

func (m *Model) v41IndexRoPEPublishedObserved(l, pos int, values []float32, heads int, rotate v41IndexRoPEFunc, publish v41BF16BoundaryFunc, observe func(string)) error {
	cfg := m.Cfg
	dim, rd := cfg.IndexHeadDim, cfg.QKRopeHeadDim
	width, valid := checkedMulInt(heads, dim)
	if pos < 0 || heads <= 0 || dim <= 0 || !valid || len(values) != width || rd <= 0 || rd%2 != 0 || rd > dim {
		return v41StageErr(v41StageIndexer, l, fmt.Errorf("%w: invalid index rotary geometry or position", ErrV41ForwardStage))
	}
	cos, sin := v41RopeTableForLayer(cfg, l, pos)
	if rotate != nil {
		fail := func(cause error) error {
			return &V41ProjectionOperationError{Layer: l, Leaf: "indexer.wq_b.weight", Stage: string(v41StageIndexer), Cause: v41StageErr(v41StageIndexer, l, cause)}
		}
		// Transfer fresh call-owned tables; caller-owned values still need a copy.
		rotated, err := rotate(l, append([]float32(nil), values...), cos, sin, heads, dim, rd)
		if err != nil {
			return fail(err)
		}
		if len(rotated) != width {
			return fail(errV41TailRoPEResult)
		}
		owned := append([]float32(nil), rotated...)
		for i, value := range owned {
			if !finite32(value) || (i%dim < dim-rd && math.Float32bits(value) != math.Float32bits(values[i])) {
				return fail(errV41TailRoPEResult)
			}
		}
		if err := v41IndexTailsBF16Observed(l, owned, heads, dim, rd, publish, observe); err != nil {
			return fail(err)
		}
		copy(values, owned)
		return nil
	}

	if observe != nil {
		observe("indexer-query-rope")
	}
	if publish == nil {
		rounded := make([]float32, rd)
		for h := 0; h < heads; h++ {
			head := values[h*dim : (h+1)*dim]
			applyRopeTailInterleaved(head, cos, sin, rd)
			tail, err := v41IndexBF16CopybackIntoObserved(l, "indexer.wq_b.weight", "rotary", head[dim-rd:], rounded, observe)
			if err != nil {
				return err
			}
			copy(head[dim-rd:], tail)
		}
		return nil
	}
	for h := 0; h < heads; h++ {
		applyRopeTailInterleaved(values[h*dim:(h+1)*dim], cos, sin, rd)
	}
	return v41IndexTailsBF16Observed(l, values, heads, dim, rd, publish, observe)
}

func v41IndexTailsBF16(l int, values []float32, heads, dim, rd int, publish v41BF16BoundaryFunc) error {
	return v41IndexTailsBF16Observed(l, values, heads, dim, rd, publish, nil)
}

func v41IndexTailsBF16Observed(l int, values []float32, heads, dim, rd int, publish v41BF16BoundaryFunc, observe func(string)) error {
	if publish == nil {
		var scratch []float32
		for h := 0; h < heads; h++ {
			tail := values[(h+1)*dim-rd : (h+1)*dim]
			if h == 0 {
				scratch = make([]float32, len(tail))
			}
			rounded, err := v41IndexBF16CopybackIntoObserved(l, "indexer.wq_b.weight", "rotary", tail, scratch, observe)
			if err != nil {
				return err
			}
			copy(tail, rounded)
		}
		return nil
	}
	tails := make([]float32, 0, heads*rd)
	for h := 0; h < heads; h++ {
		tails = append(tails, values[(h+1)*dim-rd:(h+1)*dim]...)
	}
	rounded, err := v41IndexBF16Publish(l, "indexer.wq_b.weight", "rotary", tails, publish)
	if err != nil {
		return err
	}
	for h := 0; h < heads; h++ {
		copy(values[(h+1)*dim-rd:(h+1)*dim], rounded[h*rd:(h+1)*rd])
	}
	return nil
}

func v41IndexBF16Publish(l int, leaf, phase string, values []float32, publish v41BF16BoundaryFunc) ([]float32, error) {
	return v41PublishBF16(l, leaf+" "+phase, values, publish, func(values []float32) ([]float32, error) {
		return v41IndexBF16Copyback(l, leaf, phase, values)
	})
}

func v41IndexBF16Copyback(l int, leaf, phase string, values []float32) ([]float32, error) {
	out := make([]float32, len(values))
	return v41IndexBF16CopybackInto(l, leaf, phase, values, out)
}

func v41IndexBF16CopybackInto(l int, leaf, phase string, values, out []float32) ([]float32, error) {
	return v41IndexBF16CopybackIntoObserved(l, leaf, phase, values, out, nil)
}

func v41IndexBF16CopybackIntoObserved(l int, leaf, phase string, values, out []float32, observe func(string)) ([]float32, error) {
	observed := false
	for i, value := range values {
		if finite32(value) {
			if observe != nil && !observed {
				observe("bf16-boundary")
				observed = true
			}
			out[i] = v41RoundBF16(value)
			if finite32(out[i]) {
				continue
			}
		}
		return nil, &V41ProjectionOperationError{
			Layer: l, Leaf: leaf, Stage: string(v41StageIndexer),
			Cause: v41StageErr(v41StageIndexer, l, fmt.Errorf("%w: %s BF16 %s value[%d] is non-finite or overflows", ErrV41ForwardStage, leaf, phase, i)),
		}
	}
	return out, nil
}
