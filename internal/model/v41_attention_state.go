package model

import "fmt"

const v41WindowSize = 128

var v41PublishedAttentionGeometry = DeepSeekV41AttentionGeometry{
	NumLayers:           40,
	HiddenSize:          5120,
	NumHeads:            64,
	NumKVHeads:          1,
	HeadDim:             512,
	QKRopeHeadDim:       64,
	QLoraRank:           1280,
	OLoraRank:           1024,
	OGroups:             8,
	NumExperts:          384,
	NSharedExperts:      1,
	NumExpertsPerTok:    6,
	MoEIntermediateSize: 2304,
}

func v41AttentionGeometryForwardAdmitted(cfg Config) error {
	m := cfg.DeepSeekV41
	if m == nil {
		return nil
	}
	if m.Attention == (DeepSeekV41AttentionGeometry{}) {
		return nil
	}
	if m.Attention != v41PublishedAttentionGeometry {
		return v41StageErr(v41StageAttention, -1,
			fmt.Errorf("%w: retained Attention envelope %+v does not match the published V4.1 decoder attention axes", ErrV41ForwardStage, m.Attention))
	}
	return nil
}

type V41AttentionStateRef struct {
	LayerID       int
	Ratio         int
	IsKVSource    bool
	IsIndexSource bool
}

type V41AttentionStateUpdate struct {
	Ref      V41AttentionStateRef
	Latent   []float32
	IndexKey []float32
}

type v41AttentionPublicationKey struct {
	sourceLayer int
	start       int
	end         int
}

type V41AttentionState struct {
	windowSize   int
	headDim      int
	indexHeadDim int
	ratioCap     int

	nextWindowPos      int
	nextCompressRow    int
	retainedWindowRows int
	partialKV          [][]float32
	partialInputs      [][]float32
	partialPositions   []int
	retainedCopies     int

	window            [][]float32
	publicationPrefix *v41PublicationPrefix // sealed rows; maps below are private writable overlays
	kvPublications    map[v41AttentionPublicationKey][]float32
	indexPublications map[v41AttentionPublicationKey][]float32
	kvPublishedEnd    map[int]int
	indexPublishedEnd map[int]int

	candidates     []bool
	candidateRatio int
	candidatesSet  bool
	topk           [][]int32
	topkRatio      int
	topkSet        bool

	validatedPrefix v41ValidatedPrefix

	kvRowViews, indexRowViews map[int][][]float32
}

func (s *V41AttentionState) indexWidth() int {
	if s.indexHeadDim > 0 {
		return s.indexHeadDim
	}
	return s.headDim
}

func NewV41AttentionState(headDim, ratioCap int) (*V41AttentionState, error) {
	s, err := newV41TemporalSeedTarget(headDim, ratioCap)
	if err != nil {
		return nil, err
	}
	s.window = make([][]float32, v41WindowSize)
	for i := range s.window {
		s.window[i] = make([]float32, headDim)
	}
	s.kvPublications = make(map[v41AttentionPublicationKey][]float32)
	s.indexPublications = make(map[v41AttentionPublicationKey][]float32)
	s.kvPublishedEnd = make(map[int]int)
	s.indexPublishedEnd = make(map[int]int)
	return s, nil
}

func newV41TemporalSeedTarget(headDim, ratioCap int) (*V41AttentionState, error) {
	if headDim <= 0 {
		return nil, fmt.Errorf("model: V41 attention state head dim %d must be positive", headDim)
	}
	if ratioCap < 1 {
		return nil, fmt.Errorf("model: V41 attention state ratio cap %d must be positive", ratioCap)
	}
	return &V41AttentionState{windowSize: v41WindowSize, headDim: headDim, indexHeadDim: headDim, ratioCap: ratioCap}, nil
}

func (s *V41AttentionState) Prefill(projectedKV [][]float32, updates []V41AttentionStateUpdate) error {
	if s == nil {
		return fmt.Errorf("model: nil V41 attention state")
	}
	if len(projectedKV) == 0 {
		return fmt.Errorf("model: V41 attention state prefill requires at least one position")
	}
	if s.nextWindowPos != 0 {
		return fmt.Errorf("model: V41 attention state prefill requires an empty state, window position %d", s.nextWindowPos)
	}
	if len(projectedKV) > s.windowSize {
		return fmt.Errorf("model: V41 attention state prefill chunk %d exceeds window %d", len(projectedKV), s.windowSize)
	}
	if err := s.validateKV(projectedKV); err != nil {
		return err
	}
	if err := s.validateUpdates(updates); err != nil {
		return err
	}

	for i, row := range projectedKV {
		copy(s.window[i], row)
	}
	s.nextWindowPos = len(projectedKV)
	s.nextCompressRow = len(projectedKV)
	s.publish(updates)
	return nil
}

func (s *V41AttentionState) seedTemporal(projectedKV [][]float32, ratio, configuredWindow int) error {
	return s.seedTemporalWithInputs(projectedKV, nil, ratio, configuredWindow)
}

func (s *V41AttentionState) seedTemporalWithInputs(projectedKV, partialInputs [][]float32, ratio, configuredWindow int) error {
	if s == nil {
		return fmt.Errorf("model: nil V41 attention state")
	}
	if len(projectedKV) == 0 {
		return fmt.Errorf("model: V41 temporal seed requires at least one position")
	}
	if ratio < 0 || ratio > s.ratioCap {
		return fmt.Errorf("model: V41 temporal seed ratio %d outside [0,%d]", ratio, s.ratioCap)
	}
	if configuredWindow == 0 || configuredWindow < -1 {
		return fmt.Errorf("model: V41 temporal seed window %d must be -1 or positive", configuredWindow)
	}
	if err := s.validateKV(projectedKV); err != nil {
		return err
	}
	for i, row := range partialInputs {
		if len(row) == 0 || (i > 0 && len(row) != len(partialInputs[0])) {
			return fmt.Errorf("model: V41 temporal seed partial input %d width %d is inconsistent", i, len(row))
		}
	}
	if len(partialInputs) > 0 {
		if ratio <= 1 {
			return fmt.Errorf("model: V41 temporal seed carries %d partial inputs at ratio %d", len(partialInputs), ratio)
		}
		if len(partialInputs) != len(projectedKV)%ratio {
			return fmt.Errorf("model: V41 temporal seed carries %d partial inputs but the projected stream implies %d", len(partialInputs), len(projectedKV)%ratio)
		}
	}

	retain := min(len(projectedKV), s.windowSize)
	if configuredWindow > 0 {
		retain = min(retain, configuredWindow)
	}
	start := len(projectedKV) - retain
	window := make([][]float32, s.windowSize)
	for i := range window {
		window[i] = make([]float32, s.headDim)
	}
	for pos := start; pos < len(projectedKV); pos++ {
		copy(window[pos%s.windowSize], projectedKV[pos])
	}
	var partialKV [][]float32
	retainedCopies := retain

	if ratio > 1 {
		partial := len(projectedKV) % ratio
		if partial > 0 {
			partialKV = make([][]float32, partial)
			for i, row := range projectedKV[len(projectedKV)-partial:] {
				partialKV[i] = append([]float32(nil), row...)
			}
			retainedCopies += partial
		}
	}
	// Commit only after every validation and allocation above succeeds.
	s.window = window
	s.nextWindowPos = len(projectedKV)
	s.nextCompressRow = len(projectedKV)
	s.retainedWindowRows = retain
	s.partialKV = partialKV
	if len(partialInputs) > 0 {
		carriers := make([][]float32, len(partialInputs))
		positions := make([]int, len(partialInputs))
		groupLo := len(projectedKV) - len(partialInputs)
		for i, row := range partialInputs {
			carriers[i] = append([]float32(nil), row...)
			positions[i] = groupLo + i
		}
		s.partialInputs = carriers
		s.partialPositions = positions
		retainedCopies += len(carriers)
	}
	s.retainedCopies = retainedCopies
	s.publicationPrefix = nil
	s.kvPublications = make(map[v41AttentionPublicationKey][]float32)
	s.indexPublications = make(map[v41AttentionPublicationKey][]float32)
	s.kvPublishedEnd = make(map[int]int)
	s.indexPublishedEnd = make(map[int]int)
	s.candidates = nil
	s.candidatesSet = false
	s.topk = nil
	s.topkSet = false
	s.validatedPrefix = v41ValidatedPrefix{}
	s.kvRowViews, s.indexRowViews = nil, nil
	return nil
}

// retainedWindowKV returns the populated logical window tail, oldest row first.
func (s *V41AttentionState) retainedWindowKV() [][]float32 {
	if s == nil || s.retainedWindowRows == 0 {
		return nil
	}
	out := make([][]float32, s.retainedWindowRows)
	start := s.nextWindowPos - s.retainedWindowRows
	for i := range out {
		out[i] = append([]float32(nil), s.window[(start+i)%s.windowSize]...)
	}
	return out
}

// partialGroupKV returns a copy of the incomplete compressor group.
func (s *V41AttentionState) partialGroupKV() [][]float32 {
	if s == nil {
		return nil
	}
	out := make([][]float32, len(s.partialKV))
	for i, row := range s.partialKV {
		out[i] = append([]float32(nil), row...)
	}
	return out
}

func (s *V41AttentionState) PartialGroupPositions() []int {
	if s == nil || len(s.partialPositions) == 0 {
		return nil
	}
	return append([]int(nil), s.partialPositions...)
}

func (s *V41AttentionState) PartialGroupInputs() [][]float32 {
	if s == nil {
		return nil
	}
	out := make([][]float32, len(s.partialInputs))
	for i, row := range s.partialInputs {
		out[i] = append([]float32(nil), row...)
	}
	return out
}

func (s *V41AttentionState) appendCompressorSource(
	layer, ratio, pos int,
	input []float32,
	pool *V41CompressorPool,
	projectKV func([]float32) ([]float32, error),
	projectScore func([]float32) ([]float32, error),
	normWeight []float32,
	eps float32,
) (latent []float32, emitted bool, start, end int, err error) {
	latent, _, emitted, start, end, err = s.appendCompressorSourcePublication(
		layer, ratio, pos, input, pool, projectKV, projectScore, normWeight, eps, v41CompressorPublication{})
	return
}

type v41CompressorPublication struct {
	projectIndex func([]float32) ([]float32, error)
	finalize     func(start int, latent, indexKey []float32) error
	registry     *V41AttentionState
	ref          V41AttentionStateRef
	// ring, when admitted, replaces the closing-group replay for ratio >= 2.
	ring *v41CompressorRingStep
}

func (s *V41AttentionState) appendCompressorSourcePublication(
	layer, ratio, pos int,
	input []float32,
	pool *V41CompressorPool,
	projectKV func([]float32) ([]float32, error),
	projectScore func([]float32) ([]float32, error),
	normWeight []float32,
	eps float32,
	publication v41CompressorPublication,
) (latent, indexKey []float32, emitted bool, start, end int, err error) {
	return s.appendCompressorSourcePublicationObserved(layer, ratio, pos, input, pool, projectKV, projectScore, normWeight, eps, publication, nil)
}

func (s *V41AttentionState) appendCompressorSourcePublicationObserved(
	layer, ratio, pos int,
	input []float32,
	pool *V41CompressorPool,
	projectKV func([]float32) ([]float32, error),
	projectScore func([]float32) ([]float32, error),
	normWeight []float32,
	eps float32,
	publication v41CompressorPublication,
	observe func(string),
) (latent, indexKey []float32, emitted bool, start, end int, err error) {
	if s == nil {
		return nil, nil, false, 0, 0, fmt.Errorf("model: nil V41 attention state")
	}
	if layer < 0 {
		return nil, nil, false, 0, 0, fmt.Errorf("model: V41 compressor source layer %d is negative", layer)
	}
	if ratio < 1 || ratio > s.ratioCap {
		return nil, nil, false, 0, 0, fmt.Errorf("model: V41 compressor source ratio %d outside [1,%d]", ratio, s.ratioCap)
	}
	if pool == nil {
		return nil, nil, false, 0, 0, fmt.Errorf("model: V41 compressor source requires a pool")
	}
	if pool.Width() != s.headDim {
		return nil, nil, false, 0, 0, fmt.Errorf("model: V41 compressor source pool width %d, want %d", pool.Width(), s.headDim)
	}
	if pos != s.nextCompressRow {
		return nil, nil, false, 0, 0, fmt.Errorf("model: V41 compressor source position %d is not the next input position %d", pos, s.nextCompressRow)
	}
	if len(s.partialInputs) != len(s.partialPositions) {
		return nil, nil, false, 0, 0, fmt.Errorf("model: V41 compressor source retained %d inputs but %d positions", len(s.partialInputs), len(s.partialPositions))
	}
	if len(s.partialInputs) >= ratio {
		return nil, nil, false, 0, 0, fmt.Errorf("model: V41 compressor source already retains %d rows, the full ratio %d", len(s.partialInputs), ratio)
	}
	groupLo := pos - len(s.partialPositions)
	if !positionsContiguous(s.partialPositions, groupLo) {
		return nil, nil, false, 0, 0, fmt.Errorf("model: V41 compressor source retained positions %v are not contiguous from %d", s.partialPositions, groupLo)
	}
	if err := finiteRow32(input, "compressor source input"); err != nil {
		return nil, nil, false, 0, 0, err
	}
	if normWeight != nil && len(normWeight) != s.headDim {
		return nil, nil, false, 0, 0, fmt.Errorf("model: V41 compressor source norm width %d, want %d", len(normWeight), s.headDim)
	}

	var pooled []float32
	ringClosed := false
	if publication.ring.fits(ratio, s.partialInputs, input) {
		closing := len(s.partialInputs)+1 == ratio
		if closing {
			if err := pool.validateNorm(normWeight, eps); err != nil {
				return nil, nil, false, 0, 0, err
			}
		}
		raw, err := publication.ring.store(s.partialInputs, s.partialPositions, input, pos)
		if err != nil {
			return nil, nil, false, 0, 0, err
		}
		if closing {
			if len(raw) != s.headDim {
				return nil, nil, false, 0, 0, fmt.Errorf("model: V41 compressor ring group %d from %d emitted no latent", ratio, groupLo)
			}
			if pooled, err = pool.normalizeEmittedObserved(raw, normWeight, eps, observe); err != nil {
				return nil, nil, false, 0, 0, err
			}
			ringClosed = true
		}
	}

	if len(s.partialInputs)+1 < ratio {
		s.partialInputs = append(s.partialInputs, append([]float32(nil), input...))
		s.partialPositions = append(s.partialPositions, pos)
		s.retainedCopies++
		s.nextCompressRow = pos + 1
		return nil, nil, false, 0, 0, nil
	}

	if !ringClosed {
		if pooled, err = s.replayCompressorGroupObserved(ratio, groupLo, pos, input, pool, projectKV, projectScore, normWeight, eps, observe); err != nil {
			return nil, nil, false, 0, 0, err
		}
	}

	if publication.projectIndex != nil {
		indexKey, err = publication.projectIndex(pooled)
		if err != nil {
			return nil, nil, false, 0, 0, err
		}
		if len(indexKey) != s.indexWidth() {
			return nil, nil, false, 0, 0, fmt.Errorf("model: V41 compressor source index key width %d, want %d", len(indexKey), s.indexWidth())
		}
	}
	if publication.finalize != nil {
		if err := publication.finalize(groupLo, pooled, indexKey); err != nil {
			return nil, nil, false, 0, 0, err
		}
	}

	start, end = groupLo, pos+1
	upd := V41AttentionStateUpdate{
		Ref:      V41AttentionStateRef{LayerID: layer, Ratio: ratio, IsKVSource: true, IsIndexSource: publication.projectIndex != nil},
		Latent:   pooled,
		IndexKey: indexKey,
	}
	if err := s.validateUpdates([]V41AttentionStateUpdate{upd}); err != nil {
		return nil, nil, false, 0, 0, err
	}

	var shared []V41AttentionStateUpdate
	if publication.registry != nil {
		ref := publication.ref
		if publication.registry == s || ref.LayerID != layer || ref.Ratio != ratio || (ref.IsIndexSource && publication.projectIndex == nil) {
			return nil, nil, false, 0, 0, fmt.Errorf("model: V41 compressor source publication ownership is inconsistent")
		}
		up := V41AttentionStateUpdate{Ref: ref}
		if ref.IsKVSource {
			up.Latent = pooled
		}
		if ref.IsIndexSource {
			up.IndexKey = indexKey
		}
		if ref.IsKVSource || ref.IsIndexSource {
			shared = []V41AttentionStateUpdate{up}
			if err := publication.registry.validateUpdates(shared); err != nil {
				return nil, nil, false, 0, 0, err
			}
		}
	}

	// Commit only after every validation and the whole group's pooling succeeded.
	released := len(s.partialInputs)
	s.partialInputs = nil
	s.partialPositions = nil
	if released > 0 {
		s.retainedCopies -= released
		if s.retainedCopies < 0 {
			s.retainedCopies = 0
		}
	}
	s.nextCompressRow = pos + 1
	s.publish([]V41AttentionStateUpdate{upd})
	if len(shared) > 0 {
		publication.registry.publish(shared)
	}
	return append([]float32(nil), pooled...), append([]float32(nil), indexKey...), true, start, end, nil
}

func (s *V41AttentionState) replayCompressorGroupObserved(
	ratio, groupLo, pos int,
	input []float32,
	pool *V41CompressorPool,
	projectKV func([]float32) ([]float32, error),
	projectScore func([]float32) ([]float32, error),
	normWeight []float32,
	eps float32,
	observe func(string),
) (pooled []float32, err error) {
	staged := make([][]float32, 0, ratio)
	staged = append(staged, s.partialInputs...)
	staged = append(staged, append([]float32(nil), input...))
	stagedPos := append(append([]int(nil), s.partialPositions...), pos)
	if len(staged) != ratio || stagedPos[0] != groupLo {
		return nil, fmt.Errorf("model: V41 compressor source group is %d rows spanning [%d,%d], want %d from %d", len(staged), stagedPos[0], pos, ratio, groupLo)
	}
	replay, err := NewV41CompressorPool(ratio, s.headDim)
	if err != nil {
		return nil, err
	}
	replay.normalize = pool.normalize
	replay.gatedPool = pool.gatedPool
	didEmit := false
	for i, row := range staged {
		kv, err := projectKV(row)
		if err != nil {
			return nil, err
		}
		// Ratio one has no gate: each token is its own group.
		var score []float32
		if ratio > 1 {
			if score, err = projectScore(row); err != nil {
				return nil, err
			}
		}
		out, emitted, err := replay.pushNormalizedObserved(i, kv, score, normWeight, eps, observe)
		if err != nil {
			return nil, err
		}
		if emitted {
			pooled, didEmit = out, true
		}
	}
	if !didEmit {
		return nil, fmt.Errorf("model: V41 compressor source full group %d from %d emitted no latent", ratio, groupLo)
	}
	return pooled, nil
}

func (s *V41AttentionState) appendCompressorSourceIndex(
	layer, ratio, pos int,
	input []float32,
	pool *V41CompressorPool,
	projectKV func([]float32) ([]float32, error),
	projectScore func([]float32) ([]float32, error),
	projectIndex func([]float32) ([]float32, error),
	normWeight []float32,
	eps float32,
) (latent []float32, indexKey []float32, emitted bool, start, end int, err error) {
	if projectIndex == nil {
		return nil, nil, false, 0, 0, fmt.Errorf("model: V41 compressor source index projection is nil")
	}
	return s.appendCompressorSourcePublication(
		layer, ratio, pos, input, pool, projectKV, projectScore, normWeight, eps,
		v41CompressorPublication{projectIndex: projectIndex})
}

// finiteRow32 validates one projected row's width-agnostic finiteness.
func finiteRow32(row []float32, what string) error {
	for i, value := range row {
		if !finite32(value) {
			return fmt.Errorf("model: %s[%d] is non-finite", what, i)
		}
	}
	return nil
}

// positionsContiguous reports whether positions is exactly lo, lo+1, ...
func positionsContiguous(positions []int, lo int) bool {
	for i, p := range positions {
		if p != lo+i {
			return false
		}
	}
	return true
}

func (s *V41AttentionState) publishUpdates(updates []V41AttentionStateUpdate) error {
	if s == nil {
		return fmt.Errorf("model: nil V41 attention state")
	}
	if err := s.validateUpdates(updates); err != nil {
		return err
	}
	s.publish(updates)
	return nil
}

func (s *V41AttentionState) Step(projectedKV []float32, updates []V41AttentionStateUpdate) error {
	if s == nil {
		return fmt.Errorf("model: nil V41 attention state")
	}
	if s.nextWindowPos == 0 {
		return fmt.Errorf("model: V41 attention state step requires a prefilled state")
	}
	if len(projectedKV) != s.headDim {
		return fmt.Errorf("model: V41 attention state step KV width %d, want %d", len(projectedKV), s.headDim)
	}
	for i, value := range projectedKV {
		if !finite32(value) {
			return fmt.Errorf("model: V41 attention state KV[%d] is non-finite", i)
		}
	}
	if err := s.validateUpdates(updates); err != nil {
		return err
	}

	copy(s.window[s.nextWindowPos%s.windowSize], projectedKV)
	s.nextWindowPos++
	s.nextCompressRow++
	s.publish(updates)
	return nil
}

func (s *V41AttentionState) PublishCandidates(ratio int, mask []bool) error {
	if s == nil {
		return fmt.Errorf("model: nil V41 attention state")
	}
	if ratio < 0 || ratio > s.ratioCap {
		return fmt.Errorf("model: V41 attention state candidate ratio %d outside [0,%d]", ratio, s.ratioCap)
	}
	s.candidates = append([]bool(nil), mask...)
	s.candidateRatio = ratio
	s.candidatesSet = true
	return nil
}

func (s *V41AttentionState) PublishTopK(ratio int, rows [][]int32) error {
	if s == nil {
		return fmt.Errorf("model: nil V41 attention state")
	}
	if ratio < 0 || ratio > s.ratioCap {
		return fmt.Errorf("model: V41 attention state top-k ratio %d outside [0,%d]", ratio, s.ratioCap)
	}
	out := make([][]int32, len(rows))
	for i, row := range rows {
		out[i] = append([]int32(nil), row...)
	}
	s.topk = out
	s.topkRatio = ratio
	s.topkSet = true
	return nil
}

func (s *V41AttentionState) Reset() {
	if s == nil {
		return
	}
	for i := range s.window {
		for j := range s.window[i] {
			s.window[i][j] = 0
		}
	}
	s.nextWindowPos = 0
	s.nextCompressRow = 0
	s.retainedWindowRows = 0
	s.partialKV = nil
	s.partialPositions = nil
	s.retainedCopies = 0
	s.publicationPrefix = nil
	s.kvPublications = make(map[v41AttentionPublicationKey][]float32)
	s.indexPublications = make(map[v41AttentionPublicationKey][]float32)
	s.kvPublishedEnd = make(map[int]int)
	s.indexPublishedEnd = make(map[int]int)
	s.candidates = nil
	s.candidatesSet = false
	s.candidateRatio = 0
	s.topk = nil
	s.topkSet = false
	s.topkRatio = 0
	s.validatedPrefix = v41ValidatedPrefix{}
	s.kvRowViews, s.indexRowViews = nil, nil
}

// WindowKV returns a copy of the current logical window, oldest slot first.
func (s *V41AttentionState) WindowKV() [][]float32 {
	if s == nil {
		return nil
	}
	out := make([][]float32, s.windowSize)
	for i := 0; i < s.windowSize; i++ {
		slot := (s.nextWindowPos + i) % s.windowSize
		out[i] = append([]float32(nil), s.window[slot]...)
	}
	return out
}

func (s *V41AttentionState) KVSourceRows(sourceLayerID int) ([][]float32, bool) {
	return s.kvSourceRows(sourceLayerID, true)
}

func (s *V41AttentionState) borrowKVSourceRows(sourceLayerID int) ([][]float32, bool) {
	return s.kvSourceRows(sourceLayerID, false)
}

func (s *V41AttentionState) kvSourceRows(sourceLayerID int, copyPayload bool) ([][]float32, bool) {
	return s.sourceRows(false, sourceLayerID, copyPayload)
}

func (s *V41AttentionState) IndexKeys(sourceLayerID int) ([][]float32, bool) {
	return s.indexKeys(sourceLayerID, true)
}

func (s *V41AttentionState) borrowIndexKeys(sourceLayerID int) ([][]float32, bool) {
	return s.indexKeys(sourceLayerID, false)
}

func (s *V41AttentionState) indexKeys(sourceLayerID int, copyPayload bool) ([][]float32, bool) {
	return s.sourceRows(true, sourceLayerID, copyPayload)
}

var v41RowViewRebuildProbe func(index bool, source, rows int)

func (s *V41AttentionState) publication(index bool, key v41AttentionPublicationKey) ([]float32, bool) {
	if index {
		return s.indexPublication(key)
	}
	return s.kvPublication(key)
}

func (s *V41AttentionState) sourceRows(index bool, source int, copyPayload bool) ([][]float32, bool) {
	if s == nil {
		return nil, false
	}
	ends, views := s.kvPublishedEnd, &s.kvRowViews
	if index {
		ends, views = s.indexPublishedEnd, &s.indexRowViews
	}
	end := ends[source]
	if !copyPayload && end > 0 {
		if view := (*views)[source]; len(view) >= end && len(view[end-1]) > 0 {
			last := view[end-1]
			anchor, ok := s.publication(index, v41AttentionPublicationKey{sourceLayer: source, start: end - 1, end: end})
			if ok && len(anchor) == len(last) && &anchor[0] == &last[0] {
				if len(view) > end {
					clear(view[end:])
					(*views)[source] = view[:end]
				}
				return view[:end:end], true
			}
		}
	}
	if end == 0 {
		return nil, false
	}
	if !copyPayload {
		if probe := v41RowViewRebuildProbe; probe != nil {
			probe(index, source, end)
		}
	}
	out := make([][]float32, 0, end)
	for start := 0; start < end; start++ {
		key := v41AttentionPublicationKey{sourceLayer: source, start: start, end: start + 1}
		row, ok := s.publication(index, key)
		if !ok {
			if !copyPayload {
				delete(*views, source)
			}
			return nil, false
		}
		if copyPayload {
			row = append([]float32(nil), row...)
		}
		out = append(out, row)
	}
	if !copyPayload {
		if *views == nil {
			*views = make(map[int][][]float32)
		}
		(*views)[source] = out
	}
	return out, true
}

func extendV41RowView(views map[int][][]float32, source, start int, row []float32) {
	view, armed := views[source]
	if !armed {
		return
	}
	if len(view) < start {
		delete(views, source)
		return
	}
	clear(view[start:])
	views[source] = append(view[:start], row)
}

func (s *V41AttentionState) Candidates() ([]bool, int, bool) {
	if s == nil || !s.candidatesSet {
		return nil, 0, false
	}
	return append([]bool(nil), s.candidates...), s.candidateRatio, true
}

func (s *V41AttentionState) topKReadOnly() ([][]int32, int, bool) {
	if s == nil || !s.topkSet {
		return nil, 0, false
	}
	return s.topk, s.topkRatio, true
}

func (s *V41AttentionState) TopK() ([][]int32, int, bool) {
	if s == nil || !s.topkSet {
		return nil, 0, false
	}
	out := make([][]int32, len(s.topk))
	for i, row := range s.topk {
		out[i] = append([]int32(nil), row...)
	}
	return out, s.topkRatio, true
}

func (s *V41AttentionState) validateKV(projectedKV [][]float32) error {
	for pos, row := range projectedKV {
		if len(row) != s.headDim {
			return fmt.Errorf("model: V41 attention state KV[%d] width %d, want %d", pos, len(row), s.headDim)
		}
		for i, value := range row {
			if !finite32(value) {
				return fmt.Errorf("model: V41 attention state KV[%d][%d] is non-finite", pos, i)
			}
		}
	}
	return nil
}

func (s *V41AttentionState) validateUpdates(updates []V41AttentionStateUpdate) error {
	lastLayer := -1
	for i, up := range updates {
		ref := up.Ref
		if ref.LayerID < 0 {
			return fmt.Errorf("model: V41 attention state update[%d] layer %d is negative", i, ref.LayerID)
		}
		if ref.LayerID < lastLayer {
			return fmt.Errorf("model: V41 attention state update[%d] layer %d is out of stack order after %d", i, ref.LayerID, lastLayer)
		}
		if ref.Ratio < 0 || ref.Ratio > s.ratioCap {
			return fmt.Errorf("model: V41 attention state update[%d] ratio %d outside [0,%d]", i, ref.Ratio, s.ratioCap)
		}
		if up.Latent != nil {
			if !ref.IsKVSource {
				return fmt.Errorf("model: V41 attention state update[%d] layer %d is not a KV source", i, ref.LayerID)
			}
			if ref.Ratio <= 0 {
				return fmt.Errorf("model: V41 attention state update[%d] layer %d has ratio 0 but supplied a latent", i, ref.LayerID)
			}
			if len(up.Latent) != s.headDim {
				return fmt.Errorf("model: V41 attention state update[%d] latent width %d, want %d", i, len(up.Latent), s.headDim)
			}
			if err := s.finiteRow(up.Latent, "latent"); err != nil {
				return fmt.Errorf("model: V41 attention state update[%d]: %w", i, err)
			}
		}
		if up.IndexKey != nil {
			if !ref.IsIndexSource {
				return fmt.Errorf("model: V41 attention state update[%d] layer %d is not an index source", i, ref.LayerID)
			}
			if ref.Ratio <= 0 {
				return fmt.Errorf("model: V41 attention state update[%d] layer %d has ratio 0 but supplied an index key", i, ref.LayerID)
			}
			if len(up.IndexKey) != s.indexWidth() {
				return fmt.Errorf("model: V41 attention state update[%d] index key width %d, want %d", i, len(up.IndexKey), s.indexWidth())
			}
			if err := s.finiteRow(up.IndexKey, "index key"); err != nil {
				return fmt.Errorf("model: V41 attention state update[%d]: %w", i, err)
			}
		}
		lastLayer = ref.LayerID
	}
	return nil
}

func (s *V41AttentionState) finiteRow(row []float32, what string) error {
	for i, value := range row {
		if !finite32(value) {
			return fmt.Errorf("%s[%d] is non-finite", what, i)
		}
	}
	return nil
}

func (s *V41AttentionState) publish(updates []V41AttentionStateUpdate) {
	for _, up := range updates {
		if up.Latent != nil {
			start := s.kvPublishedEnd[up.Ref.LayerID]
			key := v41AttentionPublicationKey{sourceLayer: up.Ref.LayerID, start: start, end: start + 1}
			row := append([]float32(nil), up.Latent...)
			s.kvPublications[key] = row
			s.kvPublishedEnd[up.Ref.LayerID] = start + 1
			extendV41RowView(s.kvRowViews, up.Ref.LayerID, start, row)
		}
		if up.IndexKey != nil {
			start := s.indexPublishedEnd[up.Ref.LayerID]
			key := v41AttentionPublicationKey{sourceLayer: up.Ref.LayerID, start: start, end: start + 1}
			row := append([]float32(nil), up.IndexKey...)
			s.indexPublications[key] = row
			s.indexPublishedEnd[up.Ref.LayerID] = start + 1
			extendV41RowView(s.indexRowViews, up.Ref.LayerID, start, row)
		}
	}
}
