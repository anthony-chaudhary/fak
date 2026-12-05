package model

import (
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sync"
	"weak"
)

func v41BF16(x float32) float32 {
	if v41HostBF16Witness.Load() {
		v41HostBF16Rounds.Add(1)
	}
	bits := math.Float32bits(x)
	if bits&0x7f800000 != 0x7f800000 {
		bits += 0x7fff + ((bits >> 16) & 1)
	}
	return math.Float32frombits(bits & 0xffff0000)
}

type v41EngramStage struct {
	layout        V41EngramLayout
	hashPrototype *V41EngramHashState
	caches        []*V41EngramRowCache
	columns       int
	headDim       int
	hc            int
	layerIDs      []int
	rowBytes      int
	bindings      []V41EngramArtifactBinding
}

var v41EngramStages sync.Map // map[weak.Pointer[Model]]*v41EngramStage

// v41DetachEngramStage removes the model's wired Engram stage, if any.
func (m *Model) v41DetachEngramStage() { v41EngramStages.Delete(weak.Make(m)) }

// v41EngramStageFor returns the model's wired Engram stage, or nil.
func (m *Model) v41EngramStageFor() *v41EngramStage {
	if m == nil {
		return nil
	}
	v, ok := v41EngramStages.Load(weak.Make(m))
	runtime.KeepAlive(m)
	if !ok {
		return nil
	}
	stage, _ := v.(*v41EngramStage)
	return stage
}

func (m *Model) wireV41Engram(layout V41EngramLayout, srcs []V41EngramRowSource, budgetBytes int64) error {
	return m.wireV41EngramWithPolicy(layout, srcs, budgetBytes, V41EngramCacheLRU, 0)
}

func (m *Model) wireV41EngramWithPolicy(layout V41EngramLayout, srcs []V41EngramRowSource, budgetBytes int64, policy V41EngramCachePolicy, readWorkers int) error {
	if m == nil || m.Cfg.DeepSeekV41 == nil {
		return fmt.Errorf("%w: Engram stage needs a V4.1 config", ErrV41NativeUnsupported)
	}
	if err := layout.validate(); err != nil {
		return fmt.Errorf("%w: %v", ErrV41NativeUnsupported, err)
	}
	ids := m.Cfg.DeepSeekV41.EngramLayerIDs
	if len(ids) != len(layout.Rows) || len(srcs) != len(layout.Rows) {
		return fmt.Errorf("%w: Engram declares %d layers, layout has %d row counts, %d sources",
			ErrV41NativeUnsupported, len(ids), len(layout.Rows), len(srcs))
	}
	columns := (layout.MaxNgramSize - 1) * layout.HeadsPerNgram
	rowBytes := srcs[0].RowBytes()
	if rowBytes != V41EngramPackedRowBytes && rowBytes != V41EngramF32RowBytes {
		return fmt.Errorf("%w: Engram source row width %d is neither packed %d nor f32 %d",
			ErrV41NativeUnsupported, rowBytes, V41EngramPackedRowBytes, V41EngramF32RowBytes)
	}
	for i, src := range srcs {
		if src == nil {
			return fmt.Errorf("%w: nil Engram row source for layer %d", ErrV41NativeUnsupported, ids[i])
		}
		if got := src.RowBytes(); got != rowBytes {
			return fmt.Errorf("%w: Engram source for layer %d has row width %d, want %d (all sources must share one dialect)",
				ErrV41NativeUnsupported, ids[i], got, rowBytes)
		}
	}
	cached := srcs
	if rowBytes == V41EngramF32RowBytes {
		encoded := make([]V41EngramRowSource, len(srcs))
		var encoding string
		for i, src := range srcs {
			form, ok := v41EngramEncodedForm(src)
			if !ok || (i > 0 && form.encoding != encoding) {
				encoded = nil
				break
			}
			encoded[i], encoding = form, form.encoding
		}
		if encoded != nil {
			cached, rowBytes = encoded, encoded[0].RowBytes()
		}
	}
	caches := make([]*V41EngramRowCache, len(cached))
	for i, src := range cached {
		budget := budgetBytes
		if budget < int64(rowBytes) {
			budget = int64(rowBytes)
		}
		cache, err := NewV41EngramRowCache(src, V41EngramRowCacheOptions{
			TableRows: int(layout.Rows[i]), RowBytes: rowBytes, BudgetBytes: budget, CachePolicy: policy, ReadWorkers: readWorkers,
		})
		if err != nil {
			return fmt.Errorf("%w: %v", ErrV41NativeUnsupported, err)
		}
		caches[i] = cache
	}
	hashPrototype, err := NewV41EngramHashState(layout)
	if err != nil {
		return fmt.Errorf("%w: %w", ErrV41NativeUnsupported, err)
	}
	stage := &v41EngramStage{
		layout: hashPrototype.layout, hashPrototype: hashPrototype, caches: caches, columns: columns,
		headDim: m.Cfg.DeepSeekV41.EngramHeadDim, hc: 4,
		layerIDs: append([]int(nil), ids...), rowBytes: rowBytes,
	}
	stage.bindings = make([]V41EngramArtifactBinding, len(srcs))
	for i, src := range srcs {
		stage.bindings[i], _ = V41EngramBinding(src)
	}
	key := weak.Make(m)
	if _, loaded := v41EngramStages.Swap(key, stage); !loaded {
		runtime.AddCleanup(m, func(k weak.Pointer[Model]) { v41EngramStages.Delete(k) }, key)
	}
	return nil
}

// cacheIndex returns the cache index for decoder layer l, or -1.
func (s *v41EngramStage) cacheIndex(l int) int {
	for i, id := range s.layerIDs {
		if id == l {
			return i
		}
	}
	return -1
}

func decodeV41EngramRow(row []byte, dim, rowBytes int) ([]float32, error) {
	v41NoteHostEngramRowDecode()
	return allocateV41EngramRow(row, dim, rowBytes)
}

func decodeV41EngramRowInto(dst []float32, offset int, row []byte, dim, rowBytes int) error {
	v41NoteHostEngramRowDecode()
	var block [qkK]float32
	if err := decodeV41EngramRowValues(&block, row, dim, rowBytes); err != nil {
		return err
	}
	copy(dst[offset:], block[:dim])
	return nil
}

func allocateV41EngramRow(row []byte, dim, rowBytes int) ([]float32, error) {
	var block [qkK]float32
	if err := decodeV41EngramRowValues(&block, row, dim, rowBytes); err != nil {
		return nil, err
	}
	if rowBytes == v41EngramQ2KEncodedRowBytes || rowBytes == v41EngramIQ4NLEncodedRowBytes {
		return append([]float32(nil), block[:dim]...), nil
	}
	out := make([]float32, dim)
	copy(out, block[:dim])
	return out, nil
}

func decodeV41EngramRowValues(block *[qkK]float32, row []byte, dim, rowBytes int) error {
	switch rowBytes {
	case V41EngramPackedRowBytes:
		if len(row) != V41EngramPackedRowBytes {
			return fmt.Errorf("%w: Engram packed row has %d bytes, want %d",
				ErrV41NativeUnsupported, len(row), V41EngramPackedRowBytes)
		}
		if dim <= 0 || dim > 256 {
			return fmt.Errorf("%w: Engram row dim %d outside [1,256]", ErrV41NativeUnsupported, dim)
		}
		for j := 0; j < dim; j++ {
			code := row[j]
			scale := row[256+j/32]
			if code&127 == 127 || scale == 255 {
				return fmt.Errorf("%w: Engram row has a NaN code/scale byte at %d", ErrV41NativeUnsupported, j)
			}
			value := v41BF16(fp8E4M3ToF32(code) * float32(math.Ldexp(1, int(scale)-127)))
			if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
				return fmt.Errorf("%w: Engram row value %d is non-finite", ErrV41NativeUnsupported, j)
			}
			block[j] = value
		}
		return nil
	case v41EngramQ2KEncodedRowBytes:
		if len(row) != v41EngramQ2KEncodedRowBytes {
			return fmt.Errorf("%w: Engram q2_k row has %d bytes, want %d", ErrV41NativeUnsupported, len(row), v41EngramQ2KEncodedRowBytes)
		}
		if dim <= 0 || dim > qkK {
			return fmt.Errorf("%w: Engram q2_k row dim %d outside [1,%d]", ErrV41NativeUnsupported, dim, qkK)
		}
		q2kDequantSuperBlockScalar(block[:], row)
		for j, value := range block[:dim] {
			if !finite32(value) {
				return fmt.Errorf("%w: Engram q2_k row value %d is non-finite", ErrV41NativeUnsupported, j)
			}
		}
		return nil
	case v41EngramIQ4NLEncodedRowBytes:
		if len(row) != v41EngramIQ4NLEncodedRowBytes {
			return fmt.Errorf("%w: Engram iq4_nl row has %d bytes, want %d", ErrV41NativeUnsupported, len(row), v41EngramIQ4NLEncodedRowBytes)
		}
		if dim <= 0 || dim > qkK {
			return fmt.Errorf("%w: Engram iq4_nl row dim %d outside [1,%d]", ErrV41NativeUnsupported, dim, qkK)
		}
		for b := 0; b < qkK/iq4nlBlockWeights; b++ {
			iq4nlDequantBlock(block[b*iq4nlBlockWeights:], row[b*iq4nlBlockBytes:])
		}
		for j, value := range block[:dim] {
			if !finite32(value) {
				return fmt.Errorf("%w: Engram iq4_nl row value %d is non-finite", ErrV41NativeUnsupported, j)
			}
		}
		return nil
	case V41EngramF32RowBytes:
		if len(row) != V41EngramF32RowBytes {
			return fmt.Errorf("%w: Engram f32 row has %d bytes, want %d",
				ErrV41NativeUnsupported, len(row), V41EngramF32RowBytes)
		}
		if dim <= 0 || dim > qkK {
			return fmt.Errorf("%w: Engram f32 row dim %d outside [1,%d]", ErrV41NativeUnsupported, dim, qkK)
		}
		for j := 0; j < dim; j++ {
			value := math.Float32frombits(binary.LittleEndian.Uint32(row[j*4:]))
			if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
				return fmt.Errorf("%w: Engram f32 row value %d is non-finite", ErrV41NativeUnsupported, j)
			}
			block[j] = value
		}
		return nil
	default:
		return fmt.Errorf("%w: unsupported Engram row width %d", ErrV41NativeUnsupported, rowBytes)
	}
}

func dequantV41EngramRow(row []byte, dim int) ([]float32, error) {
	return allocateV41EngramRow(row, dim, V41EngramPackedRowBytes)
}

func (m *Model) v41EngramInject(l int, x [][]float32, streams [][][]float32, full bool, seq []int, eps float32) error {
	return m.v41EngramInjectWithProjection(l, x, streams, full, seq, eps, nil)
}

func (m *Model) v41EngramInjectWithProjection(l int, x [][]float32, streams [][][]float32, full bool, seq []int, eps float32, project v41EngramProjectionFunc) error {
	geometry, layerRows, err := m.v41EngramLayerRows(l, seq)
	if err != nil {
		return err
	}
	geometry.project = project
	_, err = m.v41EngramInjectPrepared(l, x, streams, full, len(seq), layerRows, eps, geometry)
	return err
}

func (m *Model) v41EngramLayerRows(l int, seq []int) (v41EngramGeometry, []uint32, error) {
	geometry, err := m.v41EngramInjectionGeometry(l, len(seq))
	if err != nil {
		return v41EngramGeometry{}, nil, err
	}
	stage, cacheIdx := geometry.stage, geometry.cacheIdx
	layerRows, err := stage.hashPrototype.Clone().hashLayers(seq, nil, cacheIdx, cacheIdx+1)
	if err != nil {
		return v41EngramGeometry{}, nil, v41StageErr(v41StageEngram, l, fmt.Errorf("%w: %w", ErrV41NativeUnsupported, err))
	}
	return geometry, layerRows, nil
}

const v41EngramFoldedGateLeaf = "engram_folded_gate.weight"

func v41EngramGateParamsErr(l int, eps float32, qNorm, kNorm []float32) error {
	if !finite32(eps) {
		return v41StageErr(v41StageEngram, l,
			fmt.Errorf("%w: Engram gate epsilon is non-finite", ErrV41NativeUnsupported))
	}
	for _, norm := range [...]struct {
		leaf   string
		values []float32
	}{{"engram_q_norm.weight", qNorm}, {"engram_k_norm.weight", kNorm}} {
		for i, value := range norm.values {
			if !finite32(value) {
				return v41StageErr(v41StageEngram, l,
					fmt.Errorf("%w: Engram %s value[%d] is non-finite", ErrV41NativeUnsupported, norm.leaf, i))
			}
		}
	}
	return nil
}

func v41EngramFoldedCoefErr(l int, coef []float32) error {
	for i, value := range coef {
		if !finite32(value) {
			return v41StageErr(v41StageEngram, l,
				fmt.Errorf("%w: Engram %s value[%d] is non-finite", ErrV41NativeUnsupported, v41EngramFoldedGateLeaf, i))
		}
	}
	return nil
}

func v41EngramDecodePosition(l int, stage *v41EngramStage, cacheIdx int, gathered [][]byte, t, cols, dim int, dst []float32) error {
	for c := 0; c < cols; c++ {
		if err := decodeV41EngramRowInto(dst, c*dim, gathered[t*cols+c], dim, stage.rowBytes); err != nil {
			// A successful source read can poison other cached rows in this layer.
			stage.caches[cacheIdx].invalidateRows()
			return v41StageErr(v41StageEngram, l, err)
		}
	}
	return nil
}

type v41EngramGeometry struct {
	stage            *v41EngramStage
	cacheIdx         int
	H, dim, cols, hc int
	qNorm, kNorm     []float32
	coef             []float32
	project          v41EngramProjectionFunc
}

func (m *Model) v41EngramInjectionGeometry(l, positions int) (v41EngramGeometry, error) {
	stage := m.v41EngramStageFor()
	if stage == nil || stage.hashPrototype == nil {
		return v41EngramGeometry{}, v41StageErr(v41StageEngram, l,
			fmt.Errorf("%w: layer %d declares Engram but no row source is wired", ErrV41NativeUnsupported, l))
	}
	cacheIdx := stage.cacheIndex(l)
	if cacheIdx < 0 {
		return v41EngramGeometry{}, v41StageErr(v41StageEngram, l,
			fmt.Errorf("%w: layer %d is not a declared Engram layer", ErrV41NativeUnsupported, l))
	}
	cfg := m.Cfg
	H := cfg.HiddenSize
	dim := stage.headDim
	cols := stage.columns
	hc := stage.hc

	_, _, normCells, err := m.v41EngramProjectionDimensions(l, stage)
	if err != nil {
		return v41EngramGeometry{}, err
	}
	if _, ok := checkedMulInt(positions, cols); positions < 0 || !ok {
		return v41EngramGeometry{}, v41StageErr(v41StageEngram, l,
			fmt.Errorf("%w: Engram row identifiers %d positions x %d columns overflow", ErrV41NativeUnsupported, positions, cols))
	}
	unfolded := m.has(layerName(l, "engram_q_norm.weight")) || m.has(layerName(l, "engram_k_norm.weight"))
	folded := m.has(layerName(l, v41EngramFoldedGateLeaf))
	switch {
	case folded && unfolded:
		return v41EngramGeometry{}, v41StageErr(v41StageEngram, l, fmt.Errorf(
			"%w: Engram gate coefficients are ambiguous at layer %d: %s coexists with the unfolded q/k norms; exactly one form is admitted",
			ErrV41NativeUnsupported, l, layerName(l, v41EngramFoldedGateLeaf)))
	case folded:
		coef := m.tensor(layerName(l, v41EngramFoldedGateLeaf))
		if len(coef) != normCells {
			return v41EngramGeometry{}, v41StageErr(v41StageEngram, l,
				fmt.Errorf("%w: Engram folded gate coefficients are mis-shaped at layer %d", ErrV41NativeUnsupported, l))
		}
		if err := v41EngramFoldedCoefErr(l, coef); err != nil {
			return v41EngramGeometry{}, err
		}
		return v41EngramGeometry{stage: stage, cacheIdx: cacheIdx, H: H, dim: dim, cols: cols, hc: hc, coef: coef}, nil
	default:
		if !m.has(layerName(l, "engram_q_norm.weight")) || !m.has(layerName(l, "engram_k_norm.weight")) {
			return v41EngramGeometry{}, v41StageErr(v41StageEngram, l, fmt.Errorf("%w: Engram mixing norms are absent or mis-shaped at layer %d", ErrV41NativeUnsupported, l))
		}
		qNorm := m.tensor(layerName(l, "engram_q_norm.weight"))
		kNorm := m.tensor(layerName(l, "engram_k_norm.weight"))
		if len(qNorm) != normCells || len(kNorm) != normCells {
			return v41EngramGeometry{}, v41StageErr(v41StageEngram, l, fmt.Errorf("%w: Engram mixing norms are absent or mis-shaped at layer %d", ErrV41NativeUnsupported, l))
		}
		return v41EngramGeometry{stage: stage, cacheIdx: cacheIdx, H: H, dim: dim, cols: cols, hc: hc, qNorm: qNorm, kNorm: kNorm}, nil
	}
}

func (m *Model) v41EngramInjectPrepared(l int, x [][]float32, streams [][][]float32, full bool, positions int, layerRows []uint32, eps float32, geometry v41EngramGeometry) (gatheredRows int, err error) {
	return m.v41EngramInjectOwnedPrepared(l, x, streams, full, positions, layerRows, eps, geometry, nil)
}

func (m *Model) v41EngramInjectOwnedPrepared(l int, x [][]float32, streams [][][]float32, full bool, positions int, layerRows []uint32, eps float32, geometry v41EngramGeometry, gathered *v41EngramGatheredRows) (gatheredRows int, err error) {
	stage, cacheIdx := geometry.stage, geometry.cacheIdx
	H, dim, cols, hc := geometry.H, geometry.dim, geometry.cols, geometry.hc
	qNorm, kNorm := geometry.qNorm, geometry.kNorm
	project := m.v41EngramProjector(l, (hc+1)*H, cols*dim, geometry.project)
	if positions < 0 || len(layerRows) != positions*cols {
		return gatheredRows, v41StageErr(v41StageEngram, l,
			fmt.Errorf("%w: Engram row identifiers %d, want %d positions x %d columns", ErrV41NativeUnsupported, len(layerRows), positions, cols))
	}
	// These shared gate parameters are consumed by every position.
	if err := v41EngramGateParamsErr(l, eps, qNorm, kNorm); err != nil {
		return gatheredRows, err
	}
	coef := geometry.coef
	if err := v41EngramFoldedCoefErr(l, coef); err != nil {
		return gatheredRows, err
	}
	if coef == nil {
		coef = make([]float32, hc*H)
		for s := 0; s < hc; s++ {
			for i := 0; i < H; i++ {
				coef[s*H+i] = qNorm[s*H+i] * kNorm[s*H+i]
			}
		}
	}
	if len(x) < positions {
		return gatheredRows, v41StageErr(v41StageEngram, l,
			fmt.Errorf("%w: Engram hidden geometry has %d positions for %d tokens",
				ErrV41NativeUnsupported, len(x), positions))
	}
	for t := range positions {
		if len(x[t]) != H {
			return gatheredRows, v41StageErr(v41StageEngram, l,
				fmt.Errorf("%w: Engram hidden geometry position %d has width %d, want %d",
					ErrV41NativeUnsupported, t, len(x[t]), H))
		}
	}
	if gathered == nil {
		gathered, err = m.v41EngramGatherRows(l, positions, layerRows, eps, geometry)
		if err != nil {
			return gatheredRows, err
		}
	} else if gathered.layer != l || gathered.stage != stage || gathered.cacheIdx != cacheIdx || gathered.dim != dim || len(gathered.rows) != len(layerRows) {
		return gatheredRows, v41StageErr(v41StageEngram, l,
			fmt.Errorf("%w: Engram retained row owner does not match current injection", ErrV41NativeUnsupported))
	}

	gatheredRows = len(layerRows)
	rowVec := make([]float32, cols*dim)

	if full {
		if len(streams) < positions {
			return gatheredRows, v41StageErr(v41StageEngram, l,
				fmt.Errorf("%w: Engram full geometry has %d stream positions for %d tokens",
					ErrV41NativeUnsupported, len(streams), positions))
		}
		for t := range positions {
			if len(streams[t]) < hc {
				return gatheredRows, v41StageErr(v41StageEngram, l,
					fmt.Errorf("%w: Engram full geometry position %d has %d streams, want >= %d",
						ErrV41NativeUnsupported, t, len(streams[t]), hc))
			}
			for s := 0; s < hc; s++ {
				if len(streams[t][s]) != H {
					return gatheredRows, v41StageErr(v41StageEngram, l,
						fmt.Errorf("%w: Engram full geometry stream [%d][%d] has width %d, want %d",
							ErrV41NativeUnsupported, t, s, len(streams[t][s]), H))
				}
			}
		}
	}
	for t := range positions {
		if err := v41EngramDecodePosition(l, stage, cacheIdx, gathered.rows, t, cols, dim, rowVec); err != nil {
			return gatheredRows, err
		}
		projected, projectionErr := project(rowVec)
		if projectionErr != nil {
			return gatheredRows, projectionErr
		}
		value := make([]float32, H)
		for i := 0; i < H; i++ {
			value[i] = v41BF16(projected[hc*H+i])
		}
		h := x[t]
		var acc []float32
		if !full {
			acc = make([]float32, H)
		}
		for s := 0; s < hc; s++ {
			hs := h
			if full {
				hs = streams[t][s]
			}
			var h2, k2, dotSum float32
			for i := 0; i < H; i++ {
				key := v41BF16(projected[s*H+i])
				hi := hs[i]
				h2 += float32(hi * hi)
				k2 += float32(key * key)
				dotSum += float32(float32(hi*coef[s*H+i]) * key)
			}
			dot := dotSum * rsqrtf(h2/float32(H)+eps) * rsqrtf(k2/float32(H)+eps) * rsqrtf(float32(H))
			gate := float32(1) / (1 + expf(-copysignf(sqrtf(maxf(absf(dot), 1e-6)), dot)))
			if full {
				// Each stream receives its own gated value; do NOT sum across streams.
				stream := streams[t][s]
				for i := 0; i < H; i++ {
					// Keep the product F32 until after residual addition, then publish BF16.
					delta := float32(gate * value[i])
					published := v41BF16(float32(stream[i] + delta))
					if !finite32(published) {
						return gatheredRows, v41StageErr(v41StageEngram, l,
							fmt.Errorf("%w: Engram full residual [%d][%d][%d] is non-finite", ErrV41NativeUnsupported, t, s, i))
					}
					stream[i] = published
				}
			} else {
				for i := 0; i < H; i++ {
					acc[i] += v41BF16(gate * value[i])
				}
			}
		}
		if full {
			// Keep x synchronized for both aliased and independently owned callers.
			copy(x[t], streams[t][0])
		} else {
			for i := 0; i < H; i++ {
				published := h[i] + acc[i]
				if !finite32(published) {
					return gatheredRows, v41StageErr(v41StageEngram, l,
						fmt.Errorf("%w: Engram reduced residual [%d][%d] is non-finite", ErrV41NativeUnsupported, t, i))
				}
				h[i] = published
			}
		}
	}
	return gatheredRows, nil
}

type V41EngramWarmDelta struct {
	// Layers is the number of declared Engram layers touched.
	Layers int `json:"layers"`
	// Requested is the number of row addresses presented to the caches.
	Requested int64 `json:"requested"`
	// Hits is the number of requested rows already resident before this call.
	Hits int64 `json:"hits"`
	// Misses is the number of requested rows that required a backing read.
	Misses int64 `json:"misses"`
	// BytesRead is the number of backing bytes read by this call.
	BytesRead int64 `json:"bytes_read"`
}

func (d V41EngramWarmDelta) Resident() bool { return d.Requested > 0 && d.Misses == 0 }

func (m *Model) WarmV41EngramPrefix(tokens []int, mask []bool) (V41EngramWarmDelta, error) {
	var zero V41EngramWarmDelta
	if m == nil || m.Cfg.DeepSeekV41 == nil {
		return zero, fmt.Errorf("%w: Engram warm needs a V4.1 config", ErrV41NativeUnsupported)
	}
	if len(m.Cfg.DeepSeekV41.EngramLayerIDs) == 0 {
		return zero, fmt.Errorf("%w: model declares no Engram layers", ErrV41NativeUnsupported)
	}
	stage := m.v41EngramStageFor()
	if stage == nil {
		return zero, fmt.Errorf("%w: Engram stage is not wired", ErrV41NativeUnsupported)
	}
	if len(stage.caches) != len(stage.layout.Rows) || len(stage.layerIDs) != len(stage.caches) {
		return zero, fmt.Errorf("%w: Engram stage geometry is inconsistent", ErrV41NativeUnsupported)
	}

	hash, err := NewV41EngramHashState(stage.layout)
	if err != nil {
		return zero, v41StageErr(v41StageEngram, -1, fmt.Errorf("%w: %v", ErrV41NativeUnsupported, err))
	}
	rows, err := hash.Hash(tokens, mask)
	if err != nil {
		return zero, v41StageErr(v41StageEngram, -1, fmt.Errorf("%w: %v", ErrV41NativeUnsupported, err))
	}
	cols := stage.columns
	layers := len(stage.caches)
	stride := layers * cols
	if stride <= 0 || len(rows)%stride != 0 {
		return zero, v41StageErr(v41StageEngram, -1,
			fmt.Errorf("%w: hashed row geometry is not a whole number of tokens", ErrV41NativeUnsupported))
	}

	before := make([]V41EngramRowStats, layers)
	for i, cache := range stage.caches {
		before[i] = cache.Stats()
	}
	for layer, cache := range stage.caches {
		seen := make(map[uint32]struct{}, len(rows)/layers)
		for token := 0; token < len(rows)/stride; token++ {
			lo := token*stride + layer*cols
			for _, row := range rows[lo : lo+cols] {
				if _, ok := seen[row]; ok {
					continue
				}
				seen[row] = struct{}{}
				if err := cache.warmRow(int(row)); err != nil {
					return zero, v41StageErr(v41StageEngram, stage.layerIDs[layer],
						fmt.Errorf("%w: %v", ErrV41NativeUnsupported, err))
				}
			}
		}
	}

	// Snapshot differences include concurrent traffic through these shared caches.
	var delta V41EngramWarmDelta
	delta.Layers = layers
	for i, cache := range stage.caches {
		now := cache.Stats()
		delta.Hits += now.Hits - before[i].Hits
		delta.Misses += now.Misses - before[i].Misses
		delta.BytesRead += now.BytesRead - before[i].BytesRead
	}
	delta.Requested = delta.Hits + delta.Misses
	return delta, nil
}

func absf(x float32) float32 {
	if x < 0 {
		return -x
	}
	return x
}

func maxf(a, b float32) float32 {
	if a > b {
		return a
	}
	return b
}

func copysignf(mag, sign float32) float32 {
	return float32(math.Copysign(float64(mag), float64(sign)))
}

func sqrtf(x float32) float32 { return float32(math.Sqrt(float64(x))) }

func rsqrtf(x float32) float32 { return float32(1 / math.Sqrt(float64(x))) }

func expf(x float32) float32 { return float32(math.Exp(float64(x))) }

func (m *Model) v41IncrementalEngramRows(stage *v41EngramStage, history []int, id, layer int) (rows []uint32, err error) {
	opened := m.v41NowNanos()
	hashed := 0
	defer func() {
		var nanos int64
		if opened != 0 {
			nanos = m.v41NowNanos() - opened
		}
		m.v41NoteIncrementalEngram(0, 0, hashed, nanos)
	}()
	if stage == nil || stage.hashPrototype == nil {
		return nil, v41StageErr(v41StageEngram, layer,
			fmt.Errorf("%w: layer %d declares Engram but no row source is wired", ErrV41NativeUnsupported, layer))
	}
	if _, err := m.v41EngramInjectionGeometry(layer, 1); err != nil {
		return nil, err
	}
	hash := stage.hashPrototype.Clone()
	start := len(history) - len(hash.tail)
	if start < 0 {
		start = 0
	}
	if _, err := hash.Hash(history[start:], nil); err != nil {
		return nil, v41StageErr(v41StageEngram, layer, fmt.Errorf("%w: %w", ErrV41NativeUnsupported, err))
	}
	hashed = len(history) - start
	rows, err = hash.Hash([]int{id}, nil)
	if err != nil {
		return nil, v41StageErr(v41StageEngram, layer, fmt.Errorf("%w: %w", ErrV41NativeUnsupported, err))
	}
	hashed++
	return rows, nil
}
