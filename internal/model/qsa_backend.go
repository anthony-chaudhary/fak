package model

import (
	"errors"
	"fmt"
	"math"
	"sync"
)

const QSAPluggableBackendPath = "qwen38/qsa-pluggable-backend-v1"

// QSAPhase names one phase of the QSA two-phase program.
type QSAPhase int

const (
	QSAPhaseIndexerSelection QSAPhase = iota
	QSAPhaseCoreAttention
)

// String names the phase for reports and refusals.
func (p QSAPhase) String() string {
	switch p {
	case QSAPhaseIndexerSelection:
		return "indexer-selection"
	case QSAPhaseCoreAttention:
		return "core-attention"
	default:
		return fmt.Sprintf("qsa-phase-%d", int(p))
	}
}

// qsaPhaseOrder is the only legal phase order for a QSA plan.
var qsaPhaseOrder = []QSAPhase{QSAPhaseIndexerSelection, QSAPhaseCoreAttention}

func qsaPhaseOrderOK(phases []QSAPhase) bool {
	if len(phases) != len(qsaPhaseOrder) {
		return false
	}
	for i, want := range qsaPhaseOrder {
		if phases[i] != want {
			return false
		}
	}
	return true
}

var ErrQSAParams = errors.New("model: qsa params or fixture shape is invalid")

var ErrQSAUnregisteredBackend = errors.New("model: qsa backend is not registered")

var ErrQSAPhaseOrder = errors.New("model: qsa plan phase order is not indexer-selection then core-attention")

type QSAUnregisteredBackendError struct {
	Path string
}

func (e *QSAUnregisteredBackendError) Error() string {
	return fmt.Sprintf("model: no QSA backend registered for path %q; refusing to run sparse attention", e.Path)
}

func (e *QSAUnregisteredBackendError) Unwrap() error { return ErrQSAUnregisteredBackend }

type QSAParams struct {
	TopK         int     // top-k KV tiles selected per query row
	HeadDim      int     // per-tile vector dimension
	SoftmaxScale float32 // core-attention softmax scale
}

type QSAFixture struct {
	QueryTiles [][]float32 // [queryRow][HeadDim]
	KeyTiles   [][]float32 // [kvTile][HeadDim]
	ValueTiles [][]float32 // [kvTile][HeadDim]
}

type QSAPlan struct {
	Params    QSAParams
	QueryRows int
	TileCount int
	Phases    []QSAPhase
}

func (p QSAPlan) valid() bool {
	return p.QueryRows > 0 && p.TileCount > 0 && qsaPhaseOrderOK(p.Phases)
}

type QSASelection [][]int

type QSAOutput [][]float32

type QSABackend interface {
	QSAPluggableBackendPath() string
	// Plan derives the execution plan from the params and the fixture.
	Plan(params QSAParams, fixture QSAFixture) (QSAPlan, error)
	SelectIndexer(plan QSAPlan, fixture QSAFixture) (QSASelection, error)
	// RunCore runs the core-attention phase over the selected tiles only.
	RunCore(plan QSAPlan, selection QSASelection, fixture QSAFixture) (QSAOutput, error)
}

func qsaValidateParams(params QSAParams, fixture QSAFixture) error {
	if params.TopK <= 0 || params.HeadDim <= 0 || params.SoftmaxScale <= 0 {
		return fmt.Errorf("%w: top_k=%d head_dim=%d softmax_scale=%v",
			ErrQSAParams, params.TopK, params.HeadDim, params.SoftmaxScale)
	}
	if len(fixture.QueryTiles) == 0 || len(fixture.KeyTiles) == 0 || len(fixture.ValueTiles) == 0 {
		return fmt.Errorf("%w: empty fixture (query=%d key=%d value=%d tiles)",
			ErrQSAParams, len(fixture.QueryTiles), len(fixture.KeyTiles), len(fixture.ValueTiles))
	}
	if len(fixture.KeyTiles) != len(fixture.ValueTiles) {
		return fmt.Errorf("%w: key/value tile count mismatch (key=%d value=%d)",
			ErrQSAParams, len(fixture.KeyTiles), len(fixture.ValueTiles))
	}
	for i, row := range fixture.QueryTiles {
		if len(row) != params.HeadDim {
			return fmt.Errorf("%w: query tile %d has dim %d, want %d",
				ErrQSAParams, i, len(row), params.HeadDim)
		}
	}
	for i, row := range fixture.KeyTiles {
		if len(row) != params.HeadDim {
			return fmt.Errorf("%w: key tile %d has dim %d, want %d",
				ErrQSAParams, i, len(row), params.HeadDim)
		}
	}
	for i, row := range fixture.ValueTiles {
		if len(row) != params.HeadDim {
			return fmt.Errorf("%w: value tile %d has dim %d, want %d",
				ErrQSAParams, i, len(row), params.HeadDim)
		}
	}
	if params.TopK > len(fixture.KeyTiles) {
		return fmt.Errorf("%w: top_k=%d exceeds tile count %d",
			ErrQSAParams, params.TopK, len(fixture.KeyTiles))
	}
	return nil
}

// qsaDot returns the dot product of two equal-length vectors.
func qsaDot(a, b []float32) float32 {
	var sum float32
	for i := range a {
		sum += a[i] * b[i]
	}
	return sum
}

func qsaTopK(scores []float32, k int) []int {
	idx := make([]int, len(scores))
	for i := range idx {
		idx[i] = i
	}
	for i := 1; i < len(idx); i++ {
		for j := i; j > 0; j-- {
			a, b := idx[j], idx[j-1]
			if scores[a] > scores[b] {
				idx[j], idx[j-1] = idx[j-1], idx[j]
			} else {
				break
			}
		}
	}
	return idx[:k]
}

type QSAOracle struct{}

// NewQSAOracle returns the closed in-memory QSA oracle.
func NewQSAOracle() *QSAOracle { return &QSAOracle{} }

// QSAPluggableBackendPath reports the oracle's capability path.
func (o *QSAOracle) QSAPluggableBackendPath() string { return QSAPluggableBackendPath }

func (o *QSAOracle) Plan(params QSAParams, fixture QSAFixture) (QSAPlan, error) {
	if err := qsaValidateParams(params, fixture); err != nil {
		return QSAPlan{}, err
	}
	return QSAPlan{
		Params:    params,
		QueryRows: len(fixture.QueryTiles),
		TileCount: len(fixture.KeyTiles),
		Phases:    append([]QSAPhase(nil), qsaPhaseOrder...),
	}, nil
}

func (o *QSAOracle) SelectIndexer(plan QSAPlan, fixture QSAFixture) (QSASelection, error) {
	if err := qsaValidateParams(plan.Params, fixture); err != nil {
		return nil, err
	}
	if !plan.valid() {
		return nil, fmt.Errorf("%w: plan has %d query rows, %d tiles, phases %v",
			ErrQSAParams, plan.QueryRows, plan.TileCount, plan.Phases)
	}
	sel := make(QSASelection, plan.QueryRows)
	for row, q := range fixture.QueryTiles {
		scores := make([]float32, plan.TileCount)
		for t, k := range fixture.KeyTiles {
			scores[t] = qsaDot(q, k)
		}
		sel[row] = qsaTopK(scores, plan.Params.TopK)
	}
	return sel, nil
}

func (o *QSAOracle) RunCore(plan QSAPlan, selection QSASelection, fixture QSAFixture) (QSAOutput, error) {
	if err := qsaValidateParams(plan.Params, fixture); err != nil {
		return nil, err
	}
	if !plan.valid() {
		return nil, fmt.Errorf("%w: plan has %d query rows, %d tiles, phases %v",
			ErrQSAParams, plan.QueryRows, plan.TileCount, plan.Phases)
	}
	if len(selection) != plan.QueryRows {
		return nil, fmt.Errorf("%w: selection has %d rows, plan has %d",
			ErrQSAParams, len(selection), plan.QueryRows)
	}
	out := make(QSAOutput, plan.QueryRows)
	for row, q := range fixture.QueryTiles {
		tiles := selection[row]
		if len(tiles) != plan.Params.TopK {
			return nil, fmt.Errorf("%w: selection row %d has %d tiles, want %d",
				ErrQSAParams, row, len(tiles), plan.Params.TopK)
		}
		scores := make([]float32, len(tiles))
		for i, t := range tiles {
			scores[i] = qsaDot(q, fixture.KeyTiles[t]) * plan.Params.SoftmaxScale
		}
		max := scores[0]
		for _, s := range scores[1:] {
			if s > max {
				max = s
			}
		}
		weights := make([]float32, len(tiles))
		var sum float32
		for i, s := range scores {
			weights[i] = float32(math.Exp(float64(s - max)))
			sum += weights[i]
		}
		out[row] = make([]float32, plan.Params.HeadDim)
		for i, t := range tiles {
			w := weights[i] / sum
			v := fixture.ValueTiles[t]
			for d := 0; d < plan.Params.HeadDim; d++ {
				out[row][d] += w * v[d]
			}
		}
	}
	return out, nil
}

func RunQSA(backend QSABackend, params QSAParams, fixture QSAFixture) (QSAOutput, error) {
	if backend == nil {
		return nil, fmt.Errorf("%w: nil backend", ErrQSAParams)
	}
	plan, err := backend.Plan(params, fixture)
	if err != nil {
		return nil, err
	}
	if !qsaPhaseOrderOK(plan.Phases) {
		return nil, fmt.Errorf("%w: plan names phases %v, want %v",
			ErrQSAPhaseOrder, plan.Phases, qsaPhaseOrder)
	}
	if plan.QueryRows <= 0 || plan.TileCount <= 0 {
		return nil, fmt.Errorf("%w: plan has %d query rows, %d tiles",
			ErrQSAParams, plan.QueryRows, plan.TileCount)
	}
	selection, err := backend.SelectIndexer(plan, fixture)
	if err != nil {
		return nil, err
	}
	return backend.RunCore(plan, selection, fixture)
}

type QSARegistry struct {
	mu     sync.RWMutex
	byPath map[string]QSABackend
}

// NewQSARegistry returns an empty QSA backend registry.
func NewQSARegistry() *QSARegistry {
	return &QSARegistry{byPath: make(map[string]QSABackend)}
}

func (r *QSARegistry) Register(backend QSABackend) error {
	if backend == nil {
		return fmt.Errorf("%w: nil backend", ErrQSAParams)
	}
	path := backend.QSAPluggableBackendPath()
	if path == "" {
		return fmt.Errorf("%w: backend advertises an empty path", ErrQSAParams)
	}
	r.mu.Lock()
	r.byPath[path] = backend
	r.mu.Unlock()
	return nil
}

func (r *QSARegistry) Swap(path string, backend QSABackend) error {
	if backend == nil {
		return fmt.Errorf("%w: nil backend", ErrQSAParams)
	}
	if path == "" {
		return fmt.Errorf("%w: empty path", ErrQSAParams)
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, ok := r.byPath[path]; !ok {
		return &QSAUnregisteredBackendError{Path: path}
	}
	r.byPath[path] = backend
	return nil
}

func (r *QSARegistry) Lookup(path string) (QSABackend, error) {
	r.mu.RLock()
	backend, ok := r.byPath[path]
	r.mu.RUnlock()
	if !ok {
		return nil, &QSAUnregisteredBackendError{Path: path}
	}
	return backend, nil
}
