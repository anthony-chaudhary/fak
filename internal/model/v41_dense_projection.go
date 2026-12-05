package model

import (
	"errors"
	"fmt"
	"math"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func v41MHCProjectFull(wMix []float32, streams [][]float32, H int, eps float32, transposed bool) ([]float32, error) {
	return v41MHCProjectFullObserved(wMix, streams, H, eps, transposed, nil)
}

func v41MHCProjectFullObserved(wMix []float32, streams [][]float32, H int, eps float32, transposed bool, observe func(string)) ([]float32, error) {
	flatWidth := 4 * H
	if len(streams) != 4 || H <= 0 {
		return nil, fmt.Errorf("model: V41 full mHC projection wants 4 streams of width %d, got %d", H, len(streams))
	}
	for i, s := range streams {
		if len(s) != H {
			return nil, fmt.Errorf("model: V41 full mHC projection stream %d width %d, want %d", i, len(s), H)
		}
	}
	if len(wMix) != v41MHCMixWidth*flatWidth {
		return nil, fmt.Errorf("model: V41 full mHC projection weight has %d values, want %d", len(wMix), v41MHCMixWidth*flatWidth)
	}
	xflat := make([]float32, 0, flatWidth)
	for _, s := range streams {
		xflat = append(xflat, s...)
	}
	return v41MHCProjectFlatObserved(wMix, xflat, eps, transposed, observe)
}

func v41MHCProjectFlat(wMix, xflat []float32, eps float32, transposed bool) ([]float32, error) {
	return v41MHCProjectFlatObserved(wMix, xflat, eps, transposed, nil)
}

func v41MHCProjectFlatObserved(wMix, xflat []float32, eps float32, transposed bool, observe func(string)) ([]float32, error) {
	flatWidth := len(xflat)
	if len(wMix) != v41MHCMixWidth*flatWidth {
		return nil, fmt.Errorf("model: V41 full mHC projection weight has %d values, want %d", len(wMix), v41MHCMixWidth*flatWidth)
	}
	var ss float32
	if observe != nil {
		observe("rms-norm")
	}
	for _, v := range xflat {
		ss += v * v
	}
	rsqrt := float32(1 / math.Sqrt(float64(ss/float32(len(xflat))+eps)))
	mixes := make([]float32, v41MHCMixWidth)
	if observe != nil {
		observe("mhc-projection")
	}
	if transposed {
		for m := range mixes {
			mixes[m] = fdotStrided(wMix, xflat, m, v41MHCMixWidth) * rsqrt
		}
		return mixes, nil
	}
	for m := 0; m < v41MHCMixWidth; m++ {
		row := wMix[m*flatWidth : (m+1)*flatWidth]
		mixes[m] = fdot(row, xflat) * rsqrt
	}
	return mixes, nil
}

type v41DenseProjectionOutcome uint8

const (
	v41ProjectionDeclined v41DenseProjectionOutcome = iota
	v41ProjectionHandled
	v41ProjectionError
)

type v41DenseProjectionFunc func(layer int, leaf string, panel []float32, out, in, rows int) ([]float32, v41DenseProjectionOutcome, error)

type V41ProjectionOperationError struct {
	Layer int
	Leaf  string
	Stage string
	Cause error
}

func (e *V41ProjectionOperationError) Error() string {
	return fmt.Sprintf("model: selected V4.1 projection %s failed at layer %d: %v", e.Leaf, e.Layer, e.Cause)
}
func (e *V41ProjectionOperationError) Unwrap() error                     { return e.Cause }
func (e *V41ProjectionOperationError) SelectedProjectionOperation() bool { return true }

var errV41ProjectionResult = fmt.Errorf("%w: invalid selected V4.1 projection result", ErrV41ForwardStage)

func v41CompressorProjectionLeaf(leaf string) bool {
	return leaf == "attn.compressor.wkv.weight" || leaf == "attn.compressor.wgate.weight"
}

func v41ProjectionOperationErr(l int, leaf string, cause error) error {
	if cause == nil {
		cause = errV41ProjectionResult
	}
	stage := v41StageAttention
	if v41CompressorProjectionLeaf(leaf) {
		stage = v41StageCompress
	}
	if v41IndexerProjectionLeaf(leaf) {
		stage = v41StageIndexer
	}
	if l == -1 {
		stage = v41StageHead
	}
	if strings.HasPrefix(leaf, "ffn.") || leaf == "ffn_norm.weight" {
		stage = v41StageMoE
	}
	return &V41ProjectionOperationError{Layer: l, Leaf: leaf, Stage: string(stage), Cause: v41StageErr(stage, l, cause)}
}

type v41ProjectionRequest struct {
	layer                     int
	leaf, name                string
	stage                     v41ForwardStage
	head, indexer, compressor bool
	out, in, rows, outputN    int
}

func (m *Model) v41ProjectionRows(l int, leaf string, panel []float32, out, in, rows int, project v41DenseProjectionFunc) ([]float32, error) {
	req, err := m.v41AdmitProjectionRows(l, leaf, panel, out, in, rows)
	if err != nil {
		return nil, err
	}
	return m.v41ProjectionRowsAdmitted(req, panel, project)
}

func (m *Model) v41AdmitProjectionRows(l int, leaf string, panel []float32, out, in, rows int) (v41ProjectionRequest, error) {
	name := layerName(l, leaf)
	stage := v41StageAttention
	compressor := v41CompressorProjectionLeaf(leaf)
	indexer := v41IndexerProjectionLeaf(leaf)
	if indexer {
		stage = v41StageIndexer
	}
	if compressor {
		stage = v41StageCompress
	}
	head := l == -1 && leaf == m.headName()
	if head {
		name = leaf
		stage = v41StageHead
	}
	inputN, inputOK := checkedMulInt(rows, in)
	outputN, outputOK := checkedMulInt(rows, out)
	_, weightOK := checkedMulInt(out, in)
	if rows <= 0 || out <= 0 || in <= 0 || !inputOK || !outputOK || !weightOK || len(panel) != inputN {
		return v41ProjectionRequest{}, v41StageErr(stage, l, fmt.Errorf("%w: invalid projection dimensions for %s", ErrV41ForwardStage, name))
	}
	wr, wc, present := m.residentShape(name)
	if head {
		wr, wc, present = m.v41HeadWeightShape(name)
	}
	if !present || wr != out || wc != in {
		return v41ProjectionRequest{}, v41StageErr(stage, l, fmt.Errorf("%w: invalid resident projection shape for %s", ErrV41ForwardStage, name))
	}
	return v41ProjectionRequest{layer: l, leaf: leaf, name: name, stage: stage, head: head, indexer: indexer, compressor: compressor, out: out, in: in, rows: rows, outputN: outputN}, nil
}

func (m *Model) v41ProjectionRowsAdmitted(req v41ProjectionRequest, panel []float32, project v41DenseProjectionFunc) ([]float32, error) {
	l, leaf, out, in, rows, outputN := req.layer, req.leaf, req.out, req.in, req.rows, req.outputN
	if project != nil {
		y, outcome, cause := project(l, leaf, panel, out, in, rows)
		switch outcome {
		case v41ProjectionHandled:
			if cause != nil {
				return nil, v41ProjectionOperationErr(l, leaf, cause)
			}
			if len(y) != outputN {
				return nil, v41ProjectionOperationErr(l, leaf, errV41ProjectionResult)
			}
			return y, nil
		case v41ProjectionError:
			return nil, v41ProjectionOperationErr(l, leaf, cause)
		case v41ProjectionDeclined:
		default:
			return nil, v41ProjectionOperationErr(l, leaf, errV41ProjectionResult)
		}
	}
	return m.v41ProjectionHostRows(req, panel)
}

func (m *Model) v41ProjectionHostRows(req v41ProjectionRequest, panel []float32) ([]float32, error) {
	name := req.name
	head, indexer, compressor := req.head, req.indexer, req.compressor
	out, in, rows, outputN := req.out, req.in, req.rows, req.outputN
	opened := m.v41NowNanos()
	succeeded := 0
	defer func() {
		if head {
			m.v41NoteHeadProjection(0, 1, 0, succeeded, 0, 0, opened)
		} else if indexer {
			m.v41NoteIndexerProjection(0, 1, 0, succeeded, 0, 0, opened)
		} else if compressor {
			m.v41NoteCompressorProjection(0, 1, 0, succeeded, 0, 0, opened)
		} else {
			m.v41NoteDenseProjection(0, 1, 0, succeeded, 0, 0, opened)
		}
	}()
	var y []float32
	if head && m.v41PackedHead(name) != nil {
		var err error
		y, err = m.v41PackedHeadRows(name, panel, out, in, rows)
		if err != nil {
			return nil, v41StageErr(v41StageHead, -1, err)
		}
	} else if rows == 1 {
		y = m.residentMatRows(name, panel, out, in)
	} else if m.prism != nil && m.prism.weightWidth[name] != 0 {
		y = make([]float32, outputN)
		for row := 0; row < rows; row++ {
			copy(y[row*out:(row+1)*out], m.residentMatRows(name, panel[row*in:(row+1)*in], out, in))
		}
	} else {
		y = m.residentMatMulBatch(name, panel, out, in, rows)
	}
	succeeded = rows
	return y, nil
}

func (s *Session) v41DenseProjectionFunc() v41DenseProjectionFunc {
	return s.v41BindDenseProjection().ordinary
}

type v41DenseProjSpec struct {
	layer      int
	leaf       string
	name       string
	head       bool
	compressor bool
	indexer    bool
	guarded    bool
	out        int
	in         int
	rows       int
	dtype      compute.Dtype
	stage      func() compute.Tensor
}

func (s *Session) v41AdmitDenseProjection(l int, leaf string, panel []float32, out, in, rows int) (v41DenseProjSpec, v41DenseProjectionOutcome, error) {
	head := l == -1 && leaf == s.M.headName()
	compressor := v41CompressorProjectionLeaf(leaf)
	indexer := v41IndexerProjectionLeaf(leaf)
	guarded := compressor || indexer
	if !head {
		switch leaf {
		case "indexer.wq_b.weight", "indexer.wk.weight", "indexer.weights_proj.weight", "attn.compressor.wkv.weight", "attn.compressor.wgate.weight", "attn.wq_a.weight", "attn.wq_b.weight", "attn.wkv.weight", "ffn.gate.weight", "ffn.shared_experts.w1.weight", "ffn.shared_experts.w3.weight", "ffn.shared_experts.w2.weight":
		default:
			return v41DenseProjSpec{}, v41ProjectionDeclined, nil
		}
	}
	name := layerName(l, leaf)
	if head {
		name = leaf
		if err := s.v41ValidateDensePayload(name, panel, out, in, rows, true); err != nil {
			return v41DenseProjSpec{}, v41ProjectionError, s.v41HeadCloseFailure("payload", err)
		}
	} else if guarded {
		if err := s.v41ValidateDensePayload(name, panel, out, in, rows, false); err != nil {
			return v41DenseProjSpec{}, v41ProjectionError, s.v41DenseLeafCloseFailure(l, leaf, "payload", err)
		}
	}
	spec := v41DenseProjSpec{
		layer: l, leaf: leaf, name: name, head: head,
		compressor: compressor, indexer: indexer, guarded: guarded,
		out: out, in: in, rows: rows, dtype: compute.F32,
	}
	if head {
		dtype, supported := s.v41HeadProjectionDtype(name, out, in)
		if !supported {
			return v41DenseProjSpec{}, v41ProjectionDeclined, nil
		}
		spec.dtype = dtype
	} else {
		dtype, stage, ok := s.v41ResolveDenseWeightStage(name, in, guarded)
		if !ok {
			return v41DenseProjSpec{}, v41ProjectionDeclined, nil
		}
		spec.dtype, spec.stage = dtype, stage
	}
	if head || guarded {
		s.ensureOpenBackendSession()
		dtype := spec.dtype
		spec.stage = func() compute.Tensor { return s.v41HeadWeightHAL(name, dtype, out, in) }
	}
	return spec, v41ProjectionHandled, nil
}

func (s *Session) v41ValidateDensePayload(name string, panel []float32, out, in, rows int, isHead bool) error {
	n, ok := checkedMulInt(rows, in)
	_, wok := checkedMulInt(out, in)
	_, yok := checkedMulInt(rows, out)
	var wr, wc int
	var present bool
	if isHead {
		wr, wc, present = s.M.v41HeadWeightShape(name)
	} else {
		wr, wc, present = s.M.residentShape(name)
	}
	if rows <= 0 || out <= 0 || in <= 0 || !ok || !wok || !yok || len(panel) != n || !present || wr != out || wc != in {
		return errV41ProjectionResult
	}
	for _, v := range panel {
		if !finite32(v) {
			return errV41ProjectionResult
		}
	}
	return nil
}

func (s *Session) v41ResolveDenseWeightStage(name string, in int, guarded bool) (compute.Dtype, func() compute.Tensor, bool) {
	dtype := compute.F32
	var stage func() compute.Tensor
	switch {
	case s.M.has(name):
		stage = func() compute.Tensor { return s.weightHAL(name) }
	case s.M.q8w[name] != nil:
		dtype = compute.Q8_0
		if guarded && in%qBlk != 0 {
			return 0, nil, false
		}
		stage = func() compute.Tensor { return s.weightHALQ8(name, s.M.q8w[name]) }
	case s.M.q4kw[name] != nil:
		dtype = compute.Q4_K
		if guarded {
			q := s.M.q4kw[name]
			if in%qkK != 0 || q.nblk != in/qkK {
				return 0, nil, false
			}
		}
		stage = func() compute.Tensor { return s.weightHALQ4K(name, s.M.q4kw[name]) }
	case s.M.kqw[name] != nil:
		qt := s.M.kqw[name]
		desc, ok := LookupQuantDescriptor(qt.kind)
		if !ok || !desc.SupportsHAL() || (qt.kind == kindQ6K && !s.useHALKQuantWeight(qt)) {
			return 0, nil, false
		}
		dtype = desc.Dtype()
		if guarded && (desc.BlockWeights() <= 0 || desc.BlockBytes() <= 0 || in%desc.BlockWeights() != 0 || qt.nblk != in/desc.BlockWeights()) {
			return 0, nil, false
		}
		stage = func() compute.Tensor { return s.weightHALKQuant(name, qt) }
	default:
		return 0, nil, false
	}
	if !compute.BackendSupportsDeviceWeightDtype(s.Backend, dtype) || (dtype != compute.F32 && !s.Backend.Caps().UploadDtype) {
		return 0, nil, false
	}
	switch dtype {
	case compute.Q3_K:
		if native, ok := s.Backend.(interface{ SupportsQ3KMatMul() bool }); ok && !native.SupportsQ3KMatMul() {
			return 0, nil, false
		}
	case compute.Q5_K:
		if native, ok := s.Backend.(interface{ SupportsQ5KMatMul() bool }); ok && !native.SupportsQ5KMatMul() {
			return 0, nil, false
		}
	case compute.Q6_K:
		if native, ok := s.Backend.(interface{ SupportsQ6KMatMul() bool }); ok && !native.SupportsQ6KMatMul() {
			return 0, nil, false
		}
	}
	return dtype, stage, true
}

func (s *Session) v41CloseProjectionFailure(spec v41DenseProjSpec, opStage string, err error) error {
	if spec.guarded {
		return s.v41DenseLeafCloseFailure(spec.layer, spec.leaf, opStage, err)
	}
	if !spec.head {
		return err
	}
	return s.v41HeadCloseFailure(opStage, err)
}

func (s *Session) v41ConvertProjectionPanic(r any, spec v41DenseProjSpec, opStage string) ([]float32, v41DenseProjectionOutcome, error) {
	if payload, ok := r.(v41HeadPayloadError); ok {
		if !spec.guarded {
			opStage = "payload"
		}
		return nil, v41ProjectionError, s.v41CloseProjectionFailure(spec, opStage, payload.cause)
	}
	if err, ok := r.(error); ok {
		var closed *BackendForwardOperationError
		if errors.As(err, &closed) {
			panic(r)
		}
		var backend *compute.BackendError
		if errors.As(err, &backend) {
			return nil, v41ProjectionError, s.v41CloseProjectionFailure(spec, opStage, err)
		}
	}
	if spec.head || spec.guarded {
		if err, ok := compute.ConvertCUDAPanic(r, "", ""); ok {
			if original, ok := r.(error); ok {
				err = original
			}
			return nil, v41ProjectionError, s.v41CloseProjectionFailure(spec, opStage, err)
		}
		err, ok := r.(error)
		if !ok {
			err = fmt.Errorf("unclassified backend panic: %v", r)
		}
		s.v41CloseProjectionFailure(spec, opStage, err)
	}
	panic(r)
}

func (s *Session) v41RunDenseMatMul(fp4 *v41FP4Twins, spec v41DenseProjSpec, weight, x compute.Tensor, input []float32, parityTile compute.V41Q2KTokenPanelBackend, parityRows bool) (compute.Tensor, error) {
	var sharedHead v41SharedHeadProjector
	if spec.head && spec.rows > 1 {
		sharedHead = v41SharedHeadProjectorFor(s.Backend, spec.dtype, spec.out, spec.in, spec.rows)
	}
	switch {
	case spec.rows == 1:
		return s.Backend.MatMul(weight, x), nil
	case sharedHead != nil:
		return sharedHead.V41SharedHeadMatMul(weight, x, spec.rows), nil
	case parityTile != nil:
		return parityTile.V41Q2KTokenPanel(weight, x, spec.rows)
	case parityRows:
		return s.v41Q2KMatMulRows(weight, input, spec.rows, spec.in, spec.out), nil
	case fp4.v41FP4Handle(spec.name, spec.rows) != nil:
		fp4Y, fp4Err := fp4.v41FP4DenseGEMM(spec.name, x, spec.rows)
		if errors.Is(fp4Err, compute.ErrNVFP4GEMMUnsupported) || errors.Is(fp4Err, compute.ErrV41FP4Unavailable) {
			v41FP4NoteFallback(fp4Err)
			return s.Backend.BatchedMatMul(weight, x, spec.rows), nil
		}
		if fp4Err != nil {
			return compute.Tensor{}, fp4Err
		}
		return fp4Y, nil
	default:
		return s.Backend.BatchedMatMul(weight, x, spec.rows), nil
	}
}

func (s *Session) v41FinishDenseReadback(spec v41DenseProjSpec, y compute.Tensor, loan *v41ProjectionLoan, continuation *v41ProjectionContinuation, opStage *string, opened *int64, successfulRows *int) ([]float32, int64, error) {
	*opStage = "readback"
	var values []float32
	if continuation != nil && continuation.indexQuery && continuation.selected {
		values = continuation.raw
	} else {
		values = s.Backend.Read(y)
	}
	readback := int64(len(values)) * 4
	want, ok := checkedMulInt(spec.rows, spec.out)
	if !ok || len(values) != want {
		return nil, readback, errV41ProjectionResult
	}
	return values, readback, nil
}

func (s *Session) v41FinishDenseContinuation(spec v41DenseProjSpec, values []float32, y compute.Tensor, loan *v41ProjectionLoan, continuation *v41ProjectionContinuation, opened *int64, successfulRows *int) error {
	if continuation != nil && continuation.indexQuery && continuation.selected {
		continuation.rawValidated = true
	}
	if continuation != nil && continuation.headScale {
		if !spec.head || spec.rows != 1 || s.M.lora != nil || s.M.prism != nil || y.Dtype != compute.F32 || y.Layout != compute.RowMajor || y.Quant != nil || len(y.Shape) != 1 || y.Shape[0] != spec.out {
			return errV41ProjectionResult
		}
		continuation.raw, continuation.rawValidated = values, true
		*successfulRows = spec.rows
		func() {
			paused := time.Now()
			defer func() {
				if *opened != 0 {
					*opened += time.Since(paused).Nanoseconds()
				}
			}()
			continuation.invoke(y, loan)
		}()
	}
	return nil
}

func (s *Session) v41DenseLeafCloseFailure(layer int, leaf, stage string, cause error) error {
	if !v41IndexerProjectionLeaf(leaf) {
		return s.v41CompressorCloseFailure(layer, stage, cause)
	}
	closed := &BackendForwardOperationError{Backend: s.Backend.Name(), Forward: ForwardPathKind("deepseek41"), Path: "v41-indexer-projection", Layer: layer, Stage: stage, Cause: cause}
	s.halFailure = closed
	s.closeBackendOwned()
	return closed
}

func (s *Session) v41CompressorCloseFailure(layer int, stage string, cause error) error {
	closed := &BackendForwardOperationError{Backend: s.Backend.Name(), Forward: ForwardPathKind("deepseek41"), Path: "v41-compressor-projection", Layer: layer, Stage: stage, Cause: cause}
	s.halFailure = closed
	s.closeBackendOwned()
	return closed
}
