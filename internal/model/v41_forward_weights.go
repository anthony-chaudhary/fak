package model

import (
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type v41ProjScratch struct {
	activationTrace      *v41ActivationTraceState
	woA                  []float32
	woB                  []float32
	expertGateUp         v41ExpertGateUpFunc
	expertDown           v41ExpertDownFunc
	routedExpert         v41RoutedExpertFunc
	routedLayer          v41RoutedLayerFunc
	exactRoutedLayer     v41ExactRoutedLayerFunc
	cpuMiss              *v41CPUMissArm
	projectionRoute      *v41ProjectionRouteBinding
	groupedOutput        v41GroupedOutputRoute
	mhcProjection        v41MHCProjectionFunc
	mhcFFNProjection     v41MHCProjectionFunc
	mhcCarry             *v41MHCCarry
	attentionInputPanel  *v41AttentionInputPanel
	attentionNormBinding *v41AttentionNormBinding
	queryNorm            *v41QueryNormBinding
	queryPrefix          v41QueryPrefixFunc
	kvNorm               *v41KVNormBinding
	ffnNorm              *v41FFNNormBinding
	compressorNorm       v41CompressorNormFunc
	indexKeyNorm         v41IndexKeyNormFunc
	indexerScoreBinding  *v41IndexerScoreBinding
	indexScoreHealth     v41IndexerScoreHealthFunc
	sharedActivation     v41SharedActivationFunc
	tailRoPE             v41TailRoPEFunc

	sharedAttentionBinding *v41SharedAttentionBinding

	routedSumBinding *v41RoutedSumBinding
	sharedAdd        v41SharedAddFunc
	gatherOps        *v41DeviceGatherOps

	exp1 []float32
	exp3 []float32
	exp2 []float32

	mhc []float32

	layerExperts    map[string][]float32
	layerExpertFIFO []string

	expertLayerCacheBytes int64
	layerExpertBytes      int64
}

const V41ExpertLayerCacheDefaultBytes int64 = 810 << 20

const v41ExpertLayerCacheDefaultBytes int64 = V41ExpertLayerCacheDefaultBytes

func (m *Model) v41LayerExpertCacheBudget() int64 {
	if m == nil || m.expertCheckpoint == nil {
		return 0
	}
	return v41ExpertLayerCacheDefaultBytes
}

func (m *Model) V41TransientResidentBytes() int64 {
	if m == nil {
		return 0
	}
	return m.Cfg.V41TransientResidentBytes(m.v41LayerExpertCacheBudget())
}

func (c Config) V41TransientResidentBytes(cacheBudget int64) int64 {
	H := c.HiddenSize
	I := c.MoEIntermediateSize
	if H <= 0 || I <= 0 {
		return 0
	}
	if !c.IsDeepSeekV41() {
		return 0
	}
	const maxInt64 = int64(^uint64(0) >> 1)

	woA := v41SatMul(maxInt64, int64(c.OLoraRank), int64(c.NumHeads), int64(c.HeadDim))
	oDim := v41SatMul(maxInt64, int64(c.OLoraRank), int64(c.OGroups))
	woB := v41SatMul(maxInt64, int64(H), oDim)
	expW13 := v41SatMul(maxInt64, 2, int64(I), int64(H))
	expW2 := v41SatMul(maxInt64, int64(H), int64(I))
	mhc := v41SatMul(maxInt64, int64(v41MHCMixWidth), 4, int64(H))

	elems := v41SatAdd(maxInt64, woA, woB, expW13, expW2, mhc)
	total := v41SatMul(maxInt64, elems, 4) // f32 bytes
	if cacheBudget > 0 {
		total = v41SatAdd(maxInt64, total, cacheBudget)
	}
	return total
}

func (m *Model) v41ProjF32Into(l int, leaf string, dst []float32) ([]float32, error) {
	name := layerName(l, leaf)
	grow := func(n int) []float32 {
		if cap(dst) < n {
			return make([]float32, n)
		}
		return dst[:n]
	}
	if m.has(name) {
		view := m.tensor(name)
		return append(grow(len(view))[:0], view...), nil
	}
	if qt := m.kqw[name]; qt != nil {
		qt.ensureRawCPU("V4.1 grouped output projection read")
		bb := qt.kind.blockBytes()
		rowBytes := qt.rowBytes()
		w := grow(qt.out * qt.in)
		for b := 0; b < qt.out; b++ {
			row := qt.raw[b*rowBytes : (b+1)*rowBytes]
			for j := 0; j < qt.nblk; j++ {
				kQuantDequantSuperBlock(w[b*qt.in+j*qt.kind.blockWeights():b*qt.in+(j+1)*qt.kind.blockWeights()], row[j*bb:(j+1)*bb], qt.kind)
			}
		}
		return w, nil
	}
	if qt := m.q2w[name]; qt != nil {
		src := dequantQ2Tensor(qt)
		return append(grow(len(src))[:0], src...), nil
	}
	if qt := m.q8w[name]; qt != nil {
		src := dequantQ8Tensor(qt)
		return append(grow(len(src))[:0], src...), nil
	}
	if qt := m.q4kw[name]; qt != nil {
		raw, err := qt.materializeRaw()
		if err != nil {
			return nil, v41StageErr(v41StageAttention, l,
				fmt.Errorf("%w: missing tensor %s", ErrV41ForwardStage, name))
		}
		rowBytes := qt.nblk * q4kBlockBytes
		w := grow(qt.out * qt.in)
		for o := 0; o < qt.out; o++ {
			row := raw[o*rowBytes : (o+1)*rowBytes]
			for j := 0; j < qt.nblk; j++ {
				q4kDequantSuperBlock(w[o*qt.in+j*qkK:], row[j*q4kBlockBytes:(j+1)*q4kBlockBytes])
			}
		}
		return w, nil
	}
	if qt := m.q4w[name]; qt != nil {
		w := grow(qt.out * qt.in)
		for o := 0; o < qt.out; o++ {
			for b := 0; b < qt.nblk; b++ {
				dequantQ4Block(w[o*qt.in+b*qBlk4:], qt.d[o*qt.nblk+b], qt.q[o*qt.nblk*(qBlk4/2)+b*(qBlk4/2):])
			}
		}
		return w, nil
	}
	if qt := m.gptqw[name]; qt != nil {
		w := grow(qt.out * qt.in)
		for o := 0; o < qt.out; o++ {
			gptqDequantRow(w[o*qt.in:], qt, o)
		}
		return w, nil
	}
	return nil, v41StageErr(v41StageAttention, l,
		fmt.Errorf("%w: missing tensor %s", ErrV41ForwardStage, name))
}

func (m *Model) v41MHCWeightLayout(l int) (flat, transposed, ok bool) {
	return m.v41MHCWeightLayoutNamed(l, "mhc.mixes.weight")
}

func (m *Model) v41MHCWeightLayoutNamed(l int, leaf string) (flat, transposed, ok bool) {
	if !v41MHCMixLeaf(leaf) {
		return false, false, false
	}
	out, in, present := m.residentShape(m.v41MHCName(l, leaf))
	if !present {
		return false, false, false
	}
	switch {
	case out == v41MHCMixWidth && in == 4*m.Cfg.HiddenSize:
		return true, false, true // logical [24, 4H]
	case out == 4*m.Cfg.HiddenSize && in == v41MHCMixWidth:
		return true, true, true // stored artifact transpose [4H, 24]
	case out == v41MHCMixWidth && in == m.Cfg.HiddenSize:
		return false, false, true // reduced legacy [24, H]
	default:
		return false, false, false
	}
}

func (m *Model) v41MHCMixF32(l int) ([]float32, error) {
	name := layerName(l, "mhc.mixes.weight")
	if w, ok := m.residentF32Mat(name); ok {
		return w, nil
	}
	return nil, v41StageErr(v41StageMHC, l,
		fmt.Errorf("%w: missing tensor %s", ErrV41ForwardStage, name))
}

func (m *Model) v41MHCMixF32Into(l int, dst []float32) ([]float32, error) {
	return m.v41MHCMixF32IntoNamed(l, "mhc.mixes.weight", dst)
}

func (m *Model) v41MHCMixF32IntoNamed(l int, leaf string, dst []float32) ([]float32, error) {
	if !v41MHCMixLeaf(leaf) {
		return nil, v41StageErr(v41StageMHC, l, errV41ProjectionResult)
	}
	name := layerName(l, leaf)
	if w, ok := m.residentF32Mat(name); ok {
		return append(dst[:0], w...), nil
	}
	return nil, v41StageErr(v41StageMHC, l,
		fmt.Errorf("%w: missing tensor %s", ErrV41ForwardStage, name))
}

func (m *Model) residentF32Mat(name string) ([]float32, bool) {
	if m.has(name) {
		return m.tensor(name), true
	}
	if qt := m.kqw[name]; qt != nil {
		qt.ensureRawCPU("mHC mix read")
		bb := qt.kind.blockBytes()
		rowBytes := qt.rowBytes()
		w := make([]float32, qt.out*qt.in)
		for b := 0; b < qt.out; b++ {
			row := qt.raw[b*rowBytes : (b+1)*rowBytes]
			for j := 0; j < qt.nblk; j++ {
				kQuantDequantSuperBlock(w[b*qt.in+j*qt.kind.blockWeights():b*qt.in+(j+1)*qt.kind.blockWeights()], row[j*bb:(j+1)*bb], qt.kind)
			}
		}
		return w, true
	}
	if qt := m.q2w[name]; qt != nil {
		return dequantQ2Tensor(qt), true
	}
	if qt := m.q8w[name]; qt != nil {
		return dequantQ8Tensor(qt), true
	}
	if qt := m.q4kw[name]; qt != nil {
		raw, err := qt.materializeRaw()
		if err != nil {
			return nil, false
		}
		rowBytes := qt.nblk * q4kBlockBytes
		w := make([]float32, qt.out*qt.in)
		for o := 0; o < qt.out; o++ {
			row := raw[o*rowBytes : (o+1)*rowBytes]
			for j := 0; j < qt.nblk; j++ {
				q4kDequantSuperBlock(w[o*qt.in+j*qkK:], row[j*q4kBlockBytes:(j+1)*q4kBlockBytes])
			}
		}
		return w, true
	}
	if qt := m.q4w[name]; qt != nil {
		w := make([]float32, qt.out*qt.in)
		for o := 0; o < qt.out; o++ {
			for b := 0; b < qt.nblk; b++ {
				dequantQ4Block(w[o*qt.in+b*qBlk4:], qt.d[o*qt.nblk+b], qt.q[o*qt.nblk*(qBlk4/2)+b*(qBlk4/2):])
			}
		}
		return w, true
	}
	if qt := m.gptqw[name]; qt != nil {
		w := make([]float32, qt.out*qt.in)
		for o := 0; o < qt.out; o++ {
			gptqDequantRow(w[o*qt.in:], qt, o)
		}
		return w, true
	}
	return nil, false
}

func (m *Model) v41ProjF32(l int, leaf string) ([]float32, error) {
	name := layerName(l, leaf)
	w, ok := m.residentF32Mat(name)
	if !ok {
		return nil, v41StageErr(v41StageAttention, l,
			fmt.Errorf("%w: missing tensor %s", ErrV41ForwardStage, name))
	}
	return w, nil
}

func (m *Model) v41ProjMatRows(l int, leaf string, x []float32, out, in int) ([]float32, error) {
	return m.v41ProjMatRowsWithProjection(l, leaf, x, out, in, nil)
}

func (m *Model) v41ProjMatRowsWithProjection(l int, leaf string, x []float32, out, in int, project v41DenseProjectionFunc) ([]float32, error) {
	return m.v41ProjectionRows(l, leaf, x, out, in, 1, project)
}

func (m *Model) hasResidentWeight(name string) bool {
	if m.has(name) {
		return true
	}
	if m.kqw != nil {
		if _, ok := m.kqw[name]; ok {
			return true
		}
	}
	if m.q2w != nil {
		if _, ok := m.q2w[name]; ok {
			return true
		}
	}
	if m.q8w != nil {
		if _, ok := m.q8w[name]; ok {
			return true
		}
	}
	if m.q4kw != nil {
		if _, ok := m.q4kw[name]; ok {
			return true
		}
	}
	if m.q4w != nil {
		if _, ok := m.q4w[name]; ok {
			return true
		}
	}
	if m.gptqw != nil {
		if _, ok := m.gptqw[name]; ok {
			return true
		}
	}
	return false
}

func (s *Session) v41BindDenseProjection() v41BoundDenseProjection {
	if s == nil || s.M == nil || s.Backend == nil || !s.Backend.Caps().DeviceMemory {
		return v41BoundDenseProjection{}
	}
	fp4, fp4SetupErr := s.M.v41FP4EnsureTwins(s.Backend)
	core := func(l int, leaf string, panel []float32, out, in, rows int, continuation *v41ProjectionContinuation) (result []float32, outcome v41DenseProjectionOutcome, cause error) {
		if fp4SetupErr != nil {
			return nil, v41ProjectionError, fp4SetupErr
		}
		if y, outcome, err := s.v41PackedWKVProjection(l, leaf, panel, out, in, rows, continuation); outcome != v41ProjectionDeclined {
			return y, outcome, err
		}
		spec, admitOutcome, admitErr := s.v41AdmitDenseProjection(l, leaf, panel, out, in, rows)
		if admitOutcome != v41ProjectionHandled {
			return nil, admitOutcome, admitErr
		}
		if continuation != nil && (continuation.valid == nil || !continuation.valid()) {
			return nil, v41ProjectionError, errV41RouterProjectionScope
		}
		opened := s.M.v41NowNanos()
		successfulRows := 0
		var uploaded, readback int64
		defer func() {
			switch {
			case spec.head:
				s.M.v41NoteHeadProjection(1, 0, successfulRows, 0, uploaded, readback, opened)
			case spec.indexer:
				s.M.v41NoteIndexerProjection(1, 0, successfulRows, 0, uploaded, readback, opened)
			case spec.compressor:
				s.M.v41NoteCompressorProjection(1, 0, successfulRows, 0, uploaded, readback, opened)
			default:
				s.M.v41NoteDenseProjection(1, 0, successfulRows, 0, uploaded, readback, opened)
			}
		}()
		opStage := "weight upload"
		var recovered any
		complete := false
		func() {
			defer func() { recovered = recover() }()
			result, outcome, cause = func() ([]float32, v41DenseProjectionOutcome, error) {
				afterReadback := func(values []float32, y compute.Tensor, loan *v41ProjectionLoan) error {
					head, guarded, name := spec.head, spec.guarded, spec.name
					if head || guarded {
						for _, v := range values {
							if !finite32(v) {
								return errV41ProjectionResult
							}
						}
					}
					opStage = "lora"
					if s.M.lora != nil {
						applied := false
						for row := 0; row < rows; row++ {
							if s.M.loraApply(name, panel[row*in:(row+1)*in], values[row*out:(row+1)*out]) {
								applied = true
							}
						}
						if applied && (head || guarded) {
							for _, v := range values {
								if !finite32(v) {
									return errV41ProjectionResult
								}
							}
						}
					}
					return s.v41FinishDenseContinuation(spec, values, y, loan, continuation, &opened, &successfulRows)
				}
				values, err := s.v41ExecuteDenseProjection(fp4, spec, leaf, panel, out, in, rows, continuation, &opStage, &opened, &successfulRows, &uploaded, &readback, afterReadback)
				if err != nil {
					return nil, v41ProjectionError, s.v41CloseProjectionFailure(spec, opStage, err)
				}
				if continuation == nil || (continuation.completed && !continuation.headScale) || (continuation.headScale && continuation.rawValidated && !continuation.cleanup.present) || (continuation.indexQuery && continuation.cause == nil && !continuation.panicPresent && !continuation.cleanup.present) {
					successfulRows = rows
				}
				return values, v41ProjectionHandled, nil
			}()
			complete = true
		}()
		if !complete {
			return s.v41ConvertProjectionPanic(recovered, spec, opStage)
		}
		return
	}
	ordinary := func(l int, leaf string, panel []float32, out, in, rows int) ([]float32, v41DenseProjectionOutcome, error) {
		return core(l, leaf, panel, out, in, rows, nil)
	}
	return v41BoundDenseProjection{ordinary: ordinary, core: core, owner: s, model: s.M, backend: s.Backend}
}

func (s *Session) v41ExecuteDenseProjection(
	fp4 *v41FP4Twins,
	spec v41DenseProjSpec,
	leaf string,
	panel []float32,
	out, in, rows int,
	continuation *v41ProjectionContinuation,
	opStage *string,
	opened *int64,
	successfulRows *int,
	uploaded, readback *int64,
	afterReadback func(values []float32, y compute.Tensor, loan *v41ProjectionLoan) error,
) (values []float32, err error) {
	bodyReturned := false
	var owned []compute.Tensor
	var loan *v41ProjectionLoan
	if continuation != nil {
		loan = &v41ProjectionLoan{backend: s.Backend}
		defer func() {
			if continuation.indexQuery || continuation.headScale {
				continuation.projectionCause = err
				if continuation.headScale {
					defer func() {
						if continuation.cleanup.present {
							*successfulRows = 0
						}
					}()
				}
				loan.releaseIndexCleanup(&continuation.cleanup)
				return
			}
			if !bodyReturned || continuation.panicPresent {
				defer func() { _ = recover() }()
				loan.release()
				return
			}
			primary := recover()
			cleanup := loan.release()
			if primary != nil {
				panic(primary)
			}
			if err == nil && continuation.cause == nil && continuation.panicValue == nil && cleanup != nil {
				panic(cleanup)
			}
		}()
	}
	values, err = func() (values []float32, err error) {
		if spec.head {
			defer v41ReleaseHeadTensors(s.Backend, &owned, &err)
		}
		weight := spec.stage()
		if loan != nil {
			loan.protected = weight.Buf()
		}
		if spec.guarded && spec.dtype == compute.Q4_K {
			q := s.M.q4kw[spec.name]
			if q4kHostCopyReleasable(s, spec.name, q, weight.Ready()) {
				q.raw = nil
			}
		}
		input := panel
		if s.M.prism != nil && s.M.prism.weightWidth[spec.name] != 0 {
			input = make([]float32, len(panel))
			for row := 0; row < rows; row++ {
				copy(input[row*in:(row+1)*in], s.M.prismProjectInput(spec.name, panel[row*in:(row+1)*in]))
			}
		}
		if spec.head || spec.guarded {
			for _, v := range input {
				if !finite32(v) {
					*opStage = "payload"
					return nil, errV41ProjectionResult
				}
			}
		}
		var parityTile compute.V41Q2KTokenPanelBackend
		parityRows := false
		if !spec.head && continuation == nil {
			parityTile, parityRows = v41Q2KTokenParityRoute(s.Backend, weight, leaf, rows)
		}
		shape := []int{in}
		if parityTile != nil {
			shape = []int{rows * in}
		} else if rows > 1 {
			shape = []int{rows, in}
		}
		*opStage = "activation upload"
		var x compute.Tensor
		switch {
		case loan == nil && !spec.head && rows == 1 && parityTile == nil:
			var release func()
			x, release = s.v41UploadActivation(shape, input, "V4.1 dense projection activation")
			defer release()
		case loan != nil:
			x = s.uploadHostF32(shape, input, compute.MemoryActivation, "V4.1 dense projection activation")
			if !loan.own(x) {
				return nil, errV41ProjectionResult
			}
		case spec.head:
			x = s.uploadHostF32(shape, input, compute.MemoryActivation, "V4.1 dense projection activation")
			owned = append(owned, x)
		default:
			x = s.uploadHostF32(shape, input, compute.MemoryActivation, "V4.1 dense projection activation")
			defer s.Backend.Free(x)
		}
		*uploaded = int64(len(input)) * 4
		*opStage = "matmul"
		y, matErr := s.v41RunDenseMatMul(fp4, spec, weight, x, input, parityTile, parityRows)
		if matErr != nil {
			return nil, matErr
		}
		if loan != nil {
			if !loan.own(y) {
				return nil, errV41ProjectionResult
			}
		} else if spec.head {
			owned = append(owned, y)
		} else {
			defer s.Backend.Free(y)
		}
		if continuation != nil && !continuation.headScale {
			allowedLeaf := leaf == "ffn.gate.weight" && !continuation.indexQuery || leaf == "indexer.wq_b.weight" && continuation.indexQuery && out == 8192 && s.M.lora == nil && s.M.prism == nil
			if rows != 1 || !allowedLeaf || y.Dtype != compute.F32 || y.Layout != compute.RowMajor || y.Quant != nil || len(y.Shape) != 1 || y.Shape[0] != out {
				return nil, errV41ProjectionResult
			}
			continuation.invoke(y, loan)
			if !continuation.indexQuery || continuation.panicPresent || continuation.cause != nil {
				return nil, nil
			}
		}
		values, *readback, err = s.v41FinishDenseReadback(spec, y, loan, continuation, opStage, opened, successfulRows)
		if err != nil {
			return nil, err
		}
		if err := afterReadback(values, y, loan); err != nil {
			return nil, err
		}
		return values, nil
	}()
	bodyReturned = true
	return
}
