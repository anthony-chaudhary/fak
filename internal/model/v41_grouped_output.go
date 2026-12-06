package model

import (
	"encoding/binary"
	"errors"
	"fmt"
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/mathx"
)

type v41GroupedOutputFunc func(layer int, o []float32, heads, headDim, groups, rank, dim int) ([]float32, v41DenseProjectionOutcome, error)

type v41GroupedOutputRoute any

type v41GroupedOutputBinding struct {
	ordinary v41GroupedOutputFunc
	owner    *Session
	model    *Model
	backend  compute.Backend
}

func v41GroupedOutputCallback(route v41GroupedOutputRoute) v41GroupedOutputFunc {
	switch value := route.(type) {
	case nil:
		return nil
	case v41GroupedOutputFunc:
		return value
	case func(int, []float32, int, int, int, int, int) ([]float32, v41DenseProjectionOutcome, error):
		return value
	case *v41GroupedOutputBinding:
		if value == nil {
			return nil
		}
		return value.ordinary
	default:
		return v41InvalidGroupedOutputRoute
	}
}
func v41InvalidGroupedOutputRoute(int, []float32, int, int, int, int, int) ([]float32, v41DenseProjectionOutcome, error) {
	return nil, v41ProjectionError, errV41ProjectionResult
}
func (s *Session) v41BindGroupedOutput() v41GroupedOutputRoute {
	ordinary := s.v41GroupedOutputFunc()
	if ordinary == nil {
		return nil
	}
	return &v41GroupedOutputBinding{ordinary: ordinary, owner: s, model: s.M, backend: s.Backend}
}
func (b *v41GroupedOutputBinding) canonical(s *Session) bool {
	return b != nil && b.ordinary != nil && s != nil && b.owner == s && b.model == s.M &&
		backendHasComparableIdentity(s.Backend) && b.backend == s.Backend && !s.halClosed && s.halFailure == nil
}

func (m *Model) v41GroupedOutputProjector(l, heads, headDim, groups, rank, dim int, scratch *v41ProjScratch) func([]float32) ([]float32, error) {
	var woA, woB []float32
	loaded := false
	full, geometryErr := v41ForwardGeometry(m.Cfg)
	publish := scratch.gatherOps.bf16PublishFunc()
	return func(o []float32) ([]float32, error) {
		if geometryErr != nil {
			return nil, geometryErr
		}
		if full {
			total, ok := checkedMulInt(heads, headDim)
			if !ok || len(o) != total {
				return nil, v41ProjectionOperationErr(l, "attn.wo_a.weight", errV41ProjectionResult)
			}
			var err error
			o, err = v41LatentNormBF16Publish(l, "attn.wo_a.weight", "input", o, publish)
			if err != nil {
				return nil, err
			}
		}
		if grouped := v41GroupedOutputCallback(scratch.groupedOutput); grouped != nil {
			callbackInput := o
			if full {
				callbackInput = append([]float32(nil), o...)
			}
			y, outcome, err := grouped(l, callbackInput, heads, headDim, groups, rank, dim)
			switch outcome {
			case v41ProjectionHandled:
				if err != nil || len(y) != dim {
					return nil, v41ProjectionOperationErr(l, "attn.wo_b.weight", err)
				}
				if full {
					return v41LatentNormBF16Publish(l, "attn.wo_b.weight", "projection", y, publish)
				}
				return y, nil
			case v41ProjectionError:
				return nil, v41ProjectionOperationErr(l, "attn.wo_b.weight", err)
			case v41ProjectionDeclined:
			default:
				return nil, v41ProjectionOperationErr(l, "attn.wo_b.weight", errV41ProjectionResult)
			}
		}
		opened := m.v41NowNanos()
		completed := 0
		var hostBytes int64
		defer func() { m.v41NoteGroupedOutput(0, 1, 0, completed, 0, 0, 0, hostBytes, opened) }()
		if !loaded {
			var err error
			woA, err = m.v41ProjF32Into(l, "attn.wo_a.weight", scratch.woA)
			hostBytes += int64(len(woA)) * 4
			if err != nil {
				return nil, err
			}
			scratch.woA = woA
			woB, err = m.v41ProjF32Into(l, "attn.wo_b.weight", scratch.woB)
			hostBytes += int64(len(woB)) * 4
			if err != nil {
				return nil, err
			}
			scratch.woB = woB
			loaded = true
		}
		var y []float32
		var err error
		if full {
			y, err = v41FullGroupedOutput(l, o, woA, woB, heads, headDim, groups, rank, dim)
		} else {
			y, err = V41GroupedOutputProjection(o, woA, woB, 1, 1, heads, headDim, groups, rank, dim)
		}
		if err != nil {
			return nil, v41StageErr(v41StageAttention, l, err)
		}
		completed = 1
		return y, nil
	}
}

type v41GroupedWeight struct {
	dtype compute.Dtype
	elems int
	host  func(offset, out, in int) (compute.Tensor, error)
}

func (s *Session) v41GroupedWeight(name string, logicalIn int) (v41GroupedWeight, bool, error) {
	m := s.M
	out, in, present := m.residentShape(name)
	elems, ok := checkedMulInt(out, in)
	if !present || !ok || out <= 0 || in <= 0 || logicalIn <= 0 {
		return v41GroupedWeight{}, false, nil
	}
	w := v41GroupedWeight{elems: elems}
	validated := false
	switch {
	case m.has(name):
		w.dtype = compute.F32
		w.host = func(offset, out, in int) (compute.Tensor, error) {
			values := m.tensor(name)
			if len(values) != elems {
				return compute.Tensor{}, errV41ProjectionResult
			}
			if !validated {
				for _, v := range values {
					if !finite32(v) {
						return compute.Tensor{}, errV41ProjectionResult
					}
				}
				validated = true
			}
			n, valid := checkedMulInt(out, in)
			if !valid || offset < 0 || n > len(values)-offset {
				return compute.Tensor{}, errV41ProjectionResult
			}
			return compute.NewF32(compute.Default(), []int{out, in}, values[offset:offset+n]), nil
		}
	case m.q8w[name] != nil:
		q := m.q8w[name]
		if in%qBlk != 0 || logicalIn%qBlk != 0 {
			return w, false, nil
		}
		w.dtype = compute.Q8_0
		w.host = func(offset, out, in int) (compute.Tensor, error) {
			if q.nblk != q.in/qBlk || len(q.q) != elems || len(q.d) != elems/qBlk {
				return compute.Tensor{}, errV41ProjectionResult
			}
			if !validated {
				for i, code := range q.q {
					if !finite32(float32(code) * q.d[i/qBlk]) {
						return compute.Tensor{}, errV41ProjectionResult
					}
				}
				validated = true
			}
			n, valid := checkedMulInt(out, in)
			if !valid || offset%qBlk != 0 || n%qBlk != 0 || offset < 0 || n > len(q.q)-offset {
				return compute.Tensor{}, errV41ProjectionResult
			}
			return compute.NewQ8(compute.Default(), []int{out, in}, q.q[offset:offset+n], q.d[offset/qBlk:(offset+n)/qBlk], qBlk), nil
		}
	case m.q4kw[name] != nil:
		q := m.q4kw[name]
		if in%qkK != 0 || logicalIn%qkK != 0 || q.nblk != in/qkK {
			return w, false, nil
		}
		expected, valid := checkedMulInt(elems/qkK, q4kBlockBytes)
		if !valid {
			return w, false, nil
		}
		w.dtype = compute.Q4_K
		var raw []byte
		w.host = func(offset, out, in int) (compute.Tensor, error) {
			if raw == nil {
				var err error
				raw, err = q.materializeRaw()
				if err != nil {
					return compute.Tensor{}, err
				}
			}
			if len(raw) != expected {
				return compute.Tensor{}, errV41ProjectionResult
			}
			if !validated {
				if err := v41GroupedPackedFinite(raw, q4kBlockBytes, compute.Q4_K, kindQ5K); err != nil {
					return compute.Tensor{}, err
				}
				validated = true
			}
			n, valid := checkedMulInt(out, in)
			if !valid || offset%qkK != 0 || n%qkK != 0 || offset < 0 || n > elems-offset {
				return compute.Tensor{}, errV41ProjectionResult
			}
			lo := offset / qkK * q4kBlockBytes
			hi := (offset + n) / qkK * q4kBlockBytes
			return compute.NewQ4K(compute.Default(), []int{out, in}, raw[lo:hi]), nil
		}
	case m.kqw[name] != nil:
		q := m.kqw[name]
		d, present := LookupQuantDescriptor(q.kind)
		if !present || !d.SupportsHAL() || d.BlockWeights() <= 0 || d.BlockBytes() <= 0 || in%d.BlockWeights() != 0 || logicalIn%d.BlockWeights() != 0 || q.nblk != in/d.BlockWeights() {
			return w, false, nil
		}
		expected, valid := checkedMulInt(elems/d.BlockWeights(), d.BlockBytes())
		if !valid {
			return w, false, nil
		}
		w.dtype = d.Dtype()
		var raw []byte
		w.host = func(offset, out, in int) (compute.Tensor, error) {
			if raw == nil {
				var err error
				raw, err = q.materializeRaw()
				if err != nil {
					return compute.Tensor{}, err
				}
			}
			if len(raw) != expected {
				return compute.Tensor{}, errV41ProjectionResult
			}
			if !validated {
				if err := v41GroupedPackedFinite(raw, d.BlockBytes(), d.Dtype(), q.kind); err != nil {
					return compute.Tensor{}, err
				}
				validated = true
			}
			n, valid := checkedMulInt(out, in)
			if !valid || offset%d.BlockWeights() != 0 || n%d.BlockWeights() != 0 || offset < 0 || n > elems-offset {
				return compute.Tensor{}, errV41ProjectionResult
			}
			lo := offset / d.BlockWeights() * d.BlockBytes()
			hi := (offset + n) / d.BlockWeights() * d.BlockBytes()
			return d.NewHostTensor(out, in, raw[lo:hi]), nil
		}
	default:
		return w, false, nil
	}
	if !compute.BackendSupportsDeviceWeightDtype(s.Backend, w.dtype) || (w.dtype != compute.F32 && !s.Backend.Caps().UploadDtype) {
		return w, false, nil
	}
	switch w.dtype {
	case compute.Q3_K:
		if b, ok := s.Backend.(interface{ SupportsQ3KMatMul() bool }); ok && !b.SupportsQ3KMatMul() {
			return w, false, nil
		}
	case compute.Q5_K:
		if b, ok := s.Backend.(interface{ SupportsQ5KMatMul() bool }); ok && !b.SupportsQ5KMatMul() {
			return w, false, nil
		}
	case compute.Q6_K:
		if b, ok := s.Backend.(interface{ SupportsQ6KMatMul() bool }); ok && !b.SupportsQ6KMatMul() {
			return w, false, nil
		}
	}
	return w, true, nil
}

func v41GroupedPackedFinite(raw []byte, blockBytes int, dtype compute.Dtype, kind kQuantKind) error {
	if blockBytes <= 0 || len(raw)%blockBytes != 0 {
		return errV41ProjectionResult
	}
	var scaleOffsets []int
	switch dtype {
	case compute.Q2_K:
		scaleOffsets = []int{blockBytes - 4, blockBytes - 2}
	case compute.Q3_K, compute.Q6_K:
		scaleOffsets = []int{blockBytes - 2}
	case compute.Q4_K, compute.Q5_K:
		scaleOffsets = []int{0, 2}
	}
	if scaleOffsets != nil {
		for _, off := range scaleOffsets {
			if off < 0 || off > blockBytes-2 {
				return errV41ProjectionResult
			}
		}
		for base := 0; base < len(raw); base += blockBytes {
			for _, off := range scaleOffsets {
				if binary.LittleEndian.Uint16(raw[base+off:])&0x7c00 == 0x7c00 {
					return errV41ProjectionResult
				}
			}
		}
		return nil
	}
	scratch := make([]float32, kind.blockWeights())
	for base := 0; base < len(raw); base += blockBytes {
		kQuantDequantSuperBlock(scratch, raw[base:base+blockBytes], kind)
		for _, v := range scratch {
			if !finite32(v) {
				return errV41ProjectionResult
			}
		}
	}
	return nil
}

func (s *Session) v41GroupedOutputFunc() v41GroupedOutputFunc {
	if s == nil || s.M == nil || s.Backend == nil || !s.Backend.Caps().DeviceMemory {
		return nil
	}
	full, geometryErr := v41ForwardGeometry(s.M.Cfg)
	publish := s.v41BF16PublishFunc()
	return func(l int, o []float32, heads, headDim, groups, rank, dim int) (result []float32, outcome v41DenseProjectionOutcome, cause error) {
		if geometryErr != nil {
			return nil, v41ProjectionError, geometryErr
		}
		_, groupIn, groupElems, joinedWidth, aName, bName, a, b, ok, o2, pubErr := s.v41GroupedOutputValidate(l, full, publish, o, heads, headDim, groups, rank, dim)
		if pubErr != nil {
			return nil, v41ProjectionError, pubErr
		}
		if !ok {
			return nil, v41ProjectionDeclined, nil
		}
		o = o2
		s.ensureOpenBackendSession()
		opened := s.M.v41NowNanos()
		completed, calls := 0, 0
		var upload, readback int64
		defer func() { s.M.v41NoteGroupedOutput(1, 0, completed, 0, calls, upload, readback, 0, opened) }()
		stage := "payload"
		closeFailure := func(err error) error {
			closed := &BackendForwardOperationError{Backend: s.Backend.Name(), Forward: ForwardPathKind("deepseek41"), Path: "v41-grouped-output", Layer: l, Stage: stage, Cause: err}
			s.halFailure = closed
			s.closeBackendOwned()
			return closed
		}
		convertPanic := func(r any) {
			if err, ok := r.(error); ok {
				var closed *BackendForwardOperationError
				if errors.As(err, &closed) {
					panic(r)
				}
				var backend *compute.BackendError
				if errors.As(err, &backend) {
					result, outcome, cause = nil, v41ProjectionError, closeFailure(err)
					return
				}
			}
			if err, ok := compute.ConvertCUDAPanic(r, "", ""); ok {
				if original, ok := r.(error); ok {
					err = original
				}
				result, outcome, cause = nil, v41ProjectionError, closeFailure(err)
				return
			}
			err, ok := r.(error)
			if !ok {
				err = fmt.Errorf("unclassified backend panic: %v", r)
			}
			closeFailure(err)
			panic(r)
		}
		var recovered any
		callCompleted := false
		func() {
			defer func() { recovered = recover() }()
			result, outcome, cause = func() ([]float32, v41DenseProjectionOutcome, error) {
				sourceA := make([]compute.Tensor, groups)
				aKeys := make([]string, groups)
				for g := 0; g < groups; g++ {
					aKeys[g] = fmt.Sprintf("v41-grouped:%s:%v:%d:%d:%d", aName, a.dtype, g, rank, groupIn)
					if _, present := s.lookupImmutableWeight(aKeys[g], aKeys[g]); present {
						continue
					}
					var err error
					sourceA[g], err = a.host(g*groupElems, rank, groupIn)
					if err != nil {
						return nil, v41ProjectionError, closeFailure(err)
					}
				}
				bKey := fmt.Sprintf("v41-grouped:%s:%v:%d:%d", bName, b.dtype, dim, joinedWidth)
				var sourceB compute.Tensor
				if _, present := s.lookupImmutableWeight(bKey, bKey); !present {
					var err error
					sourceB, err = b.host(0, dim, joinedWidth)
					if err != nil {
						return nil, v41ProjectionError, closeFailure(err)
					}
				}
				if resident, supported := v41GroupedResidentCapabilities(s.Backend, rank, dim); full && supported && compute.ValidateV41RowLogAlloc(groups, rank) == nil {
					weights := make([]func() compute.Tensor, groups)
					protected := make([]compute.Tensor, 0, groups+1)
					for g := range weights {
						if cached, ok := s.halW[aKeys[g]]; ok {
							protected = append(protected, cached)
						}
						weights[g] = func() compute.Tensor {
							key := aKeys[g]
							return s.cachedImmutableWeight(key, key, func() compute.Tensor { return s.Backend.Upload(sourceA[g], a.dtype) })
						}
					}
					if cached, ok := s.halW[bKey]; ok {
						protected = append(protected, cached)
					}
					weight := func() compute.Tensor {
						return s.cachedImmutableWeight(bKey, bKey, func() compute.Tensor { return s.Backend.Upload(sourceB, b.dtype) })
					}
					var stats v41GroupedResidentStats
					defer func() {
						calls += stats.calls
						upload += stats.upload
						readback += stats.readback
					}()
					var err error
					result, err = s.v41GroupedResident(resident, weights, weight, o, rank, dim, protected, &stage, &stats)
					if err != nil {
						return nil, v41ProjectionError, closeFailure(err)
					}
					completed = 1
					return result, v41ProjectionHandled, nil
				}

				joined := make([]float32, joinedWidth)
				for g := 0; g < groups; g++ {
					stage = "weight upload"
					key := aKeys[g]
					weight := s.cachedImmutableWeight(key, key, func() compute.Tensor { return s.Backend.Upload(sourceA[g], a.dtype) })
					values, err := s.v41GroupedOutputRun(l, full, weight, o[g*groupIn:(g+1)*groupIn], rank, &stage, &calls, &upload, &readback)
					if err != nil {
						return nil, v41ProjectionError, closeFailure(err)
					}
					copy(joined[g*rank:(g+1)*rank], values)
				}
				stage = "weight upload"
				key := bKey
				weight := s.cachedImmutableWeight(key, key, func() compute.Tensor { return s.Backend.Upload(sourceB, b.dtype) })
				var err error
				result, err = s.v41GroupedOutputRun(l, full, weight, joined, dim, &stage, &calls, &upload, &readback)
				if err != nil {
					return nil, v41ProjectionError, closeFailure(err)
				}
				completed = 1
				return result, v41ProjectionHandled, nil
			}()
			callCompleted = true
		}()
		if !callCompleted {
			convertPanic(recovered)
		}
		return result, outcome, cause
	}
}

func (s *Session) v41GroupedOutputValidate(
	l int,
	full bool,
	publish v41BF16BoundaryFunc,
	o []float32,
	heads, headDim, groups, rank, dim int,
) (totalIn, groupIn, groupElems, joinedWidth int, aName, bName string, a, b v41GroupedWeight, ok bool, out []float32, err error) {
	totalIn, inOK := checkedMulInt(heads, headDim)
	joinedWidth, joinOK := checkedMulInt(groups, rank)
	if heads <= 0 || headDim <= 0 || groups <= 0 || rank <= 0 || dim <= 0 || heads%groups != 0 || !inOK || !joinOK || len(o) != totalIn {
		return 0, 0, 0, 0, "", "", v41GroupedWeight{}, v41GroupedWeight{}, false, nil, nil
	}
	groupIn = totalIn / groups
	var groupOK, aOK, bOK bool
	var aElems, bElems int
	groupElems, groupOK = checkedMulInt(rank, groupIn)
	aElems, aOK = checkedMulInt(groups, groupElems)
	bElems, bOK = checkedMulInt(dim, joinedWidth)
	if !groupOK || !aOK || !bOK {
		return 0, 0, 0, 0, "", "", v41GroupedWeight{}, v41GroupedWeight{}, false, nil, nil
	}
	for _, v := range o {
		if !finite32(v) {
			return 0, 0, 0, 0, "", "", v41GroupedWeight{}, v41GroupedWeight{}, false, nil, nil
		}
	}
	if full {
		o, err = v41LatentNormBF16Publish(l, "attn.wo_a.weight", "input", o, publish)
		if err != nil {
			return 0, 0, 0, 0, "", "", v41GroupedWeight{}, v41GroupedWeight{}, false, nil, err
		}
	}
	aName, bName = layerName(l, "attn.wo_a.weight"), layerName(l, "attn.wo_b.weight")
	ar, ac, ap := s.M.residentShape(aName)
	br, bc, bp := s.M.residentShape(bName)
	if !ap || !bp || !((ar == joinedWidth && ac == groupIn) || (ar == rank && ac == totalIn)) || br != dim || bc != joinedWidth {
		return 0, 0, 0, 0, "", "", v41GroupedWeight{}, v41GroupedWeight{}, false, nil, nil
	}
	var aSupported, bSupported bool
	a, aSupported, _ = s.v41GroupedWeight(aName, groupIn)
	b, bSupported, _ = s.v41GroupedWeight(bName, joinedWidth)
	if !aSupported || !bSupported || a.elems != aElems || b.elems != bElems {
		return 0, 0, 0, 0, "", "", v41GroupedWeight{}, v41GroupedWeight{}, false, nil, nil
	}
	return totalIn, groupIn, groupElems, joinedWidth, aName, bName, a, b, true, o, nil
}

func (s *Session) v41GroupedOutputRun(
	l int,
	full bool,
	weight compute.Tensor,
	input []float32,
	out int,
	stage *string,
	calls *int,
	upload, readback *int64,
) ([]float32, error) {
	*stage = "activation upload"
	x := s.uploadHostF32([]int{len(input)}, input, compute.MemoryActivation, "V4.1 grouped output activation")
	defer s.Backend.Free(x)
	*upload += int64(len(input)) * 4
	*stage = "matmul"
	*calls++
	y := s.Backend.MatMul(weight, x)
	defer s.Backend.Free(y)
	published, fenced := false, false
	var values []float32
	if full {
		*stage = "BF16 publication"
		p, status, deferred, err := s.v41PublishResidentBF16Deferred(y, compute.V41BF16PublishGroupedOutputProjection)
		if err != nil {
			return nil, err
		}
		if deferred {
			defer s.Backend.Free(p)
			*stage = "readback"
			row, verdict, err := s.v41ReadResidentBF16(p, status)
			if err != nil {
				return nil, err
			}
			if verdict != nil {
				*stage = "BF16 publication"
				return nil, verdict
			}
			values, published, fenced = row, true, true
		} else {
			p, ok, err := s.v41PublishResidentBF16(y, compute.V41BF16PublishGroupedOutputProjection)
			if err != nil {
				return nil, err
			}
			if ok {
				defer s.Backend.Free(p)
				y, published = p, true
			} else if s.v41DeviceOnlyPolicy() {
				return nil, s.v41DeviceOnlyMissingOp(l, "bf16-boundary")
			}
		}
	}
	if !fenced {
		*stage = "readback"
		values = s.Backend.Read(y)
	}
	*readback += int64(len(values)) * 4
	if len(values) != out {
		return nil, errV41ProjectionResult
	}
	for _, v := range values {
		if !finite32(v) {
			return nil, errV41ProjectionResult
		}
	}
	if full && !published {
		owned := make([]float32, len(values))
		for i, v := range values {
			owned[i] = v41RoundBF16(v)
			if !finite32(owned[i]) {
				return nil, errV41ProjectionResult
			}
		}
		return owned, nil
	}
	if fenced {
		return values, nil
	}
	return append([]float32(nil), values...), nil
}

func v41FullGroupedOutput(layer int, o, a, b []float32, heads, headDim, groups, rank, dim int) ([]float32, error) {
	const aLeaf = "attn.wo_a.weight"
	const bLeaf = "attn.wo_b.weight"
	total, ok := checkedMulInt(heads, headDim)
	joinedWidth, joinOK := checkedMulInt(groups, rank)
	if !ok || !joinOK || heads <= 0 || headDim <= 0 || groups <= 0 || rank <= 0 || dim <= 0 || heads%groups != 0 || len(o) != total {
		return nil, v41ProjectionOperationErr(layer, aLeaf, errV41ProjectionResult)
	}
	groupIn := total / groups
	aSize, aOK := checkedMulInt(joinedWidth, groupIn)
	bSize, bOK := checkedMulInt(dim, joinedWidth)
	if !aOK || !bOK || len(a) != aSize || len(b) != bSize {
		return nil, v41ProjectionOperationErr(layer, aLeaf, errV41ProjectionResult)
	}
	for _, v := range a {
		if !finite32(v) {
			return nil, v41ProjectionOperationErr(layer, aLeaf, errV41ProjectionResult)
		}
	}
	for _, v := range b {
		if !finite32(v) {
			return nil, v41ProjectionOperationErr(layer, bLeaf, errV41ProjectionResult)
		}
	}
	joined := make([]float32, joinedWidth)
	for g := 0; g < groups; g++ {
		for r := 0; r < rank; r++ {
			joined[g*rank+r] = mathx.FDot(a[(g*rank+r)*groupIn:(g*rank+r+1)*groupIn], o[g*groupIn:(g+1)*groupIn])
		}
	}
	var err error
	joined, err = v41LatentNormBF16Copy(layer, aLeaf, "projection", joined)
	if err != nil {
		return nil, err
	}
	out := make([]float32, dim)
	for d := range out {
		out[d] = mathx.FDot(b[d*joinedWidth:(d+1)*joinedWidth], joined)
	}
	return v41LatentNormBF16Copy(layer, bLeaf, "projection", out)
}
