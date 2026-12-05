package model

import (
	"errors"
	"fmt"
	"math"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type v41ColdSharedWeight struct {
	key     string
	dtype   compute.Dtype
	resolve func() compute.Tensor
}

// Reuse the scalar projection's resident format, optional native capability,
// cache identity and lazy staging. Admission never reads or uploads weight data.
func (s *Session) v41ColdSharedWeight(name string, out, in int) (v41ColdSharedWeight, bool) {
	dtype, ok := s.v41HeadProjectionDtype(name, out, in)
	if !ok {
		return v41ColdSharedWeight{}, false
	}
	w := v41ColdSharedWeight{dtype: dtype}
	switch {
	case s.M.has(name):
		w.key, w.resolve = name, func() compute.Tensor { return s.weightHAL(name) }
	case s.M.q8w[name] != nil:
		w.key, w.resolve = "q8:"+name, func() compute.Tensor { return s.weightHALQ8(name, s.M.q8w[name]) }
	case s.M.q4kw[name] != nil:
		w.key, w.resolve = "q4k:"+name, func() compute.Tensor { return s.weightHALQ4K(name, s.M.q4kw[name]) }
	case s.M.kqw[name] != nil:
		q := s.M.kqw[name]
		desc, supported := LookupQuantDescriptor(q.kind)
		if !supported || !desc.SupportsHAL() || (q.kind == kindQ6K && !s.useHALKQuantWeight(q)) {
			return v41ColdSharedWeight{}, false
		}
		w.key, w.resolve = desc.KeyPrefix()+name, func() compute.Tensor { return s.weightHALKQuant(name, q) }
	default:
		return v41ColdSharedWeight{}, false
	}
	return w, true
}

type v41ColdSharedResidentFunc func([]float32) ([]float32, bool, error)

const v41ColdSharedPanelRows = 64

type v41ColdSharedPanelFunc func([]float32, int) ([]float32, bool, error)

type v41SharedPanelDeferredFault struct {
	Row    int
	Cause  error
	finish func() error
}

func (e *v41SharedPanelDeferredFault) Error() string { return e.Cause.Error() }
func (e *v41SharedPanelDeferredFault) Unwrap() error { return e.Cause }
func (e *v41SharedPanelDeferredFault) finalize() error {
	if e == nil || e.finish == nil {
		return errV41BF16BoundaryResult
	}
	return e.finish()
}

type v41SharedPanelArithmeticFault struct {
	row   int
	cause error
}

func (e *v41SharedPanelArithmeticFault) Error() string { return e.cause.Error() }
func (e *v41SharedPanelArithmeticFault) Unwrap() error { return e.cause }

type v41SharedPanelCapability interface {
	SupportsV41SharedExpertPanel(dtype compute.Dtype, rows, out, in int) bool
}

func v41SharedPanelSupported(be compute.Backend, dtype compute.Dtype, rows, out, in int) bool {
	input, inputOK := checkedMulInt(rows, in)
	output, outputOK := checkedMulInt(rows, out)
	if be == nil || rows <= 0 || rows > v41ColdSharedPanelRows || out <= 0 || in <= 0 ||
		!inputOK || !outputOK || input > math.MaxInt32 || output > math.MaxInt32 ||
		!compute.BackendSupportsDeviceWeightDtype(be, dtype) {
		return false
	}
	if capability, ok := be.(v41SharedPanelCapability); ok {
		return capability.SupportsV41SharedExpertPanel(dtype, rows, out, in)
	}
	if be.Name() != "vulkan" {
		return false
	}
	switch dtype {
	case compute.F32, compute.Q8_0, compute.Q4_K, compute.Q6_K, compute.Q5_K, compute.Q3_K, compute.Q2_K:
		return true
	default:
		return compute.IsRawIQ(dtype)
	}
}

func (s *Session) v41ColdSharedExpertPanel(layer int) v41ColdSharedPanelFunc {
	protected := map[compute.Buffer]bool{}
	if s != nil {
		for _, weight := range s.halW {
			if weight.Buf() != nil {
				protected[weight.Buf()] = true
			}
		}
	}
	return func(input []float32, rows int) ([]float32, bool, error) {
		return s.v41SharedExpertPanel(layer, input, rows, protected)
	}
}

type v41SharedPanelFailureState struct {
	stage string
	leaf  string
	site  string
}

type v41SharedPanelPublication struct {
	status compute.V41DeferredStatus
	width  int
	stage  int
	leaf   string
	site   string
}

func (s *Session) v41SharedExpertPanel(layer int, input []float32, rows int, protected map[compute.Buffer]bool) (result []float32, selected bool, cause error) {
	if s == nil || s.M == nil || s.Backend == nil || !s.Backend.Caps().DeviceMemory ||
		!backendHasComparableIdentity(s.Backend) || s.M.lora != nil || s.M.prism != nil || rows <= 1 {
		return nil, false, nil
	}
	cfg := s.M.Cfg
	H, I := cfg.HiddenSize, cfg.MoEIntermediateSize
	count, countOK := checkedMulInt(rows, H)
	full, geometryErr := v41ForwardGeometry(cfg)
	limit := float32(cfg.SwigluLimit)
	if geometryErr != nil || !full || layer < 0 || layer >= cfg.NumLayers || !countOK || len(input) != count ||
		!v41BF16Widened(input) || !finite32(limit) {
		return nil, false, nil
	}
	publication, ok := s.Backend.(compute.V41BF16PublishBackend)
	probeCount, probeOK := checkedMulInt(min(rows, v41ColdSharedPanelRows), H)
	deferred, deferredOK := v41DeferredBF16Publisher(s.Backend, probeCount)
	limited, haveLimited := s.Backend.(interface {
		SwiGLUWithLimit(compute.Tensor, compute.Tensor, float32) compute.Tensor
	})
	if !ok || !probeOK || !deferredOK || (limit > 0 && !haveLimited) {
		return nil, false, nil
	}
	leaves := [3]string{"ffn.shared_experts.w1.weight", "ffn.shared_experts.w3.weight", "ffn.shared_experts.w2.weight"}
	widths := [3][2]int{{I, H}, {I, H}, {H, I}}
	var weights [3]v41ColdSharedWeight
	for i, leaf := range leaves {
		weights[i], ok = s.v41ColdSharedWeight(layerName(layer, leaf), widths[i][0], widths[i][1])
		if !ok {
			return nil, false, nil
		}
	}
	for start := 0; start < rows; start += v41ColdSharedPanelRows {
		chunkRows := min(v41ColdSharedPanelRows, rows-start)
		for i := range weights {
			out, in := widths[i][0], widths[i][1]
			panelCount, valid := checkedMulInt(chunkRows, out)
			if !valid || !publication.SupportsV41BF16Publish(panelCount) || !deferred.SupportsV41DeferredStatus(panelCount) ||
				!v41SharedPanelSupported(s.Backend, weights[i].dtype, chunkRows, out, in) {
				return nil, false, nil
			}
		}
		activationCount, valid := checkedMulInt(chunkRows, I)
		if !valid || !publication.SupportsV41BF16Publish(activationCount) || !deferred.SupportsV41DeferredStatus(activationCount) {
			return nil, false, nil
		}
	}

	s.ensureOpenBackendSession()
	selected = true
	state := &v41SharedPanelFailureState{stage: "weight upload", leaf: leaves[0]}
	retire := func(err error) error {
		if s.halFailure == nil {
			path := "v41-shared-expert-resident"
			if state.site != "" {
				path = "v41-bf16-publish"
				err = &V41BF16BoundaryOperationError{Layer: layer, Site: state.site, Cause: err}
			}
			s.halFailure = &BackendForwardOperationError{Backend: s.Backend.Name(), Forward: ForwardPathKind("deepseek41"), Path: path, Layer: layer, Stage: state.stage, Cause: err}
		}
		if !s.halClosed {
			func() {
				defer func() { s.halClosed = true; _ = recover() }()
				s.closeBackendOwned()
			}()
		}
		if state.site != "" {
			return s.halFailure
		}
		return v41ProjectionOperationErr(layer, state.leaf, s.halFailure)
	}
	defer func() {
		if recovered := recover(); recovered != nil {
			err, isError := recovered.(error)
			var backend *compute.BackendError
			if isError && errors.As(err, &backend) {
				result, cause = nil, retire(err)
				return
			}
			if converted, ok := compute.ConvertCUDAPanic(recovered, "", ""); ok {
				if isError {
					converted = err
				}
				result, cause = nil, retire(converted)
				return
			}
			if !isError {
				err = fmt.Errorf("unclassified backend panic: %v", recovered)
			}
			retire(err)
			panic(recovered)
		}
		if cause != nil {
			var deferredFault *v41SharedPanelDeferredFault
			if errors.As(cause, &deferredFault) {
				return
			}
			result, cause = nil, retire(cause)
		}
	}()

	var resolved [3]compute.Tensor
	for i := range weights {
		state.stage, state.leaf, state.site = "weight upload", leaves[i], ""
		resolved[i] = weights[i].resolve()
		weight := resolved[i]
		if weight.Buf() != nil {
			protected[weight.Buf()] = true
		}
		out, in := widths[i][0], widths[i][1]
		if weight.Backend() != s.Backend || weight.Buf() == nil || weight.Dtype != weights[i].dtype || weight.Layout != compute.RowMajor ||
			len(weight.Shape) != 2 || weight.Shape[0] != out || weight.Shape[1] != in {
			return nil, true, errV41ProjectionResult
		}
	}
	result = make([]float32, rows*H)
	for start := 0; start < rows; start += v41ColdSharedPanelRows {
		chunkRows := min(v41ColdSharedPanelRows, rows-start)
		chunk := input[start*H : (start+chunkRows)*H]
		values, err := s.v41SharedExpertPanelChunk(layer, chunk, chunkRows, H, I, limit, limited, deferred, resolved, protected, state)
		if err != nil {
			var arithmetic *v41SharedPanelArithmeticFault
			if errors.As(err, &arithmetic) {
				copy(result[start*H:(start+arithmetic.row)*H], values)
				failureState := *state
				fault := &v41SharedPanelDeferredFault{Row: start + arithmetic.row, Cause: arithmetic.cause}
				fault.finish = func() error {
					*state = failureState
					return retire(arithmetic.cause)
				}
				return result[:(start+arithmetic.row)*H], true, fault
			}
			return nil, true, err
		}
		copy(result[start*H:(start+chunkRows)*H], values)
	}
	return result, true, nil
}

func (s *Session) v41SharedExpertPanelChunk(layer int, input []float32, rows, H, I int, limit float32, limited interface {
	SwiGLUWithLimit(compute.Tensor, compute.Tensor, float32) compute.Tensor
}, deferred compute.V41DeferredStatusBackend, weights [3]compute.Tensor, protected map[compute.Buffer]bool, state *v41SharedPanelFailureState) (result []float32, cause error) {
	backend := s.Backend
	leaves := [3]string{"ffn.shared_experts.w1.weight", "ffn.shared_experts.w3.weight", "ffn.shared_experts.w2.weight"}
	widths := [3][2]int{{I, H}, {I, H}, {H, I}}
	var owned []compute.Tensor
	consumed := map[compute.Buffer]bool{}
	defer func() {
		primary := recover()
		var cleanup any
		for i := len(owned) - 1; i >= 0; i-- {
			if consumed[owned[i].Buf()] {
				continue
			}
			func() {
				defer func() {
					if recovered := recover(); recovered != nil && cleanup == nil {
						cleanup = recovered
					}
				}()
				backend.Free(owned[i])
			}()
		}
		if primary != nil {
			panic(primary)
		}
		if cause == nil && cleanup != nil {
			panic(cleanup)
		}
	}()
	own := func(t compute.Tensor) bool {
		if t.Buf() == nil || t.Backend() != backend || protected[t.Buf()] {
			return false
		}
		for _, prior := range owned {
			if prior.Buf() == t.Buf() {
				return false
			}
		}
		owned = append(owned, t)
		return true
	}
	valid := func(t compute.Tensor, count int, flat bool) bool {
		if t.Backend() != backend || t.Buf() == nil || t.Dtype != compute.F32 || t.Layout != compute.RowMajor || t.Quant != nil || t.Numel() != count {
			return false
		}
		if flat {
			return len(t.Shape) == 1 && t.Shape[0] == count
		}
		return len(t.Shape) == 2 && t.Shape[0] == rows && t.Shape[1] == count/rows
	}

	var pending []v41SharedPanelPublication
	drained := false
	drain := func(final compute.Tensor) error {
		drained = true
		statuses := make([]compute.V41DeferredStatus, len(pending))
		for i := range pending {
			statuses[i] = pending[i].status
			consumed[pending[i].status.Record.Buf()] = true
		}
		var output []compute.Tensor
		if final.Buf() != nil {
			output = []compute.Tensor{final}
		}
		state.stage = "checked publication readback"
		verdicts, values, err := deferred.V41ReadDeferred(statuses, output)
		if err != nil {
			return err
		}
		if len(verdicts) != len(pending) || len(values) != len(output) {
			return errV41BF16BoundaryResult
		}
		firstNumeric, firstRow, firstStage := -1, math.MaxInt, math.MaxInt
		for i, verdict := range verdicts {
			if verdict == nil {
				continue
			}
			var arithmetic *compute.V41BF16CheckedArithmeticError
			if !errors.As(verdict, &arithmetic) {
				state.leaf, state.site, state.stage = pending[i].leaf, pending[i].site, "checked publication"
				return verdict
			}
			if arithmetic.Index < 0 || arithmetic.Index >= pending[i].status.Count || pending[i].width <= 0 {
				state.leaf, state.site, state.stage = pending[i].leaf, pending[i].site, "checked publication"
				return errV41BF16BoundaryResult
			}
			row := arithmetic.Index / pending[i].width
			if row < firstRow || row == firstRow && pending[i].stage < firstStage {
				firstNumeric, firstRow, firstStage = i, row, pending[i].stage
			}
		}
		if firstNumeric >= 0 {
			entry := pending[firstNumeric]
			state.leaf, state.site, state.stage = entry.leaf, entry.site, "checked publication"
			if len(output) == 0 {
				return verdicts[firstNumeric]
			}
			if len(output) != 1 || len(values) != 1 || len(values[0]) != rows*H {
				return errV41BF16BoundaryResult
			}
			prefix := values[0][:firstRow*H]
			if !v41BF16Widened(prefix) {
				return errV41BF16BoundaryResult
			}
			result = append([]float32(nil), prefix...)
			return &v41SharedPanelArithmeticFault{row: firstRow, cause: verdicts[firstNumeric]}
		}
		if len(output) != 0 {
			if len(values[0]) != rows*H || !v41BF16Widened(values[0]) {
				return errV41BF16BoundaryResult
			}
			result = append([]float32(nil), values[0]...)
		}
		return nil
	}
	defer func() {
		primary := recover()
		if len(pending) != 0 && !drained {
			old := *state
			var drainErr error
			var drainPanic any
			func() {
				defer func() { drainPanic = recover() }()
				drainErr = drain(compute.Tensor{})
			}()
			if drainPanic != nil {
				cause, primary = nil, drainPanic
			} else if drainErr != nil {
				cause, primary = drainErr, nil
			} else {
				*state = old
			}
		}
		if primary != nil {
			panic(primary)
		}
	}()
	publish := func(x compute.Tensor, width, order int, leaf, site string, siteID uint32) (compute.Tensor, error) {
		count, _ := checkedMulInt(rows, width)
		state.leaf, state.site, state.stage = leaf, site, "checked publication"
		flat := x
		flat.Shape = []int{count}
		out, status, err := deferred.V41BF16PublishDeferred(flat, siteID)
		fresh, recordFresh := own(out), own(status.Record)
		if err != nil {
			return compute.Tensor{}, err
		}
		if !fresh || !valid(out, count, true) || !recordFresh || !valid(status.Record, 4, true) ||
			status.Kind != compute.V41DeferredBF16Publish || status.Count != count || status.Site != siteID || status.Records < 0 || status.Records > 1 {
			return compute.Tensor{}, errV41BF16BoundaryResult
		}
		pending = append(pending, v41SharedPanelPublication{status: status, width: width, stage: order, leaf: leaf, site: site})
		return out, nil
	}

	state.stage, state.leaf, state.site = "activation upload", leaves[0], ""
	inputTensor := s.uploadHostF32([]int{rows, H}, input, compute.MemoryActivation, "V4.1 shared resident panel activation")
	if !own(inputTensor) || !valid(inputTensor, rows*H, false) {
		return nil, errV41ProjectionResult
	}
	project := func(index int, x compute.Tensor) (compute.Tensor, error) {
		state.stage, state.leaf, state.site = "matmul", leaves[index], ""
		opened := s.M.v41NowNanos()
		succeeded := 0
		var uploaded, readback int64
		if index == 0 {
			uploaded = int64(rows*H) * 4
		}
		defer func() {
			s.M.v41NoteDenseProjection(1, 0, succeeded, 0, uploaded, readback, opened)
		}()
		out := widths[index][0]
		var y compute.Tensor
		var tiled bool
		if index == 2 {
			var err error
			y, tiled, err = s.v41SharedDownTokenPanel(backend, weights[index], x, rows, out, widths[index][1], own)
			if err != nil {
				return compute.Tensor{}, err
			}
		}
		if !tiled {
			y = s.Backend.BatchedMatMul(weights[index], x, rows)
			if !own(y) {
				return compute.Tensor{}, errV41ProjectionResult
			}
		}
		if !valid(y, rows*out, false) {
			return compute.Tensor{}, errV41ProjectionResult
		}
		succeeded = rows
		order := index
		if index == 2 {
			order = 3
		}
		published, err := publish(y, out, order, leaves[index], leaves[index]+" projection", compute.V41BF16PublishSharedExpertProjection)
		if index == 2 && err == nil {
			err = drain(published)
			var arithmetic *v41SharedPanelArithmeticFault
			if err == nil || errors.As(err, &arithmetic) {
				readback = int64(rows*H) * 4
			}
		}
		return published, err
	}
	gate, err := project(0, inputTensor)
	if err != nil {
		return nil, err
	}
	up, err := project(1, inputTensor)
	if err != nil {
		return nil, err
	}
	state.stage, state.leaf, state.site = "swiglu", "ffn.shared_experts.activation", ""
	var activation compute.Tensor
	if limit > 0 {
		state.stage = "limited swiglu"
		activation = limited.SwiGLUWithLimit(gate, up, limit)
	} else {
		activation = s.Backend.SwiGLU(gate, up)
	}
	if !own(activation) || !valid(activation, rows*I, true) {
		return nil, errV41ProjectionResult
	}
	intermediate, err := publish(activation, I, 2, state.leaf, state.leaf+" down input", compute.V41BF16PublishSharedExpertDownInput)
	if err != nil {
		return nil, err
	}
	_, err = project(2, intermediate)
	if err != nil {
		var arithmetic *v41SharedPanelArithmeticFault
		if errors.As(err, &arithmetic) {
			return result, err
		}
		return nil, err
	}
	return result, nil
}

// A decode-only consumer borrows the final published row before cleanup. It
// registers every new temporary with own before issuing dependent work. The
// consumer returns an unrounded F32 sum; the chain owns its checked readback.
type v41SharedResidentConsumer func(shared compute.Tensor, own func(compute.Tensor) bool, stage *string) (compute.Tensor, error)

// The layer takes this read-only snapshot once, after its other projections.
// Only this chain stages weights inside the subsequent shared-expert loop.
// Appending its lazy resolutions protects future tokens without rescanning the
// whole model cache for every row or temporary tensor.
func (s *Session) v41ColdSharedExpertChain(layer int) v41ColdSharedResidentFunc {
	return s.v41SharedExpertChain(layer, true, nil, nil)
}

// Both cold prefill and the owner-bound decode tail select one packed read for
// the four existing status records.
func (s *Session) v41DeferredSharedExpertChain(layer int) v41ColdSharedResidentFunc {
	return s.v41SharedExpertChain(layer, true, nil, nil)
}

func (s *Session) v41SharedExpertChain(layer int, deferredChecks bool, consume v41SharedResidentConsumer, afterChecked func(compute.Tensor) error) v41ColdSharedResidentFunc {
	// Reserve the resident snapshot plus this chain's three lazy weight resolutions.
	// Keep the full snapshot: a malformed backend result may alias any resident.
	residentCount := 0
	if s != nil {
		residentCount = len(s.halW)
	}
	protected := make(map[compute.Buffer]bool, residentCount+3)
	if s != nil {
		for _, weight := range s.halW {
			if weight.Buf() != nil {
				protected[weight.Buf()] = true
			}
		}
	}
	return func(input []float32) ([]float32, bool, error) {
		return s.v41SharedExpertResident(layer, input, protected, deferredChecks, consume, afterChecked)
	}
}

type v41SharedPubRecord struct {
	status     compute.V41DeferredStatus
	leaf, site string
}

type v41SharedResidentChain struct {
	s        *Session
	layer    int
	H, I     int
	limit    float32
	deferred compute.V41DeferredStatusBackend
	limited  interface {
		SwiGLUWithLimit(compute.Tensor, compute.Tensor, float32) compute.Tensor
	}
	leaves              [3]string
	widths              [3][2]int
	weights             [3]v41ColdSharedWeight
	protected           map[compute.Buffer]bool
	owned               []compute.Tensor
	consumed            map[compute.Buffer]bool
	pending             []v41SharedPubRecord
	deferredChecks      bool
	drained             bool
	sharedAdd           bool
	checkedContinuation bool
	stage, leaf, site   string
	finalReadBytes      int64
	result              []float32
	xd                  compute.Tensor
	releaseX            func()
}

func (s *Session) admitV41SharedResident(layer int, input []float32, protected map[compute.Buffer]bool, deferredChecks bool) (*v41SharedResidentChain, bool) {
	if s == nil || s.M == nil || s.Backend == nil || !s.Backend.Caps().DeviceMemory ||
		!backendHasComparableIdentity(s.Backend) || s.M.lora != nil || s.M.prism != nil {
		return nil, false
	}
	cfg := s.M.Cfg
	H, I := cfg.HiddenSize, cfg.MoEIntermediateSize
	full, err := v41ForwardGeometry(cfg)
	limit := float32(cfg.SwigluLimit)
	if err != nil || !full || layer < 0 || layer >= cfg.NumLayers || H <= 0 || I <= 0 ||
		len(input) != H || !v41BF16Widened(input) || !finite32(limit) {
		return nil, false
	}
	publication, ok := s.Backend.(compute.V41BF16PublishBackend)
	if !ok || !publication.SupportsV41BF16Publish(H) || !publication.SupportsV41BF16Publish(I) {
		return nil, false
	}
	deferred, ok := v41DeferredBF16Publisher(s.Backend, H)
	if !ok || !deferred.SupportsV41DeferredStatus(I) || !compute.BackendSupportsDeviceWeightDtype(s.Backend, compute.F32) {
		return nil, false
	}
	limited, haveLimited := s.Backend.(interface {
		SwiGLUWithLimit(compute.Tensor, compute.Tensor, float32) compute.Tensor
	})
	if limit > 0 && !haveLimited {
		return nil, false
	}
	leaves := [3]string{"ffn.shared_experts.w1.weight", "ffn.shared_experts.w3.weight", "ffn.shared_experts.w2.weight"}
	widths := [3][2]int{{I, H}, {I, H}, {H, I}}
	var weights [3]v41ColdSharedWeight
	for i, leaf := range leaves {
		weights[i], ok = s.v41ColdSharedWeight(layerName(layer, leaf), widths[i][0], widths[i][1])
		if !ok {
			return nil, false
		}
	}
	return &v41SharedResidentChain{
		s: s, layer: layer, H: H, I: I, limit: limit, deferred: deferred, limited: limited,
		leaves: leaves, widths: widths, weights: weights, protected: protected,
		owned: make([]compute.Tensor, 0, 14), consumed: map[compute.Buffer]bool{},
		pending: make([]v41SharedPubRecord, 0, 4), deferredChecks: deferredChecks,
		stage: "weight upload", leaf: leaves[0], releaseX: func() {},
	}, true
}

func (c *v41SharedResidentChain) retire(err error) error {
	if c.s.halFailure == nil {
		path := "v41-shared-expert-resident"
		if c.sharedAdd {
			path = "v41-shared-add"
		}
		if c.site != "" {
			path = "v41-bf16-publish"
			err = &V41BF16BoundaryOperationError{Layer: c.layer, Site: c.site, Cause: err}
		}
		c.s.halFailure = &BackendForwardOperationError{Backend: c.s.Backend.Name(), Forward: ForwardPathKind("deepseek41"), Path: path, Layer: c.layer, Stage: c.stage, Cause: err}
	}
	if !c.s.halClosed {
		func() {
			defer func() { c.s.halClosed = true; _ = recover() }()
			c.s.closeBackendOwned()
		}()
	}
	if c.checkedContinuation {
		return err
	}
	if c.site != "" || c.sharedAdd {
		return c.s.halFailure
	}
	return v41ProjectionOperationErr(c.layer, c.leaf, c.s.halFailure)
}

func (c *v41SharedResidentChain) own(t compute.Tensor) bool {
	if t.Buf() == nil || t.Backend() != c.s.Backend {
		return false
	}
	for _, prior := range c.owned {
		if prior.Buf() == t.Buf() {
			return false
		}
	}
	if c.protected[t.Buf()] {
		return false
	}
	c.owned = append(c.owned, t)
	return true
}

func (c *v41SharedResidentChain) valid(t compute.Tensor, n int) bool {
	return t.Backend() == c.s.Backend && t.Buf() != nil && t.Dtype == compute.F32 && t.Layout == compute.RowMajor &&
		t.Quant == nil && len(t.Shape) == 1 && t.Shape[0] == n
}

func (c *v41SharedResidentChain) freeOwned(cause error) {
	primary := recover()
	var cleanup any
	for i := len(c.owned) - 1; i >= 0; i-- {
		if c.consumed[c.owned[i].Buf()] {
			continue
		}
		func() {
			defer func() {
				if r := recover(); r != nil && cleanup == nil {
					cleanup = r
				}
			}()
			c.s.Backend.Free(c.owned[i])
		}()
	}
	if primary != nil {
		panic(primary)
	}
	if cause == nil && cleanup != nil {
		panic(cleanup)
	}
}

func (c *v41SharedResidentChain) drain(final compute.Tensor) error {
	c.drained = true
	statuses := make([]compute.V41DeferredStatus, len(c.pending))
	for i, entry := range c.pending {
		statuses[i] = entry.status
		c.consumed[entry.status.Record.Buf()] = true
	}
	var rows []compute.Tensor
	if final.Buf() != nil {
		rows = []compute.Tensor{final}
	}
	c.stage = "checked publication readback"
	if c.sharedAdd {
		c.stage = "readback"
	}
	verdicts, values, err := c.deferred.V41ReadDeferred(statuses, rows)
	if err != nil {
		return err
	}
	for _, row := range values {
		c.finalReadBytes += int64(len(row)) * 4
	}
	if len(verdicts) != len(statuses) || len(values) != len(rows) {
		return errV41BF16BoundaryResult
	}
	for i, verdict := range verdicts {
		if verdict != nil {
			c.leaf, c.site, c.stage = c.pending[i].leaf, c.pending[i].site, "checked publication"
			c.sharedAdd = false
			return verdict
		}
	}
	if len(rows) != 0 {
		if c.sharedAdd {
			invalid := &v4RouteError{Field: "shared_add", Reason: "non-finite or malformed device result"}
			if len(values[0]) != c.H {
				return invalid
			}
			for _, v := range values[0] {
				if !finite32(v) {
					return invalid
				}
			}
		} else if len(values[0]) != c.H || !v41BF16Widened(values[0]) {
			return errV41BF16BoundaryResult
		}
		c.result = append([]float32(nil), values[0]...)
	}
	return nil
}

func (c *v41SharedResidentChain) publish(x compute.Tensor, n int, name string, siteID uint32, final, hasConsume bool) (compute.Tensor, error) {
	c.site, c.stage = name, "checked publication"
	p, status, err := c.deferred.V41BF16PublishDeferred(x, siteID)
	fresh, recordFresh := c.own(p), c.own(status.Record)
	if err != nil {
		return compute.Tensor{}, err
	}
	if !fresh || !c.valid(p, n) || !recordFresh || !c.valid(status.Record, 4) || status.Kind != compute.V41DeferredBF16Publish ||
		status.Count != n || status.Site != siteID || status.Records > 1 || status.Records < 0 {
		return compute.Tensor{}, errV41BF16BoundaryResult
	}
	if c.deferredChecks {
		c.pending = append(c.pending, v41SharedPubRecord{status: status, leaf: c.leaf, site: name})
		if final && !hasConsume {
			if err := c.drain(p); err != nil {
				return compute.Tensor{}, err
			}
		}
		return p, nil
	}
	var rows []compute.Tensor
	if final {
		rows = []compute.Tensor{p}
	}
	c.stage = "checked publication readback"
	c.consumed[status.Record.Buf()] = true
	verdicts, values, err := c.deferred.V41ReadDeferred([]compute.V41DeferredStatus{status}, rows)
	if err != nil {
		return compute.Tensor{}, err
	}
	if final {
		for _, row := range values {
			c.finalReadBytes += int64(len(row)) * 4
		}
	}
	if len(verdicts) != 1 || len(values) != len(rows) {
		return compute.Tensor{}, errV41BF16BoundaryResult
	}
	if verdicts[0] != nil {
		c.stage = "checked publication"
		return compute.Tensor{}, verdicts[0]
	}
	if final {
		if len(values[0]) != n || !v41BF16Widened(values[0]) {
			return compute.Tensor{}, errV41BF16BoundaryResult
		}
		c.result = append([]float32(nil), values[0]...)
	}
	return p, nil
}

func (c *v41SharedResidentChain) project(index int, x compute.Tensor, input []float32, hasConsume bool) (compute.Tensor, error) {
	c.leaf, c.site, c.stage = c.leaves[index], "", "weight upload"
	opened := c.s.M.v41NowNanos()
	succeeded := 0
	var uploaded int64
	defer func() {
		var readback int64
		if index == 2 {
			readback = c.finalReadBytes
		}
		c.s.M.v41NoteDenseProjection(1, 0, succeeded, 0, uploaded, readback, opened)
	}()
	weight := c.weights[index].resolve()
	if weight.Buf() != nil {
		c.protected[weight.Buf()] = true
	}
	out, in := c.widths[index][0], c.widths[index][1]
	if weight.Backend() != c.s.Backend || weight.Buf() == nil || weight.Dtype != c.weights[index].dtype ||
		len(weight.Shape) != 2 || weight.Shape[0] != out || weight.Shape[1] != in {
		return compute.Tensor{}, errV41ProjectionResult
	}
	if index == 0 {
		c.stage = "activation upload"
		if c.s.v41Inputs != nil {
			c.xd, c.releaseX = c.s.v41UploadActivation([]int{c.H}, input, "V4.1 shared resident activation")
			if c.protected[c.xd.Buf()] || !c.valid(c.xd, c.H) {
				return compute.Tensor{}, errV41ProjectionResult
			}
		} else {
			c.xd = c.s.uploadHostF32([]int{c.H}, input, compute.MemoryActivation, "V4.1 shared resident activation")
			if !c.own(c.xd) || !c.valid(c.xd, c.H) {
				return compute.Tensor{}, errV41ProjectionResult
			}
		}
		x, uploaded = c.xd, int64(c.H)*4
	}
	c.stage = "matmul"
	y := c.s.Backend.MatMul(weight, x)
	if !c.own(y) || !c.valid(y, out) {
		return compute.Tensor{}, errV41ProjectionResult
	}
	succeeded = 1
	return c.publish(y, out, c.leaf+" projection", compute.V41BF16PublishSharedExpertProjection, index == 2, hasConsume)
}

func (s *Session) v41SharedExpertResident(layer int, input []float32, protected map[compute.Buffer]bool, deferredChecks bool, consume v41SharedResidentConsumer, afterChecked func(compute.Tensor) error) (result []float32, selected bool, cause error) {
	c, ok := s.admitV41SharedResident(layer, input, protected, deferredChecks)
	if !ok {
		return nil, false, nil
	}
	s.ensureOpenBackendSession()
	selected = true
	defer func() {
		if r := recover(); r != nil {
			if err, ok := r.(error); ok {
				var backend *compute.BackendError
				var closed *BackendForwardOperationError
				if c.sharedAdd && errors.As(err, &closed) {
					if s.halFailure == nil {
						s.halFailure = err
					}
					c.retire(err)
					panic(r)
				}
				if errors.As(err, &backend) || errors.As(err, &closed) {
					result, cause = nil, c.retire(err)
					return
				}
			}
			if err, ok := compute.ConvertCUDAPanic(r, "", ""); ok {
				if original, ok := r.(error); ok {
					err = original
				}
				result, cause = nil, c.retire(err)
				return
			}
			err, ok := r.(error)
			if !ok {
				err = fmt.Errorf("unclassified backend panic: %v", r)
			}
			c.retire(err)
			panic(r)
		}
		if cause != nil {
			result, cause = nil, c.retire(cause)
		}
	}()
	defer func() { c.freeOwned(cause) }()
	if deferredChecks {
		defer func() {
			primary := recover()
			if len(c.pending) != 0 && !c.drained {
				oldLeaf, oldSite, oldStage := c.leaf, c.site, c.stage
				var readErr error
				var readPanic any
				func() {
					defer func() { readPanic = recover() }()
					readErr = c.drain(compute.Tensor{})
				}()
				if readPanic != nil {
					cause, primary = nil, readPanic
				} else if readErr != nil {
					cause, primary = readErr, nil
				} else {
					c.leaf, c.site, c.stage = oldLeaf, oldSite, oldStage
				}
			}
			if primary != nil {
				panic(primary)
			}
		}()
	}
	defer func() { c.releaseX() }()
	hasConsume := consume != nil
	gate, err := c.project(0, compute.Tensor{}, input, hasConsume)
	if err != nil {
		return nil, true, err
	}
	up, err := c.project(1, c.xd, input, hasConsume)
	if err != nil {
		return nil, true, err
	}
	c.leaf, c.site, c.stage = "ffn.shared_experts.activation", "", "swiglu"
	var activation compute.Tensor
	if c.limit > 0 {
		c.stage = "limited swiglu"
		activation = c.limited.SwiGLUWithLimit(gate, up, c.limit)
	} else {
		activation = s.Backend.SwiGLU(gate, up)
	}
	if !c.own(activation) || !c.valid(activation, c.I) {
		return nil, true, errV41ProjectionResult
	}
	intermediate, err := c.publish(activation, c.I, c.leaf+" down input", compute.V41BF16PublishSharedExpertDownInput, false, hasConsume)
	if err != nil {
		return nil, true, err
	}
	shared, err := c.project(2, intermediate, input, hasConsume)
	if err != nil {
		return nil, true, err
	}
	if consume != nil {
		c.sharedAdd, c.leaf, c.site, c.stage = true, "", "", "payload"
		sum, err := consume(shared, c.own, &c.stage)
		if err != nil {
			return nil, true, err
		}
		if !c.valid(sum, c.H) {
			return nil, true, errV41DeviceSumResult
		}
		if err := c.drain(sum); err != nil {
			return nil, true, err
		}
		if afterChecked != nil {
			c.checkedContinuation = true
			if err := afterChecked(sum); err != nil {
				return nil, true, err
			}
			c.checkedContinuation = false
		}
	}
	return c.result, true, nil
}
