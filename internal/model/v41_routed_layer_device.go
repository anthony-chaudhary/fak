package model

import (
	"errors"
	"fmt"
	"os"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/polymodel"
)

const v41LayerExpertBatchEnv = "FAK_V41_LAYER_EXPERT_BATCH"

const v41RoutedIDEnv = "FAK_V41_ROUTED_ID"

const v41PrefillExpertPanelEnv = "FAK_V41_PREFILL_EXPERT_PANEL"

const v41RoutedFusedEnv = "FAK_V41_ROUTED_FUSED"

const v41RoutedPrefetchEnv = "FAK_V41_ROUTED_PREFETCH"

const v41PagedExpertsEnv = "FAK_V41_PAGED_EXPERTS"

type v41RoutedLayerFunc func(layer int, picks []routePick, x []float32) ([]float32, v41RoutedExpertOutcome, error)

const v41RoutedLayerProbe polymodel.ModelID = "v41-routed-layer-probe"

func v41RoutedIDOptedIn() bool { return os.Getenv(v41RoutedIDEnv) == "1" }

func v41PrefillExpertPanelOptedIn() bool {
	return os.Getenv(v41PrefillExpertPanelEnv) == "1"
}

func v41RoutedLayerQualified(backend compute.Backend) bool {
	if backend == nil {
		return false
	}
	if qualified, ok := backend.(interface{ V41RoutedLayerQualified() bool }); ok {
		return qualified.V41RoutedLayerQualified()
	}
	return backend.Name() != "cuda"
}

func (s *Session) v41AdmitRoutedLayerWeights(layer int, picks []routePick, names [][3]string, x []float32, H int, prefetch, crossLayer bool) (weights []v41RoutedLayerWeights, releases []func(), joinPrefetch func(), ok bool) {
	joinPrefetch = func() {}
	if prefetch {
		_, joinPrefetch = s.prefetchV41RoutedPicks(names)
	}
	weights = make([]v41RoutedLayerWeights, len(picks))
	admit := func() bool {
		if r := s.routedExpertRing(names[0][0]); r != nil {
			done := s.ringEnter(r)
			defer done()
			if !s.v41RoutedLayerRingFits(r, names) {
				return false
			}
			var held []string
			defer func() {
				done := s.ringEnter(r)
				defer done()
				for i := len(held) - 1; i >= 0; i-- {
					r.release(held[i])
				}
			}()
			for _, triple := range names {
				for _, name := range triple {
					if w, ok := s.resolveExpertWeight(name); ok && r.isResident(w.halKey()) {
						key := w.halKey()
						r.hold(key)
						held = append(held, key)
					}
				}
			}
			s.readAheadV41RoutedPicks(r, names)
		}
		leaders := v41RoutedStageLeaders(names, s.v41RoutedWeightsHostResident(names))
		for slot := range picks {
			if first := leaders[slot]; first != slot {
				weights[slot] = weights[first]
				continue
			}
			var gateBias, upBias string
			if routed := s.M.v41RoutedNames(layer, picks[slot].expert); routed != nil {
				gateBias, upBias = routed.biases[0], routed.biases[1]
			}
			gateW, releaseGate, upW, releaseUp, _, staged := expertInputDeviceStage(s, names[slot][0], names[slot][1], gateBias, upBias, x, H)
			if !staged {
				return false
			}
			releases = append(releases, releaseGate, releaseUp)
			downW, releaseDown, stagedDown := s.q4kExpertDownDeviceWeight(names[slot][2])
			if !stagedDown {
				return false
			}
			releases = append(releases, releaseDown)
			weights[slot] = v41RoutedLayerWeights{gateW, upW, downW}
		}
		return true
	}
	if os.Getenv(v41PagedExpertsEnv) == "1" {
		if r := s.routedExpertRing(names[0][0]); r != nil {
			s.pagedExpertDecide(layer, picks, r, names)
		}
	}
	ok = admit()
	if crossLayer {
		s.v41CrossLayerPrefetch(layer, picks, x)
	}
	return weights, releases, joinPrefetch, ok
}

func v41RoutedTables(picks []routePick, weights []v41RoutedLayerWeights) (gates, ups, downs []compute.Tensor, slots []int, routeWeights []float32) {
	gates, ups, downs = v41RoutedLayerProjectionTables(len(picks))
	slots, routeWeights = make([]int, len(picks)), make([]float32, len(picks))
	for slot, pick := range picks {
		gates[slot], ups[slot], downs[slot] = weights[slot].gate, weights[slot].up, weights[slot].down
		slots[slot], routeWeights[slot] = slot, pick.weight
	}
	return gates, ups, downs, slots, routeWeights
}

func (s *Session) v41DispatchRoutedLayerFused(fusedBackend compute.V41RoutedFusedBackend, idBackend compute.V41RoutedIDBackend, picks []routePick, weights []v41RoutedLayerWeights, xd compute.Tensor, H int, limit float32, owned *[]compute.Tensor, statuses *[]compute.V41DeferredStatus, path, stage *string, dispatched *int) (compute.Tensor, error) {
	gates, ups, downs, slots, routeWeights := v41RoutedTables(picks, weights)
	ids, err := idBackend.V41RoutedIDs(slots, routeWeights, v41RoutedSumOrder(picks))
	if err != nil {
		return compute.Tensor{}, err
	}
	*owned = append(*owned, ids)
	*stage = "gate/up"
	*dispatched = len(picks)
	mid, upStatus, err := fusedBackend.V41RoutedGateUpSwiGLUDeferred(gates, ups, ids, xd, len(picks), limit)
	if err != nil {
		return compute.Tensor{}, err
	}
	*owned = append(*owned, mid)
	*statuses = append(*statuses, upStatus)
	*path, *stage = "v41-routed-sum", "routed-sum"
	sum, publishStatus, err := fusedBackend.V41RoutedDownSumDeferred(downs, mid, ids, len(picks), compute.V41BF16PublishRoutedDown)
	if err != nil {
		return compute.Tensor{}, err
	}
	*owned = append(*owned, sum)
	*statuses = append(*statuses, publishStatus)
	if sum.Buf() == nil || sum.Dtype != compute.F32 || len(sum.Shape) != 1 || sum.Shape[0] != H {
		return compute.Tensor{}, errV41BF16BoundaryResult
	}
	s.M.v41NoteRoutedLayerDispatches(true, v41RoutedFusedLayerDispatches)
	return sum, nil
}

func (s *Session) v41DispatchRoutedLayerID(idBackend compute.V41RoutedIDBackend, picks []routePick, weights []v41RoutedLayerWeights, xd compute.Tensor, H int, limit float32, owned *[]compute.Tensor, statuses *[]compute.V41DeferredStatus, path, stage *string, dispatched *int) (compute.Tensor, error) {
	gates, ups, downs, slots, routeWeights := v41RoutedTables(picks, weights)
	*stage = "gate/up"
	*dispatched = len(picks)
	ids, err := idBackend.V41RoutedIDs(slots, routeWeights, v41RoutedSumOrder(picks))
	if err != nil {
		return compute.Tensor{}, err
	}
	*owned = append(*owned, ids)
	g, err := idBackend.V41MatVecID(gates, ids, len(picks), xd)
	if err != nil {
		return compute.Tensor{}, err
	}
	*owned = append(*owned, g)
	u, err := idBackend.V41MatVecID(ups, ids, len(picks), xd)
	if err != nil {
		return compute.Tensor{}, err
	}
	*owned = append(*owned, u)
	*stage = "activation"
	activation, activationStatus, err := idBackend.V41RoutedSwiGLUIDDeferred(g, u, ids, len(picks), limit)
	if err != nil {
		return compute.Tensor{}, err
	}
	*owned = append(*owned, activation)
	*statuses = append(*statuses, activationStatus)
	*stage = "down"
	out, err := idBackend.V41MatVecID(downs, ids, len(picks), activation)
	if err != nil {
		return compute.Tensor{}, err
	}
	*owned = append(*owned, out)
	*path, *stage = "v41-routed-sum", "routed-sum"
	sum, publishStatus, err := idBackend.V41RoutedPublishSumDeferred(out, ids, len(picks), compute.V41BF16PublishRoutedDown)
	if err != nil {
		return compute.Tensor{}, err
	}
	*owned = append(*owned, sum)
	*statuses = append(*statuses, publishStatus)
	if sum.Buf() == nil || sum.Dtype != compute.F32 || len(sum.Shape) != 1 || sum.Shape[0] != H {
		return compute.Tensor{}, errV41BF16BoundaryResult
	}
	s.M.v41NoteRoutedLayerDispatches(true, v41RoutedIDLayerDispatches)
	return sum, nil
}

func (s *Session) v41DispatchRoutedLayerPerPick(deferred compute.V41DeferredStatusBackend, picks []routePick, weights []v41RoutedLayerWeights, xd compute.Tensor, H int, limit float32, owned *[]compute.Tensor, statuses *[]compute.V41DeferredStatus, path, stage *string, dispatched *int) (compute.Tensor, error) {
	published := v41RoutedLayerPublicationRows(len(picks), false, false)
	for slot, pick := range picks {
		*stage = "gate/up"
		*dispatched = slot + 1
		g := s.Backend.MatMul(weights[slot].gate, xd)
		*owned = append(*owned, g)
		u := s.Backend.MatMul(weights[slot].up, xd)
		*owned = append(*owned, u)
		*stage = "activation"
		activation, activationStatus, err := deferred.V41RoutedSwiGLUDeferred(g, u, limit, pick.weight)
		if err != nil {
			return compute.Tensor{}, err
		}
		*owned = append(*owned, activation)
		*statuses = append(*statuses, activationStatus)
		*stage = "down"
		out := s.Backend.MatMul(weights[slot].down, activation)
		*owned = append(*owned, out)
		row, publishStatus, err := deferred.V41BF16PublishDeferred(out, compute.V41BF16PublishRoutedDown)
		if err != nil {
			return compute.Tensor{}, err
		}
		*owned = append(*owned, row)
		*statuses = append(*statuses, publishStatus)
		if row.Buf() == nil || row.Buf() == out.Buf() || row.Dtype != compute.F32 || len(row.Shape) != 1 || row.Shape[0] != H {
			return compute.Tensor{}, errV41BF16BoundaryResult
		}
		published[slot] = row
	}
	*path, *stage = "v41-routed-sum", "accumulator upload"
	acc := s.uploadHostF32([]int{H}, make([]float32, H), compute.MemoryActivation, "V4.1 routed-sum accumulator")
	*owned = append(*owned, acc)
	*stage = "routed-sum"
	v41DeviceAccumulate(s.Backend, acc, published, v41RoutedSumOrder(picks))
	s.M.v41NoteRoutedLayerDispatches(false, v41RoutedPerPickDispatches*len(picks)+len(picks))
	return acc, nil
}

func (s *Session) v41VerifyRoutedLayerReadback(deferred compute.V41DeferredStatusBackend, statuses []compute.V41DeferredStatus, sumRow compute.Tensor, picks []routePick, layer, H int, opened int64, swigluVerdict, publishVerdict func(int) int, path, stage *string, dispatched, noted *int) (sum []float32, err error, closeSession bool) {
	*path, *stage = "v41-routed-expert", "readback"
	verdicts, rows, err := deferred.V41ReadDeferred(statuses, []compute.Tensor{sumRow})
	if err != nil {
		return nil, err, true
	}
	if len(verdicts) != 2*len(picks) || len(rows) != 1 {
		return nil, errV41ExpertResult, true
	}
	for slot := range picks {
		s.M.v41NoteIncrementalDeviceDispatch(true, v41FirstOpened(slot, opened))
		s.M.v41NoteIncrementalDeviceDispatch(false, 0)
		*noted = slot + 1
		*stage = "activation"
		if err := verdicts[swigluVerdict(slot)]; err != nil {
			*dispatched = *noted
			var fault *compute.V41RoutedSwiGLUFault
			if errors.As(err, &fault) {
				faultStage := "gate/up"
				if fault.Stage == compute.V41RoutedSwiGLUStageDownOperand {
					faultStage = "down"
				}
				return nil, v41ExpertOperationErr(layer, faultStage, errV41ExpertResult), false
			}
			return nil, err, true
		}
		s.M.v41NoteExpertActivation(1, 0, 16, v41FirstOpened(slot, opened))
		*stage = "down"
		if err := verdicts[publishVerdict(slot)]; err != nil {
			*dispatched = *noted
			var numeric *compute.V41BF16CheckedArithmeticError
			if errors.As(err, &numeric) {
				return nil, v41ExpertOperationErr(layer, *stage, errV41ExpertResult), false
			}
			return nil, err, true
		}
		s.M.v41NoteDeviceExpertContraction()
	}
	*path, *stage = "v41-routed-sum", "readback"
	sum = rows[0]
	if len(sum) != H {
		return nil, v41ExpertOperationErr(layer, "sum", errV41ExpertResult), true
	}
	for _, v := range sum {
		if !finite32(v) {
			return nil, v41ExpertOperationErr(layer, "sum", errV41ExpertResult), true
		}
	}
	return sum, nil, false
}

func (s *Session) v41RoutedLayerFunc() v41RoutedLayerFunc {
	if s == nil || !v41RoutedLayerQualified(s.Backend) {
		return nil
	}
	if os.Getenv(v41LayerExpertBatchEnv) == "0" || s.v41RoutedExpertFunc() == nil {
		return nil
	}
	cfg := s.M.Cfg
	H, I := cfg.HiddenSize, cfg.MoEIntermediateSize
	limit := float32(cfg.SwigluLimit)
	deferred, ok := compute.ResolveV41RoutedDeferredStatus(s.Backend)
	if !ok || H <= 0 || I <= 0 || !deferred.SupportsV41DeferredStatus(H) {
		return nil
	}
	idBackend, _ := s.Backend.(compute.V41RoutedIDBackend)
	idOptedIn := v41RoutedIDOptedIn()
	if idBackend != nil && !idBackend.V41RoutedIDAvailable() {
		idBackend = nil
	}
	fusedBackend, _ := s.Backend.(compute.V41RoutedFusedBackend)
	if fusedBackend != nil && (os.Getenv(v41RoutedFusedEnv) == "0" || !fusedBackend.V41RoutedFusedAvailable()) {
		fusedBackend = nil
	}
	prefetch := os.Getenv(v41RoutedPrefetchEnv) == "1"
	crossLayer := s.v41CrossLayerPrefetchEnabled()
	return func(layer int, picks []routePick, x []float32) (result []float32, outcome v41RoutedExpertOutcome, cause error) {
		if len(picks) == 0 || len(x) != H {
			return nil, v41RoutedExpertDeclined, nil
		}
		for _, pick := range picks {
			if !finite32(pick.weight) {
				return nil, v41RoutedExpertDeclined, nil
			}
		}
		names := make([][3]string, len(picks))
		for slot, pick := range picks {
			downBias := ""
			if routed := s.M.v41RoutedNames(layer, pick.expert); routed != nil {
				names[slot], downBias = routed.weights, routed.biases[2]
			} else {
				stem := "ffn.experts." + itoa(pick.expert)
				names[slot] = [3]string{layerName(layer, stem+".w1.weight"), layerName(layer, stem+".w3.weight"), layerName(layer, stem+".w2.weight")}
			}
			if s.M.has(v41OrBiasName(downBias, names[slot][2])) {
				return nil, v41RoutedExpertDeclined, nil
			}
		}
		s.ensureOpenBackendSession()
		path, stage := "v41-routed-expert", "gate/up"
		joinPrefetch := func() {}
		cancelPending := func(error) {}
		closeFailure := func(err error) error {
			joinPrefetch()
			closed := &BackendForwardOperationError{Backend: s.Backend.Name(), Forward: ForwardPathKind("deepseek41"), Path: path, Layer: layer, Stage: stage, Cause: err}
			s.halFailure = closed
			cancelPending(closed)
			s.closeBackendOwned()
			return closed
		}
		var opened int64
		dispatched, noted := 0, 0
		defer func() {
			if outcome == v41RoutedExpertDeclined {
				return
			}
			for ; noted < dispatched; noted++ {
				s.M.v41NoteIncrementalDeviceDispatch(true, v41FirstOpened(noted, opened))
				s.M.v41NoteIncrementalDeviceDispatch(false, 0)
			}
		}()
		defer func() {
			if r := recover(); r != nil {
				err, isErr := r.(error)
				if isErr {
					var closed *BackendForwardOperationError
					if errors.As(err, &closed) {
						panic(r)
					}
					var backend *compute.BackendError
					if errors.As(err, &backend) {
						result, outcome, cause = nil, v41RoutedExpertError, closeFailure(err)
						return
					}
				}
				if converted, ok := compute.ConvertCUDAPanic(r, "", ""); ok {
					if isErr {
						converted = err
					}
					result, outcome, cause = nil, v41RoutedExpertError, closeFailure(converted)
					return
				}
				if !isErr {
					err = fmt.Errorf("unclassified backend panic: %v", r)
				}
				closeFailure(err)
				panic(r)
			}
		}()

		weights, releases, join, admitted := s.v41AdmitRoutedLayerWeights(layer, picks, names, x, H, prefetch, crossLayer)
		joinPrefetch = join
		defer joinPrefetch()
		defer func() {
			for i := len(releases) - 1; i >= 0; i-- {
				releases[i]()
			}
		}()
		if !admitted {
			return nil, v41RoutedExpertDeclined, nil
		}

		var owned []compute.Tensor
		retainOwned := false
		defer func() {
			if retainOwned {
				return
			}
			for i := len(owned) - 1; i >= 0; i-- {
				s.Backend.Free(owned[i])
			}
		}()
		var statuses []compute.V41DeferredStatus
		consumed := false
		if canceler, ok := deferred.(compute.V41DeferredStatusCanceler); ok {
			cancelPending = func(primary error) {
				if consumed || (len(statuses) == 0 && len(owned) == 0) {
					return
				}
				consumed, retainOwned = true, true
				retainOwned = !v41CancelRoutedStatus(canceler, statuses, primary)
			}
		}
		defer func() {
			cancelPending(cause)
			if consumed {
				return
			}
			for _, st := range statuses {
				s.Backend.Free(st.Record)
			}
		}()
		opened = s.M.v41NowNanos()
		xd := s.uploadHostF32([]int{H}, x, compute.MemoryActivation, "moe expert gate/up activation")
		owned = append(owned, xd)
		useID := idOptedIn && idBackend != nil && v41RoutedIDAdmits(idBackend, weights, len(picks))
		useFused := fusedBackend != nil && idBackend != nil && v41RoutedFusedAdmits(fusedBackend, weights, len(picks))
		swigluVerdict := func(slot int) int { return 2 * slot }
		publishVerdict := func(slot int) int { return 2*slot + 1 }
		var sumRow compute.Tensor
		var dispatchErr error
		if useFused {
			swigluVerdict = func(slot int) int { return slot }
			publishVerdict = func(slot int) int { return len(picks) + slot }
			sumRow, dispatchErr = s.v41DispatchRoutedLayerFused(fusedBackend, idBackend, picks, weights, xd, H, limit, &owned, &statuses, &path, &stage, &dispatched)
		} else if useID {
			swigluVerdict = func(slot int) int { return slot }
			publishVerdict = func(slot int) int { return len(picks) + slot }
			sumRow, dispatchErr = s.v41DispatchRoutedLayerID(idBackend, picks, weights, xd, H, limit, &owned, &statuses, &path, &stage, &dispatched)
		} else {
			sumRow, dispatchErr = s.v41DispatchRoutedLayerPerPick(deferred, picks, weights, xd, H, limit, &owned, &statuses, &path, &stage, &dispatched)
		}
		if dispatchErr != nil {
			return nil, v41RoutedExpertError, closeFailure(dispatchErr)
		}
		consumed = true
		sum, err, closeSession := s.v41VerifyRoutedLayerReadback(deferred, statuses, sumRow, picks, layer, H, opened, swigluVerdict, publishVerdict, &path, &stage, &dispatched, &noted)
		if err != nil {
			if closeSession {
				err = closeFailure(err)
			}
			return nil, v41RoutedExpertError, err
		}
		return sum, v41RoutedExpertHandled, nil
	}
}

func (s *Session) v41RoutedExpertPanel(layer int, stem string, inputs [][]float32, routeWeights []float32, publish v41BF16BoundaryFunc) (result [][]float32, outcome v41RoutedExpertOutcome, cause error) {
	if s == nil || s.M == nil || !v41RoutedLayerQualified(s.Backend) || !s.Backend.Caps().DeviceMemory || !v41PrefillExpertPanelOptedIn() {
		return nil, v41RoutedExpertDeclined, nil
	}
	idBackend, idOK := s.Backend.(compute.V41RoutedIDBackend)
	deferred, deferredOK := compute.ResolveV41RoutedDeferredStatus(s.Backend)
	if !idOK || !deferredOK || !idBackend.V41RoutedIDAvailable() {
		return nil, v41RoutedExpertDeclined, nil
	}
	cfg := s.M.Cfg
	full, geometryErr := v41ForwardGeometry(cfg)
	H, I, picks := cfg.HiddenSize, cfg.MoEIntermediateSize, len(inputs)
	if geometryErr != nil || !full || picks < 2 || picks > compute.V41RoutedIDMaxPicks || len(routeWeights) != picks || !deferred.SupportsV41DeferredStatus(picks*H) {
		return nil, v41RoutedExpertDeclined, nil
	}
	limit := float32(cfg.SwigluLimit)
	for p := range inputs {
		if len(inputs[p]) != H || !finite32(routeWeights[p]) || !finite32(limit) {
			return nil, v41RoutedExpertError, v41ExpertOperationErr(layer, "gate/up", errV41ExpertResult)
		}
	}
	gateName := layerName(layer, stem+".w1.weight")
	upName := layerName(layer, stem+".w3.weight")
	downName := layerName(layer, stem+".w2.weight")
	if s.M.has(downName[:len(downName)-len("weight")] + "bias") {
		return nil, v41RoutedExpertDeclined, nil
	}
	s.ensureOpenBackendSession()
	stage := "gate/up"
	cancelPending := func(error) {}
	closeFailure := func(err error) error {
		closed := &BackendForwardOperationError{Backend: s.Backend.Name(), Forward: ForwardPathKind("deepseek41"), Path: "v41-routed-expert-panel", Layer: layer, Stage: stage, Cause: err}
		s.halFailure = closed
		cancelPending(closed)
		s.closeBackendOwned()
		return closed
	}
	defer func() {
		if r := recover(); r != nil {
			err, isErr := r.(error)
			if isErr {
				var closed *BackendForwardOperationError
				if errors.As(err, &closed) {
					panic(r)
				}
				var backend *compute.BackendError
				if errors.As(err, &backend) {
					result, outcome, cause = nil, v41RoutedExpertError, closeFailure(err)
					return
				}
			}
			if converted, ok := compute.ConvertCUDAPanic(r, "", ""); ok {
				if isErr {
					converted = err
				}
				result, outcome, cause = nil, v41RoutedExpertError, closeFailure(converted)
				return
			}
			if !isErr {
				err = fmt.Errorf("unclassified backend panic: %v", r)
			}
			closeFailure(err)
			panic(r)
		}
	}()

	gateW, releaseGate, upW, releaseUp, _, ok := expertInputDeviceAdmitted(s, gateName, upName, inputs[0], H)
	if !ok {
		return nil, v41RoutedExpertDeclined, nil
	}
	defer releaseGate()
	defer releaseUp()
	downW, releaseDown, ok := s.q4kExpertDownDeviceWeight(downName)
	if !ok {
		return nil, v41RoutedExpertDeclined, nil
	}
	defer releaseDown()
	if !idBackend.SupportsV41RoutedIDWeight(gateW.Dtype) || !idBackend.SupportsV41RoutedIDWeight(upW.Dtype) || !idBackend.SupportsV41RoutedIDWeight(downW.Dtype) ||
		len(gateW.Shape) != 2 || gateW.Shape[0] != I || gateW.Shape[1] != H ||
		len(upW.Shape) != 2 || upW.Shape[0] != I || upW.Shape[1] != H ||
		len(downW.Shape) != 2 || downW.Shape[0] != H || downW.Shape[1] != I {
		return nil, v41RoutedExpertDeclined, nil
	}

	flatInput := make([]float32, 0, picks*H)
	for _, input := range inputs {
		row, err := v41RoutedBF16Publish(layer, "gate/up", input, H, publish)
		if err != nil {
			return nil, v41RoutedExpertError, err
		}
		flatInput = append(flatInput, row...)
	}
	return s.v41RoutedExpertPanelExecute(layer, H, picks, limit, gateW, upW, downW, flatInput, routeWeights, idBackend, deferred, &stage, &cancelPending, closeFailure)
}

func (s *Session) v41RoutedExpertPanelExecute(
	layer, H, picks int,
	limit float32,
	gateW, upW, downW compute.Tensor,
	flatInput, routeWeights []float32,
	idBackend compute.V41RoutedIDBackend,
	deferred compute.V41DeferredStatusBackend,
	stage *string,
	cancelPending *func(error),
	closeFailure func(error) error,
) (result [][]float32, outcome v41RoutedExpertOutcome, cause error) {
	var owned []compute.Tensor
	retainOwned := false
	defer func() {
		if retainOwned {
			return
		}
		for i := len(owned) - 1; i >= 0; i-- {
			s.Backend.Free(owned[i])
		}
	}()
	var statuses []compute.V41DeferredStatus
	consumed := false
	if canceler, ok := deferred.(compute.V41DeferredStatusCanceler); ok {
		*cancelPending = func(primary error) {
			if consumed || (len(statuses) == 0 && len(owned) == 0) {
				return
			}
			consumed, retainOwned = true, true
			retainOwned = !v41CancelRoutedStatus(canceler, statuses, primary)
		}
	}
	defer func() {
		(*cancelPending)(cause)
		if !consumed {
			for _, status := range statuses {
				s.Backend.Free(status.Record)
			}
		}
	}()
	xd := s.uploadHostF32([]int{picks * H}, flatInput, compute.MemoryActivation, "moe expert input panel")
	owned = append(owned, xd)
	slots, order := make([]int, picks), make([]int, picks)
	for p := range order {
		order[p] = p
	}
	ids, err := idBackend.V41RoutedIDs(slots, routeWeights, order)
	if err != nil {
		return nil, v41RoutedExpertError, closeFailure(err)
	}
	owned = append(owned, ids)
	g, err := idBackend.V41MatVecID([]compute.Tensor{gateW}, ids, picks, xd)
	if err != nil {
		return nil, v41RoutedExpertError, closeFailure(err)
	}
	owned = append(owned, g)
	u, err := idBackend.V41MatVecID([]compute.Tensor{upW}, ids, picks, xd)
	if err != nil {
		return nil, v41RoutedExpertError, closeFailure(err)
	}
	owned = append(owned, u)
	*stage = "activation"
	opened := s.M.v41NowNanos()
	activation, activationStatus, err := idBackend.V41RoutedSwiGLUIDDeferred(g, u, ids, picks, limit)
	if err != nil {
		return nil, v41RoutedExpertError, closeFailure(err)
	}
	owned, statuses = append(owned, activation), append(statuses, activationStatus)
	*stage = "down"
	down, err := idBackend.V41MatVecID([]compute.Tensor{downW}, ids, picks, activation)
	if err != nil {
		return nil, v41RoutedExpertError, closeFailure(err)
	}
	owned = append(owned, down)
	published, publishStatus, err := deferred.V41BF16PublishDeferred(down, compute.V41BF16PublishRoutedDown)
	if err != nil {
		return nil, v41RoutedExpertError, closeFailure(err)
	}
	owned, statuses = append(owned, published), append(statuses, publishStatus)
	if published.Buf() == nil || published.Buf() == down.Buf() || published.Dtype != compute.F32 || len(published.Shape) != 1 || published.Shape[0] != picks*H {
		return nil, v41RoutedExpertError, closeFailure(errV41BF16BoundaryResult)
	}
	*stage = "readback"
	consumed = true
	verdicts, rows, err := deferred.V41ReadDeferred(statuses, []compute.Tensor{published})
	if err != nil {
		return nil, v41RoutedExpertError, closeFailure(err)
	}
	if len(verdicts) != picks+1 || len(rows) != 1 || len(rows[0]) != picks*H {
		return nil, v41RoutedExpertError, closeFailure(errV41ExpertResult)
	}
	publishFaultRow := -1
	if verdicts[picks] != nil {
		publishFaultRow = 0
		var numeric *compute.V41BF16CheckedArithmeticError
		if errors.As(verdicts[picks], &numeric) && numeric.Index >= 0 {
			publishFaultRow = numeric.Index / H
			if publishFaultRow >= picks {
				return nil, v41RoutedExpertError, closeFailure(errV41ExpertResult)
			}
		}
	}
	result = make([][]float32, picks)
	for p := 0; p < picks; p++ {
		*stage = "activation"
		if err := verdicts[p]; err != nil {
			var fault *compute.V41RoutedSwiGLUFault
			if errors.As(err, &fault) {
				faultStage := "gate/up"
				if fault.Stage == compute.V41RoutedSwiGLUStageDownOperand {
					faultStage = "down"
				}
				return nil, v41RoutedExpertError, v41ExpertOperationErr(layer, faultStage, errV41ExpertResult)
			}
			return nil, v41RoutedExpertError, closeFailure(err)
		}
		s.M.v41NoteExpertActivation(1, 0, 16, v41FirstOpened(p, opened))
		*stage = "down"
		if publishFaultRow == p {
			var numeric *compute.V41BF16CheckedArithmeticError
			if errors.As(verdicts[picks], &numeric) {
				return nil, v41RoutedExpertError, v41ExpertOperationErr(layer, *stage, errV41ExpertResult)
			}
			return nil, v41RoutedExpertError, closeFailure(verdicts[picks])
		}
		result[p] = append([]float32(nil), rows[0][p*H:(p+1)*H]...)
	}
	return result, v41RoutedExpertHandled, nil
}

// v41RoutedLayerWeights is one pick's staged and held device projections.
type v41RoutedLayerWeights struct{ gate, up, down compute.Tensor }

func v41RoutedLayerProjectionTables(picks int) (gates, ups, downs []compute.Tensor) {
	tables := make([]compute.Tensor, 3*picks)
	return tables[:picks:picks], tables[picks : 2*picks : 2*picks], tables[2*picks : 3*picks : 3*picks]
}

func v41RoutedLayerPublicationRows(picks int, useID, useFused bool) []compute.Tensor {
	if useID || useFused {
		return nil
	}
	return make([]compute.Tensor, picks)
}

const (
	v41RoutedPerPickDispatches    = 5
	v41RoutedIDLayerDispatches    = 5
	v41RoutedFusedLayerDispatches = 2
)

func v41RoutedIDAdmits(be compute.V41RoutedIDBackend, weights []v41RoutedLayerWeights, picks int) bool {
	if picks <= 0 || picks > compute.V41RoutedIDMaxPicks || len(weights) != picks {
		return false
	}
	same := func(a, b compute.Tensor) bool {
		return a.Dtype == b.Dtype && len(a.Shape) == 2 && len(b.Shape) == 2 && a.Shape[0] == b.Shape[0] && a.Shape[1] == b.Shape[1]
	}
	first := weights[0]
	for _, w := range []compute.Tensor{first.gate, first.up, first.down} {
		if !be.SupportsV41RoutedIDWeight(w.Dtype) || len(w.Shape) != 2 || w.Shape[1]%256 != 0 {
			return false
		}
	}
	for _, w := range weights[1:] {
		if !same(w.gate, first.gate) || !same(w.up, first.up) || !same(w.down, first.down) {
			return false
		}
	}
	return true
}

func v41RoutedFusedAdmits(be compute.V41RoutedFusedBackend, weights []v41RoutedLayerWeights, picks int) bool {
	if picks <= 0 || picks > compute.V41RoutedIDMaxPicks || len(weights) != picks {
		return false
	}
	same := func(a, b compute.Tensor) bool {
		return a.Dtype == b.Dtype && len(a.Shape) == 2 && len(b.Shape) == 2 && a.Shape[0] == b.Shape[0] && a.Shape[1] == b.Shape[1]
	}
	first := weights[0]
	if !be.SupportsV41RoutedFusedGateUp(first.gate.Dtype, first.up.Dtype) || !be.SupportsV41RoutedFusedDown(first.down.Dtype) {
		return false
	}
	for _, w := range []compute.Tensor{first.gate, first.up, first.down} {
		if len(w.Shape) != 2 || w.Shape[1]%256 != 0 {
			return false
		}
	}
	for _, w := range weights[1:] {
		if !same(w.gate, first.gate) || !same(w.up, first.up) || !same(w.down, first.down) {
			return false
		}
	}
	return true
}

func (s *Session) v41RoutedWeightsHostResident(names [][3]string) bool {
	if s == nil || s.M == nil || s.Backend == nil || !s.CPUOffloadExperts {
		return false
	}
	onHost := s.expertSpillOnHost()
	for _, triple := range names {
		for _, name := range triple {
			if onHost(name) {
				return true
			}
		}
	}
	return false
}

func v41RoutedStageLeaders(names [][3]string, hostResident bool) []int {
	leaders := make([]int, len(names))
	for slot := range leaders {
		leaders[slot] = slot
	}
	if !hostResident {
		return leaders
	}
	first := make(map[[3]string]int, len(names))
	for slot, triple := range names {
		if lead, seen := first[triple]; seen {
			leaders[slot] = lead
			continue
		}
		first[triple] = slot
	}
	return leaders
}

func v41FirstOpened(slot int, opened int64) int64 {
	if slot == 0 {
		return opened
	}
	return 0
}

func (s *Session) v41RoutedLayerRingFits(r *pagedRing, names [][3]string) bool {
	seen := map[polymodel.ModelID]bool{}
	var unpinned int64
	for _, triple := range names {
		for _, name := range triple {
			w, ok := s.resolveExpertWeight(name)
			if !ok {
				return false
			}
			var bytes int64
			switch {
			case w.ck != nil:
				bytes = w.ck.bytes
			case w.q4 != nil:
				bytes = q4kResidentBytes(w.q4)
			case w.kq != nil:
				bytes = kQuantResidentBytes(w.kq)
			}
			id := polymodel.ModelID(w.halKey())
			if bytes <= 0 || seen[id] {
				continue
			}
			seen[id] = true
			if m, resident := r.pool.Get(id); resident && m.Pinned {
				continue
			}
			unpinned += bytes
		}
	}
	return r.pool.CheckAdmission(polymodel.Model{ID: v41RoutedLayerProbe, WeightBytes: unpinned}) == nil
}

func (m *Model) v41RoutedLayerStep(l int, picks []routePick, ffnX []float32, scratch *v41ProjScratch) ([]float32, bool, error) {
	if out, handled, err := m.v41HybridHostRouted(l, ffnX, picks); handled {
		return out, true, err
	}
	// Device-placed layers under FAK_V41_Q8_CONTRACT=1 take one device q8 call per layer.
	if out, handled, err := m.v41HybridDeviceRouted(l, ffnX, picks); handled {
		return out, true, err
	}
	if scratch != nil && scratch.routedLayer == nil && scratch.exactRoutedLayer != nil {
		return m.v41ExactRoutedLayerStep(l, picks, ffnX, scratch)
	}
	if scratch == nil || scratch.routedLayer == nil || len(picks) == 0 {
		return nil, false, nil
	}
	cfg := m.Cfg
	H := cfg.HiddenSize
	if H <= 0 || cfg.MoEIntermediateSize <= 0 {
		return nil, false, nil
	}
	for _, pick := range picks {
		if !finite32(pick.weight) {
			return nil, false, nil
		}
	}
	// The per-pick loop publishes this same row before its first pick.
	x, err := v41RoutedBF16Publish(l, "gate/up", ffnX, H, scratch.gatherOps.bf16PublishFunc())
	if err != nil {
		return nil, true, err
	}
	if scratch.cpuMiss != nil {
		return m.v41RoutedLayerStepCPUMiss(l, picks, x, scratch)
	}
	sum, outcome, cause := scratch.routedLayer(l, picks, x)
	return v41RoutedLayerResult(l, H, sum, outcome, cause)
}

func v41RoutedLayerResult(l, H int, sum []float32, outcome v41RoutedExpertOutcome, cause error) ([]float32, bool, error) {
	switch outcome {
	case v41RoutedExpertHandled:
		if cause != nil {
			return nil, true, cause
		}
		if len(sum) != H {
			return nil, true, v41ExpertOperationErr(l, "sum", errV41DeviceSumResult)
		}
		return sum, true, nil
	case v41RoutedExpertError:
		if cause == nil {
			cause = v41ExpertOperationErr(l, "gate/up", errV41ExpertResult)
		}
		return nil, true, cause
	case v41RoutedExpertDeclined:
		return nil, false, nil
	default:
		return nil, true, v41ExpertOperationErr(l, "gate/up", errV41ExpertResult)
	}
}

func v41CancelRoutedStatus(canceler compute.V41DeferredStatusCanceler, statuses []compute.V41DeferredStatus, primary error) (completed bool) {
	if primary == nil {
		primary = errV41ExpertResult
	}
	defer func() {
		if recover() != nil {
			completed = false
		}
	}()
	complete, err := canceler.V41CancelDeferred(statuses, primary)
	return complete && (err == nil || err == primary)
}
