package model

import (
	"errors"
	"fmt"
	"os"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41ExactRoutedBatchEnv opts a full-profile decode into the batched bit-exact
// routed layer (ds41-g4-device-moe-sync-batch-20261130). Default off.
const v41ExactRoutedBatchEnv = "FAK_V41_EXACT_ROUTED_BATCH"

// v41ExactRoutedLayerFunc runs one decode layer's routed picks through the
// device gate/up seam's weights with a device SwiGLU that is bit-identical to
// the host route (compute.V41ExactRoutedBatchBackend), and returns each pick's
// BF16-published H-wide down row in slot order. The caller sums them exactly
// as the per-pick loop does. Per layer it costs one activation upload and one
// gathered readback instead of about five host syncs per pick.
//
// Declined leaves the layer to the per-pick loop. That includes any lane the
// host route would refuse: the per-pick loop then raises its own typed error,
// so failure semantics never fork. Error is a selected backend failure.
type v41ExactRoutedLayerFunc func(layer int, picks []routePick, x []float32) ([][]float32, v41RoutedExpertOutcome, error)

// v41ExactRoutedLayerFunc binds the batched exact routed layer only where the
// per-pick loop would run the gate/up and down seams for every pick: a
// full-geometry device session whose fused routed SwiGLU is unavailable, not
// device-only (whose per-pick loop refuses instead), and not host-observed.
func (s *Session) v41ExactRoutedLayerFunc() v41ExactRoutedLayerFunc {
	if os.Getenv(v41ExactRoutedBatchEnv) != "1" {
		return nil
	}
	if s == nil || s.M == nil || s.Backend == nil || !s.Backend.Caps().DeviceMemory {
		return nil
	}
	if s.executionPolicy == ExecutionPolicyDeviceOnly || s.hostPathBypass != "" {
		return nil
	}
	op, ok := s.Backend.(compute.V41ExactRoutedBatchBackend)
	if !ok || !op.V41ExactRoutedBatchAvailable() {
		return nil
	}
	if fused, ok := s.Backend.(compute.V41RoutedSwiGLUBackend); ok && fused.V41RoutedSwiGLUAvailable() {
		return nil
	}
	cfg := s.M.Cfg
	full, err := v41ForwardGeometry(cfg)
	if err != nil || !full {
		return nil
	}
	limit := float32(cfg.SwigluLimit)
	H, I := cfg.HiddenSize, cfg.MoEIntermediateSize
	if !finite32(limit) || H <= 0 || I <= 0 {
		return nil
	}
	return func(layer int, picks []routePick, x []float32) (rows [][]float32, outcome v41RoutedExpertOutcome, cause error) {
		if len(picks) == 0 || len(picks) > compute.V41ExactRoutedMaxPicks || len(x) != H {
			return nil, v41RoutedExpertDeclined, nil
		}
		for _, pick := range picks {
			if !finite32(pick.weight) {
				return nil, v41RoutedExpertDeclined, nil
			}
		}
		s.ensureOpenBackendSession()
		closeFailure := func(err error) error {
			closed := &BackendForwardOperationError{Backend: s.Backend.Name(), Forward: ForwardPathKind("deepseek41"), Path: "v41-exact-routed-layer", Layer: layer, Stage: "gate/up", Cause: err}
			s.halFailure = closed
			s.closeBackendOwned()
			return closed
		}
		var recovered any
		completed := false
		func() {
			defer func() { recovered = recover() }()
			rows, outcome, cause = s.v41ExactRoutedLayer(op, layer, picks, x, H, I, limit, closeFailure)
			completed = true
		}()
		if completed {
			return
		}
		r := recovered
		if err, ok := r.(error); ok {
			var closed *BackendForwardOperationError
			if errors.As(err, &closed) {
				panic(r)
			}
			var backend *compute.BackendError
			if errors.As(err, &backend) {
				return nil, v41RoutedExpertError, closeFailure(err)
			}
		}
		if converted, ok := compute.ConvertCUDAPanic(r, "", ""); ok {
			if original, isErr := r.(error); isErr {
				converted = original
			}
			return nil, v41RoutedExpertError, closeFailure(converted)
		}
		err, ok := r.(error)
		if !ok {
			err = fmt.Errorf("unclassified backend panic: %v", r)
		}
		closeFailure(err)
		panic(r)
	}
}

func (s *Session) v41ExactRoutedLayer(op compute.V41ExactRoutedBatchBackend, layer int, picks []routePick, x []float32, H, I int, limit float32, closeFailure func(error) error) ([][]float32, v41RoutedExpertOutcome, error) {
	k := len(picks)
	var releases []func()
	defer func() {
		for i := len(releases) - 1; i >= 0; i-- {
			releases[i]()
		}
	}()
	gateW := make([]compute.Tensor, k)
	upW := make([]compute.Tensor, k)
	downW := make([]compute.Tensor, k)
	weights := make([]float32, k)
	var input []float32
	for p, pick := range picks {
		stem := "ffn.experts." + itoa(pick.expert)
		gateName := layerName(layer, stem+".w1.weight")
		upName := layerName(layer, stem+".w3.weight")
		downName := layerName(layer, stem+".w2.weight")
		if s.M.has(downName[:len(downName)-len("weight")] + "bias") {
			return nil, v41RoutedExpertDeclined, nil
		}
		// A packed projection makes the per-pick fused callback handle (or
		// refuse) this pick, so the gate/up seam would never run for it.
		packedStem := "layers." + itoa(layer) + "." + stem
		for _, projection := range [...]string{"w1", "w3", "w2"} {
			if s.M.V41ExpertDeviceInstalled(packedStem + "." + projection + ".weight") {
				return nil, v41RoutedExpertDeclined, nil
			}
		}
		g, releaseGate, u, releaseUp, in, ok := expertInputDeviceAdmitted(s, gateName, upName, x, H)
		if !ok {
			return nil, v41RoutedExpertDeclined, nil
		}
		releases = append(releases, releaseGate, releaseUp)
		d, releaseDown, ok := s.q4kExpertDownDeviceWeight(downName)
		if !ok {
			return nil, v41RoutedExpertDeclined, nil
		}
		releases = append(releases, releaseDown)
		gateW[p], upW[p], downW[p], weights[p], input = g, u, d, pick.weight, in
	}
	be := s.Backend
	var frees []compute.Tensor
	defer func() {
		for i := len(frees) - 1; i >= 0; i-- {
			be.Free(frees[i])
		}
	}()
	opened := s.M.v41NowNanos()
	xd := s.uploadHostF32([]int{H}, input, compute.MemoryActivation, "moe expert batch gate/up activation")
	frees = append(frees, xd)
	gates := make([]compute.Tensor, k)
	ups := make([]compute.Tensor, k)
	for p := 0; p < k; p++ {
		gates[p] = be.MatMul(gateW[p], xd)
		frees = append(frees, gates[p])
		ups[p] = be.MatMul(upW[p], xd)
		frees = append(frees, ups[p])
	}
	acts, status, err := op.V41ExactRoutedSwiGLUBatch(gates, ups, weights, limit)
	if errors.Is(err, compute.ErrV41ExactRoutedDeclined) {
		return nil, v41RoutedExpertDeclined, nil
	}
	if err != nil {
		return nil, v41RoutedExpertError, closeFailure(err)
	}
	frees = append(frees, status)
	frees = append(frees, acts...)
	downs := make([]compute.Tensor, k)
	for p := 0; p < k; p++ {
		downs[p] = be.MatMul(downW[p], acts[p])
		frees = append(frees, downs[p])
	}
	packed, err := op.V41ExactRoutedGather(downs, H, status)
	if errors.Is(err, compute.ErrV41ExactRoutedDeclined) {
		return nil, v41RoutedExpertDeclined, nil
	}
	if err != nil {
		return nil, v41RoutedExpertError, closeFailure(err)
	}
	frees = append(frees, packed)
	// Read may return borrowed scratch; every value is copied below before
	// any deferred Free.
	raw := be.Read(packed)
	if len(raw) != k*H+compute.V41ExactRoutedStatusWords {
		return nil, v41RoutedExpertError, closeFailure(fmt.Errorf("model: v41 exact routed gather returned %d values, want %d", len(raw), k*H+compute.V41ExactRoutedStatusWords))
	}
	fault, err := compute.V41ExactRoutedStatus(raw[k*H:])
	if err != nil {
		return nil, v41RoutedExpertError, closeFailure(err)
	}
	if fault != 0 {
		// A lane the host route refuses: let the per-pick loop raise it.
		return nil, v41RoutedExpertDeclined, nil
	}
	rows := make([][]float32, k)
	for p := 0; p < k; p++ {
		row := raw[p*H : (p+1)*H]
		for _, v := range row {
			if !finite32(v) {
				return nil, v41RoutedExpertDeclined, nil
			}
		}
		published, err := v41RoutedBF16(layer, "down", row, H)
		if err != nil {
			return nil, v41RoutedExpertDeclined, nil
		}
		rows[p] = published
	}
	s.M.v41NoteExpertActivation(k, 0, int64(len(raw))*4, opened)
	for range picks {
		s.M.v41NoteExpertContraction()
	}
	return rows, v41RoutedExpertHandled, nil
}

// v41ExactRoutedLayerStep offers a decode layer to the exact batched routed
// layer and sums its rows with the per-pick loop's own sum binding.
func (m *Model) v41ExactRoutedLayerStep(l int, picks []routePick, ffnX []float32, scratch *v41ProjScratch) ([]float32, bool, error) {
	if scratch == nil || scratch.exactRoutedLayer == nil || scratch.cpuMiss != nil || len(picks) == 0 {
		return nil, false, nil
	}
	H := m.Cfg.HiddenSize
	if H <= 0 || m.Cfg.MoEIntermediateSize <= 0 {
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
	rows, outcome, cause := scratch.exactRoutedLayer(l, picks, x)
	switch outcome {
	case v41RoutedExpertDeclined:
		return nil, false, nil
	case v41RoutedExpertHandled:
		if cause != nil {
			return nil, true, cause
		}
		if len(rows) != len(picks) {
			return nil, true, v41ExpertOperationErr(l, "sum", errV41ExpertResult)
		}
		sum, err := v41FullRoutedSumWith(l, picks, rows, H, scratch.routedSumFunc())
		if err != nil {
			return nil, true, err
		}
		return sum, true, nil
	case v41RoutedExpertError:
		if cause == nil {
			cause = v41ExpertOperationErr(l, "gate/up", errV41ExpertResult)
		}
		return nil, true, cause
	default:
		return nil, true, v41ExpertOperationErr(l, "gate/up", errV41ExpertResult)
	}
}
