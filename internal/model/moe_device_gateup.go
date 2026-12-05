package model

import (
	"math"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model/ffn"
)

func expertInputDeviceAdmitted(s *Session, gateName, upName string, xn any, hidden int) (compute.Tensor, func(), compute.Tensor, func(), []float32, bool) {
	return expertInputDeviceStage(s, gateName, upName, "", "", xn, hidden)
}

func expertInputDeviceStage(s *Session, gateName, upName, gateBias, upBias string, xn any, hidden int) (compute.Tensor, func(), compute.Tensor, func(), []float32, bool) {
	none := compute.Tensor{}
	if s == nil || s.M == nil || s.Backend == nil || !s.Backend.Caps().DeviceMemory ||
		s.M.Cfg.ActGeluTanh || s.M.Cfg.ActGeluErf ||
		s.M.has(v41OrBiasName(gateBias, gateName)) || s.M.has(v41OrBiasName(upBias, upName)) {
		return none, nil, none, nil, nil, false
	}
	x, ok := xn.([]float32)
	if !ok || len(x) != hidden {
		return none, nil, none, nil, nil, false
	}
	gateW, releaseGate, ok := s.expertInputDeviceWeight(gateName)
	if !ok {
		return none, nil, none, nil, nil, false
	}
	transferred := false
	defer func() {
		if !transferred {
			releaseGate()
		}
	}()
	upW, releaseUp, ok := s.expertInputDeviceWeight(upName)
	if !ok {
		return none, nil, none, nil, nil, false
	}
	transferred = true
	return gateW, releaseGate, upW, releaseUp, x, true
}

func (s *Session) expertInputDeviceWeight(name string) (compute.Tensor, func(), bool) {
	w, ok := s.resolveExpertWeight(name)
	if !ok {
		return compute.Tensor{}, nil, false
	}
	var stage func() compute.Tensor
	switch {
	case w.q4 != nil:
		if !s.useHALQ4KWeights() || !compute.BackendSupportsDeviceWeightDtype(s.Backend, compute.Q4_K) {
			return compute.Tensor{}, nil, false
		}
		stage = func() compute.Tensor { return s.weightHALQ4K(name, w.q4) }
	case w.kq != nil:
		desc, ok := LookupQuantDescriptor(w.kq.kind)
		if !ok || !desc.SupportsHAL() || !s.useHALKQuantWeights() {
			return compute.Tensor{}, nil, false
		}
		if !compute.BackendSupportsDeviceWeightDtype(s.Backend, desc.Dtype()) {
			return compute.Tensor{}, nil, false
		}
		stage = func() compute.Tensor { return s.weightHALKQuant(name, w.kq) }
	default:
		if !compute.BackendSupportsDeviceWeightDtype(s.Backend, w.ck.dt) {
			return compute.Tensor{}, nil, false
		}
		stage = func() compute.Tensor {
			return s.weightHALStagedBounded(w.ck.key, name, w.ck.mk, w.ck.dt, w.ck.bytes)
		}
	}
	if s.expertSpilledTransient(name) {
		// A graded spilled layer never enters the bounded device ring (#ds41 ncpumoe).
		if s.expertSpilledHostCompute(name) {
			return compute.Tensor{}, nil, false // the packed host GEMV computes it from RAM
		}
		return s.transientExpertDeviceWeight(name, w)
	}
	r := s.routedExpertRing(name)
	if r == nil {
		if s.cpuOffloadTransientExpert(name) {
			return s.transientExpertDeviceWeight(name, w)
		}
		return stage(), func() {}, true
	}
	done := s.ringEnter(r)
	defer done()
	weight := stage()
	key := w.halKey()
	r.hold(key)
	return weight, func() {
		done := s.ringEnter(r)
		defer done()
		r.release(key)
	}, true
}

func (s *Session) q4kExpertDownDeviceWeight(downName string) (compute.Tensor, func(), bool) {
	w, ok := s.resolveExpertWeight(downName)
	if !ok {
		return compute.Tensor{}, nil, false
	}
	var stage func() compute.Tensor
	switch {
	case w.q4 != nil:
		if !compute.BackendSupportsDeviceWeightDtype(s.Backend, compute.Q4_K) {
			return compute.Tensor{}, nil, false
		}
		stage = func() compute.Tensor { return s.weightHALQ4K(downName, w.q4) }
	case w.kq != nil:
		desc, ok := LookupQuantDescriptor(w.kq.kind)
		if !ok || !desc.SupportsHAL() {
			return compute.Tensor{}, nil, false
		}
		if !compute.BackendSupportsDeviceWeightDtype(s.Backend, desc.Dtype()) {
			return compute.Tensor{}, nil, false
		}
		stage = func() compute.Tensor { return s.weightHALKQuant(downName, w.kq) }
	default:
		if !compute.BackendSupportsDeviceWeightDtype(s.Backend, w.ck.dt) {
			return compute.Tensor{}, nil, false
		}
		stage = func() compute.Tensor {
			return s.weightHALStagedBounded(w.ck.key, downName, w.ck.mk, w.ck.dt, w.ck.bytes)
		}
	}
	if s.expertSpilledTransient(downName) {
		// A graded spilled layer never enters the bounded device ring (#ds41 ncpumoe).
		if s.expertSpilledHostCompute(downName) {
			return compute.Tensor{}, nil, false // the packed host GEMV computes it from RAM
		}
		return s.transientExpertDeviceWeight(downName, w)
	}
	r := s.routedExpertRing(downName)
	if r == nil {
		if s.cpuOffloadTransientExpert(downName) {
			return s.transientExpertDeviceWeight(downName, w)
		}
		return stage(), func() {}, true
	}
	done := s.ringEnter(r)
	defer done()
	weight := stage()
	key := w.halKey()
	r.hold(key)
	return weight, func() {
		done := s.ringEnter(r)
		defer done()
		r.release(key)
	}, true
}

func (s *Session) cpuOffloadTransientExpert(name string) bool {
	return s != nil && s.CPUOffloadExperts && s.Backend != nil && isRoutedExpertWeight(name)
}

func (s *Session) transientExpertDeviceWeight(name string, w expertWeight) (compute.Tensor, func(), bool) {
	var mk func() compute.Tensor
	var dt compute.Dtype
	switch {
	case w.q4 != nil:
		qt := w.q4
		dt = compute.Q4_K
		mk = func() compute.Tensor {
			raw, err := qt.materializeRaw()
			if err != nil {
				panic("model: lazy Q4_K read " + name + ": " + err.Error())
			}
			return compute.NewQ4K(compute.Default(), []int{qt.out, qt.in}, raw)
		}
	case w.kq != nil:
		qt := w.kq
		desc, ok := LookupQuantDescriptor(qt.kind)
		if !ok {
			return compute.Tensor{}, nil, false
		}
		dt = desc.Dtype()
		mk = func() compute.Tensor {
			raw, err := qt.materializeRaw()
			if err != nil {
				panic("model: lazy " + qt.kind.String() + " read " + name + ": " + err.Error())
			}
			return desc.NewHostTensor(qt.out, qt.in, raw)
		}
	default:
		if w.ck == nil {
			return compute.Tensor{}, nil, false
		}
		mk, dt = w.ck.mk, w.ck.dt
	}
	t := s.Backend.Upload(mk(), dt)
	freed := false
	return t, func() {
		if !freed {
			freed = true
			s.Backend.Free(t)
		}
	}, true
}

func clampSwiGLUProjections(gate, up []float32, limit float32) {
	if limit > 0 {
		for i := range gate {
			gate[i] = min(gate[i], limit)
			up[i] = max(-limit, min(up[i], limit))
		}
	}
}

func q4kExpertInputHAL(s *Session, gateName, upName string, xn any, intermediate, hidden int) ([]float32, bool) {
	return q4kExpertInputHALWithLimit(s, gateName, upName, xn, intermediate, hidden, 0)
}

func q4kExpertInputHALWithLimit(s *Session, gateName, upName string, xn any, intermediate, hidden int, limit float32) ([]float32, bool) {
	return q4kExpertInputHALWithLimitAndBF16(s, gateName, upName, xn, intermediate, hidden, limit, false, -1)
}

func q4kExpertInputHALWithLimitAndBF16(s *Session, gateName, upName string, xn any, intermediate, hidden int, limit float32, bf16 bool, layer int) ([]float32, bool) {
	gateW, releaseGate, upW, releaseUp, x, ok := expertInputDeviceAdmitted(s, gateName, upName, xn, hidden)
	if !ok {
		return nil, false
	}
	defer releaseGate()
	defer releaseUp()
	xd, releaseX := s.v41UploadActivation([]int{hidden}, x, "moe expert gate/up activation")
	defer releaseX()
	g := s.Backend.MatMul(gateW, xd)
	defer s.Backend.Free(g)
	u := s.Backend.MatMul(upW, xd)
	defer s.Backend.Free(u)
	opened := s.M.v41NowNanos()
	deviceCalls, hostCalls := 0, 0
	var readbackBytes int64
	defer func() { s.M.v41NoteExpertActivation(deviceCalls, hostCalls, readbackBytes, opened) }()
	if bf16 {
		raw := s.Backend.Read(g)
		readbackBytes += int64(len(raw)) * 4
		gate, err := v41RoutedBF16(layer, "gate/up", raw, intermediate)
		if err != nil {
			panic(err)
		}
		raw = s.Backend.Read(u)
		readbackBytes += int64(len(raw)) * 4
		up, err := v41RoutedBF16(layer, "gate/up", raw, intermediate)
		if err != nil {
			panic(err)
		}
		clampSwiGLUProjections(gate, up, limit)
		fused := make([]float32, intermediate)
		for i := range fused {
			fused[i] = silu(gate[i]) * up[i]
			if !finite32(fused[i]) {
				panic(v41ExpertOperationErr(layer, "gate/up", errV41ExpertResult))
			}
		}
		hostCalls++
		return fused, true
	}
	limited, haveLimited := s.Backend.(interface {
		SwiGLUWithLimit(compute.Tensor, compute.Tensor, float32) compute.Tensor
	})
	if limit > 0 && (!haveLimited || math.IsInf(float64(limit), 0)) {
		gate := s.Backend.Read(g)
		if len(gate) != intermediate {
			panic("model: device expert gate returned wrong intermediate size")
		}
		readbackBytes += int64(len(gate)) * 4
		up := s.Backend.Read(u)
		if len(up) != intermediate {
			panic("model: device expert up returned wrong intermediate size")
		}
		readbackBytes += int64(len(up)) * 4
		clampSwiGLUProjections(gate, up, limit)
		out, err := ffn.Gated(gate, up, silu, func(activated []float32) ([]float32, error) { return activated, nil })
		if err != nil {
			panic(err)
		}
		hostCalls++
		return out, true
	}
	var fused compute.Tensor
	if limit > 0 {
		fused = limited.SwiGLUWithLimit(g, u, limit)
	} else {
		fused = s.Backend.SwiGLU(g, u)
	}
	defer s.Backend.Free(fused)
	out := s.Backend.Read(fused)
	if len(out) != intermediate {
		panic("model: device expert gate/up returned wrong intermediate size")
	}
	readbackBytes += int64(len(out)) * 4
	deviceCalls++
	return out, true
}

func q4kExpertDownHAL(s *Session, downName string, fused []float32, intermediate, hidden int) ([]float32, bool) {
	return q4kExpertDownHALWithBF16(s, downName, fused, intermediate, hidden, false, -1)
}

func q4kExpertDownHALWithBF16(s *Session, downName string, fused []float32, intermediate, hidden int, bf16 bool, layer int) ([]float32, bool) {
	if s == nil || s.M == nil || s.Backend == nil || !s.Backend.Caps().DeviceMemory ||
		len(fused) != intermediate || intermediate <= 0 || hidden <= 0 {
		return nil, false
	}
	if s.M.has(downName[:len(downName)-len("weight")] + "bias") {
		return nil, false
	}
	downW, releaseDown, ok := s.q4kExpertDownDeviceWeight(downName)
	if !ok {
		return nil, false
	}
	defer releaseDown()
	xd := s.uploadHostF32([]int{intermediate}, fused, compute.MemoryActivation, "moe expert down activation")
	defer s.Backend.Free(xd)
	out := s.Backend.MatMul(downW, xd)
	defer s.Backend.Free(out)
	res := s.Backend.Read(out)
	if bf16 {
		owned, err := v41RoutedBF16(layer, "down", res, hidden)
		if err != nil {
			panic(err)
		}
		return owned, true
	}
	if len(res) != hidden {
		panic("model: device expert down returned wrong hidden size")
	}
	return res, true
}

func q4kExpertGateUpDownHAL(s *Session, gateName, upName, downName string, xn any, intermediate, hidden int) ([]float32, bool) {
	if s == nil || s.M == nil || s.Backend == nil || !s.Backend.Caps().DeviceMemory ||
		s.M.has(downName[:len(downName)-len("weight")]+"bias") {
		return nil, false
	}
	gateW, releaseGate, upW, releaseUp, x, ok := expertInputDeviceAdmitted(s, gateName, upName, xn, hidden)
	if !ok {
		return nil, false
	}
	defer releaseGate()
	defer releaseUp()
	downW, releaseDown, ok := s.q4kExpertDownDeviceWeight(downName)
	if !ok {
		return nil, false
	}
	defer releaseDown()
	xd, releaseX := s.v41UploadActivation([]int{hidden}, x, "moe expert gate/up activation")
	defer releaseX()
	g := s.Backend.MatMul(gateW, xd)
	u := s.Backend.MatMul(upW, xd)
	fused := s.Backend.SwiGLU(g, u)
	out := s.Backend.MatMul(downW, fused)
	res := s.Backend.Read(out)
	s.Backend.Free(g)
	s.Backend.Free(u)
	s.Backend.Free(fused)
	s.Backend.Free(out)
	if len(res) != hidden {
		panic("model: device expert gate/up/down returned wrong hidden size")
	}
	return res, true
}
