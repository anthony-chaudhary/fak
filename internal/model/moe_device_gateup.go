package model

import (
	"math"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model/ffn"
)

// expertInputDeviceAdmitted is the shared admission for the incremental device expert
// seam. It admits a bias-free SiLU (no GELU) expert on a DeviceMemory backend, with an
// activation of the exact hidden width. Each gate/up projection is resolved through the
// same tiered resolution the full expertSwiGLUHAL route uses (resolveExpertWeight), so a
// resident Q4_K, a resident k-quant, or a checkpoint-backed (R5/#5616) Q2_K all resolve;
// the ACTUAL backend must then have a resident device MatMul kernel for the resolved
// dtype (compute.BackendSupportsDeviceWeightDtype), so a backend whose MatMul would panic
// on that dtype is a clean decline, never a panic downstream. A nil session, a non-device
// backend, a GELU expert, a biased projection, an unresolvable weight, or a dtype the
// backend cannot serve is a clean decline (false), never a semantic fallback.
//
// The returned tensors are staged and held gate/up device weights. The caller must invoke
// both release callbacks after its last use. Each stage-and-hold is ONE shared-ring span
// (R7/#5618), so staging up cannot evict gate before either projection is dispatched.
func expertInputDeviceAdmitted(s *Session, gateName, upName string, xn any, hidden int) (compute.Tensor, func(), compute.Tensor, func(), []float32, bool) {
	return expertInputDeviceStage(s, gateName, upName, "", "", xn, hidden)
}

// expertInputDeviceStage is expertInputDeviceAdmitted with the projections'
// bias names supplied; an empty bias name is derived from its weight name.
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
	// Keep the first hold owned here until both weights can be handed to the caller.
	// In particular, up staging may decline or panic before the caller installs defers.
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

// expertInputDeviceWeight resolves and stages one expert gate/up projection for the
// incremental device seam, admitting resident Q4_K, resident k-quants, and
// checkpoint-backed (R5/#5616) weights alike, and declining anything the ACTUAL backend's
// MatMul cannot serve. It returns a held device tensor and its release callback. The
// callback captures the original ring, so failed-session teardown cannot lose the
// outstanding shared hold.
//
// Each resident tier is gated by the SAME session predicate matWeightHAL uses to select
// it (useHALQ4KWeights / useHALKQuantWeights), so a session that does not stage that
// tier keeps the host arm byte-for-byte — the Q4K=false contract pinned by
// moe_device_engine_test. A checkpoint-served weight needs no resident flag: the tier
// itself is the authorization, which is what lets a non-Q4_K V4.1 Q2_K expert slate reach
// the device seam.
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
		// A checkpoint-served projection is staged through the SAME bounded path as a
		// resident one — same key, same dtype, same byte accounting (R5/#5616) — so the
		// ring cannot tell the two apart and a hit costs no checkpoint read.
		if !compute.BackendSupportsDeviceWeightDtype(s.Backend, w.ck.dt) {
			return compute.Tensor{}, nil, false
		}
		stage = func() compute.Tensor {
			return s.weightHALStagedBounded(w.ck.key, name, w.ck.mk, w.ck.dt, w.ck.bytes)
		}
	}
	// Admission above remains side-effect free. Once selected, use the same atomic
	// stage-and-hold discipline as expertSwiGLUHAL, including reentrant shared spans.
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

// q4kExpertDownDeviceWeight resolves and stages one expert down projection for the device
// seam. It uses the same resolution rule as the full expertSwiGLUHAL route
// (resolveExpertWeight), so a resident Q4_K or Q5_K/Q6_K down weight both resolve, and a
// checkpoint-served (R5/#5616) streamed weight stages through the SAME bounded path the
// gate/up seam uses (weightHALStagedBounded) — which is what lets the pinned V4.1 Q2_K's
// checkpoint-backed Q3_K down run on the device rather than falling back to a host GEMM
// (fak#13704).
//
// Admission is TWO-level and fail-closed. The MODEL descriptor check
// (SupportsHALKQuant) says the kind has a HAL kernel somewhere; the BACKEND check
// (compute.BackendSupportsDeviceWeightDtype on the resolved device dtype) says THIS
// backend's MatMul actually has a kernel for it. Both must pass. A k-quant whose
// descriptor has no HAL kernel (IQ4_XS), or a dtype the backend's MatMul switch has no
// case for (e.g. Q5_K on Vulkan), is a clean (compute.Tensor{},nil,false) decline — never a
// panic and never a host-expanded fallback. The selected tensor is held until its
// caller invokes the returned release callback, which retains the original ring.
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
		// A checkpoint-served projection stages through the SAME bounded path as a
		// resident one (same key, same dtype, same byte accounting, R5/#5616), exactly
		// as expertInputDeviceWeight does for gate/up, so a streamed-down expert can
		// execute on the device.
		if !compute.BackendSupportsDeviceWeightDtype(s.Backend, w.ck.dt) {
			return compute.Tensor{}, nil, false
		}
		stage = func() compute.Tensor {
			return s.weightHALStagedBounded(w.ck.key, downName, w.ck.mk, w.ck.dt, w.ck.bytes)
		}
	}
	// Hold across the caller's activation upload and every dispatch. Keep staging
	// and pinning in one shared span, just like gate/up acquisition above.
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

// cpuOffloadTransientExpert reports whether a ring-less routed-expert stage must be
// TRANSIENT rather than memoized. A --cpu-offload-experts session has deliberately placed
// the routed expert bytes on the host (hostOffloadWeight) and its load-time fit charges
// them only as host rows; with no declared ring (ExpertRingBytes == 0) the memoizing
// fallback in weightHALStagedBounded would keep every activated (layer, expert)
// projection in halW until Close, so device residency grows with layer count until the
// card OOMs (ds41-streamed-arm-device-oom-layer33-20261121: ~470 MB/layer, layer 33 on a
// 16 GB RTX 5080). Non-offload sessions keep the historical memoized path unchanged.
func (s *Session) cpuOffloadTransientExpert(name string) bool {
	return s != nil && s.CPUOffloadExperts && s.Backend != nil && isRoutedExpertWeight(name)
}

// transientExpertDeviceWeight uploads one admitted routed-expert projection for a single
// in-flight call and returns a release callback that Frees it. The handle is never stored
// in halW, so live routed-expert device bytes are bounded by the in-flight picks (one
// expert's gate+up+down per call), independent of layer count, at the cost of one H2D
// copy per pick — which is what the offload plan already assumes. It builds the SAME host
// tensor and device dtype the memoized tiers (weightHALQ4K, weightHALKQuant, checkpoint
// staging) would, so the arithmetic is unchanged; it deliberately skips weightHALQ4K's
// single-residency host-copy release, because the host copy is authoritative here.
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

// clampSwiGLUProjections applies the expert's asymmetric projection clamp before
// activation: the gate has only an upper bound; the up branch has both bounds.
// ADAPT (MIT, DeepSeek subdirectory license) of jundot/omlx at
func clampSwiGLUProjections(gate, up []float32, limit float32) {
	if limit > 0 {
		for i := range gate {
			gate[i] = min(gate[i], limit)
			up[i] = max(-limit, min(up[i], limit))
		}
	}
}

// q4kExpertInputHAL runs the two Q4_K expert input projections plus SwiGLU on a device backend
// and returns the fused host intermediate. It is the narrow half of the seam: a caller that needs
// the I-wide intermediate on the host (e.g. a caller whose down projection has no device kernel)
// still gets it. When the down projection ALSO has a device kernel, q4kExpertGateUpDownHAL keeps
// the intermediate resident and returns the final [H] output instead. No device capability means a
// clean decline, never a semantic fallback.
func q4kExpertInputHAL(s *Session, gateName, upName string, xn any, intermediate, hidden int) ([]float32, bool) {
	return q4kExpertInputHALWithLimit(s, gateName, upName, xn, intermediate, hidden, 0)
}

// q4kExpertInputHALWithLimit retains the device weight admission and gate/up
// MatMuls. A finite positive limit uses the optional device clamp operation;
// backends without it retain the host projection clamp. The weights stay
// compressed and resident, and the caller's down projection consumes a host row.
func q4kExpertInputHALWithLimit(s *Session, gateName, upName string, xn any, intermediate, hidden int, limit float32) ([]float32, bool) {
	return q4kExpertInputHALWithLimitAndBF16(s, gateName, upName, xn, intermediate, hidden, limit, false, -1)
}

// Only the full V4.1 binding selects bf16. Device GEMMs are retained; their
// outputs are read back, owned and BF16-published before host SwiGLU. The
// generic wrapper retains its original device activation behavior.
func q4kExpertInputHALWithLimitAndBF16(s *Session, gateName, upName string, xn any, intermediate, hidden int, limit float32, bf16 bool, layer int) ([]float32, bool) {
	gateW, releaseGate, upW, releaseUp, x, ok := expertInputDeviceAdmitted(s, gateName, upName, xn, hidden)
	if !ok {
		return nil, false
	}
	defer releaseGate()
	defer releaseUp()
	xd := s.uploadHostF32([]int{hidden}, x, compute.MemoryActivation, "moe expert gate/up activation")
	defer s.Backend.Free(xd)
	g := s.Backend.MatMul(gateW, xd)
	defer s.Backend.Free(g)
	u := s.Backend.MatMul(upW, xd)
	defer s.Backend.Free(u)
	opened := s.M.v41NowNanos()
	deviceCalls, hostCalls := 0, 0
	var readbackBytes int64
	defer func() { s.M.v41NoteExpertActivation(deviceCalls, hostCalls, readbackBytes, opened) }()
	if bf16 {
		// Backend Read may return borrowed scratch. Own each result before the
		// next read or deferred Free can overwrite it.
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

// q4kExpertDownHAL runs the routed expert's down projection on a device backend
// over the I-wide fused intermediate the gate/up seam produced, returning the
// H-wide expert output. It is the down-projection half of the incremental device
// seam (#13704): gate/up already run device-side via q4kExpertInputHALWithLimit,
// but the down GEMM stayed on the host, so a streamed serve that fits only with
// host expert placement could never satisfy the GPU-only guard. No device
// capability, a biased projection, an unresolvable weight, or a kind the backend
// cannot serve is a clean (nil,false) decline, never a semantic fallback.
func q4kExpertDownHAL(s *Session, downName string, fused []float32, intermediate, hidden int) ([]float32, bool) {
	return q4kExpertDownHALWithBF16(s, downName, fused, intermediate, hidden, false, -1)
}

// Full V4.1 copies/narrows while the device result is still alive. Generic
// callers keep their existing return contract and admission unchanged.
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

// q4kExpertGateUpDownHAL is the full incremental device seam: it resolves the down projection to a
// device kernel (Q4_K or a k-quant descriptor that supports HAL staging — Q5_K/Q6_K), then runs
// gate MatMul, up MatMul, SwiGLU and down MatMul on Backend WITHOUT ever reading the I-wide fused
// intermediate back to host, and returns the final [H] output. This is the sibling of
// expertSwiGLUHAL: that route needs the routed-expert k-quant capability and stages all three
// weights through the ring, while this one is the narrow Q4_K-gate/up incremental path for a
// DeviceMemory backend that does not advertise the routed capability.
//
// Every decline (nil session, non-device backend, GELU expert, missing/biased projection, an
// unresolvable down weight, or a kind with no device kernel) returns (nil,false) so the caller
// falls through to the host path byte-for-byte. It never panics on an unsupported kind and never
// silently runs the down projection on the host.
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
	xd := s.uploadHostF32([]int{hidden}, x, compute.MemoryActivation, "moe expert gate/up activation")
	defer s.Backend.Free(xd)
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
