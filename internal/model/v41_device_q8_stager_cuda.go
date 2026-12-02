//go:build cuda && cgo

package model

import (
	"fmt"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41_device_q8_stager_cuda.go: the CUDA stager for the device q8 path (ticket
// ds41-q8c-expert-ptrs-20261202). Pinned ring residents are separate device allocations, so the
// fixed-stride kernel cannot address them. This stager builds, once per device layer, three device
// arrays of NExpert per-expert base pointers (gate, up, down) that fcuda_v41q8c_mmid_pt reads per pick.
// It also owns the per-layer arenas (X, Ids, PW, scratch, H, Out) that each call stages into.
//
// Lifetime. The tables address pinned residents. A pinned resident is never evicted, so a table
// built at install stays valid until the stager is released. Arenas grow on demand and are freed
// only when a larger shape replaces them. Every device call is synchronous (a checked H2D before the
// launch, a checked D2H after it), so an arena is never reused while a kernel still reads it.

// v41Q8LayerDev is the device state of one device-placed layer.
type v41Q8LayerDev struct {
	fmt                 compute.V41Q8CFormat
	hidden, ff, nExpert int
	tabG, tabU, tabD    unsafe.Pointer // device arrays of nExpert expert base pointers
	tables              []unsafe.Pointer
	// rows and k are the arena's capacity; the arena is resized only when a call needs more.
	rows, k                              int
	arena                                []unsafe.Pointer
	x, ids, pw, qd, qq, h, hqd, hqq, out unsafe.Pointer
}

// v41DeviceQ8CUDAStager implements v41DeviceQ8Stager over the per-layer device state.
type v41DeviceQ8CUDAStager struct {
	limit  float32
	layers map[int]*v41Q8LayerDev
	binder *MoEExpertBinder
}

// v41NewDeviceQ8Stager builds the device tables and arenas for layers. Each layer must be fully
// pinned: the caller passes only layers whose every (expert, projection) key is resident on ring.
// A failed layer releases what was built and returns the error, so no partial state survives.
func v41NewDeviceQ8Stager(m *Model, be compute.Backend, ring *pagedRing, layers []int) (v41DeviceQ8Stager, error) {
	if len(layers) == 0 {
		return nil, nil
	}
	if m == nil || be == nil || ring == nil {
		return nil, fmt.Errorf("%w: device q8 stager needs the model, backend and device ring", ErrV41StaticPlacement)
	}
	s := &v41DeviceQ8CUDAStager{limit: float32(m.Cfg.SwigluLimit), layers: make(map[int]*v41Q8LayerDev, len(layers))}
	for _, l := range layers {
		L, err := m.v41Q8BuildLayer(be, ring, l)
		if err != nil {
			s.release()
			return nil, err
		}
		s.layers[l] = L
	}
	if m.Cfg.IsMoE() && m.Cfg.NumLayers > 0 {
		binder, err := v41NewDeviceQ8Binder(m, be, layers, 0)
		if err != nil {
			s.release()
			return nil, err
		}
		s.binder = binder
	}
	return s, nil
}

// v41Q8BuildLayer resolves every routed projection of one layer to its pinned device pointer and
// uploads the three pointer tables. It fails closed on a missing resident, a mixed format or a
// shape that does not match the hybrid geometry.
func (m *Model) v41Q8BuildLayer(be compute.Backend, ring *pagedRing, layer int) (*v41Q8LayerDev, error) {
	nExpert := m.Cfg.NumExperts
	hidden := m.Cfg.HiddenSize
	if nExpert <= 0 || hidden <= 0 || hidden%v41Q8BlockSize != 0 {
		return nil, fmt.Errorf("%w: layer %d: device q8 geometry hidden=%d experts=%d", ErrV41StaticPlacement, layer, hidden, nExpert)
	}
	var host [v41Q8Projections][]unsafe.Pointer
	for p := range host {
		host[p] = make([]unsafe.Pointer, nExpert)
	}
	devFmt, ff := -1, 0
	for e := 0; e < nExpert; e++ {
		names := m.v41ExpertStemNames(layer, v41Q8ExpertStem(e))
		for p := 0; p < v41Q8Projections; p++ {
			ew, err := m.expertCheckpoint.fault(names[p])
			if err != nil {
				return nil, fmt.Errorf("%w: layer %d expert %d: fault %s: %w", ErrV41StaticPlacement, layer, e, names[p], err)
			}
			qt := ew.kq
			if qt == nil {
				return nil, fmt.Errorf("%w: layer %d expert %d: %s is not a k-quant projection", ErrV41StaticPlacement, layer, e, names[p])
			}
			code, ok := v41Q8FormatOf(qt.kind)
			if !ok || (devFmt >= 0 && code != devFmt) {
				return nil, fmt.Errorf("%w: layer %d expert %d: %s has no single device q8 format", ErrV41StaticPlacement, layer, e, names[p])
			}
			devFmt = code
			if err := v41Q8CheckProjShape(&ff, hidden, e, p, qt.out, qt.in); err != nil {
				return nil, fmt.Errorf("layer %d %s: %w", layer, names[p], err)
			}
			key, _, _, _, ok := ew.ringStaging()
			if !ok {
				return nil, fmt.Errorf("%w: layer %d expert %d: %s has no ring staging", ErrV41StaticPlacement, layer, e, names[p])
			}
			rt, ok := ring.residentTensor(key)
			if !ok {
				return nil, fmt.Errorf("%w: layer %d expert %d: %s is not resident on the device ring", ErrV41StaticPlacement, layer, e, names[p])
			}
			ptr, err := compute.V41Q8CTensorDevicePtr(be, rt, len(qt.raw))
			if err != nil {
				return nil, fmt.Errorf("%w: layer %d expert %d: %w", ErrV41StaticPlacement, layer, e, err)
			}
			host[p][e] = ptr
		}
	}
	L := &v41Q8LayerDev{fmt: compute.V41Q8CFormat(devFmt), hidden: hidden, ff: ff, nExpert: nExpert}
	dst := [v41Q8Projections]*unsafe.Pointer{&L.tabG, &L.tabU, &L.tabD}
	ptrBytes := int(unsafe.Sizeof(unsafe.Pointer(nil)))
	for p := range host {
		dev, err := compute.V41Q8CDeviceAlloc(nExpert * ptrBytes)
		if err != nil {
			L.release()
			return nil, fmt.Errorf("%w: layer %d pointer table: %w", ErrV41StaticPlacement, layer, err)
		}
		L.tables = append(L.tables, dev)
		if err := compute.V41Q8CDeviceUpload(dev, unsafe.Pointer(&host[p][0]), nExpert*ptrBytes); err != nil {
			L.release()
			return nil, fmt.Errorf("%w: layer %d pointer table: %w", ErrV41StaticPlacement, layer, err)
		}
		*dst[p] = dev
	}
	return L, nil
}

// reserve grows the arena to hold rows tokens of k picks. It never shrinks, so decode (rows=1)
// allocates once and later calls reuse the buffers.
func (L *v41Q8LayerDev) reserve(rows, k int) error {
	if L.x != nil && rows <= L.rows && k <= L.k {
		return nil
	}
	if rows < L.rows {
		rows = L.rows
	}
	if k < L.k {
		k = L.k
	}
	L.freeArena()
	nb, nbf := L.hidden/v41Q8BlockSize, L.ff/v41Q8BlockSize
	sizes := []int{
		rows * L.hidden * 4, // x  f32
		rows * k * 4,        // ids i32
		rows * k * 4,        // pw f32
		rows * nb * 4,       // qd f32 scales
		rows * L.hidden,     // qq i8
		rows * k * L.ff * 4, // h  f32
		rows * k * nbf * 4,  // hqd f32 scales
		rows * k * L.ff,     // hqq i8
		rows * L.hidden * 4, // out f32
	}
	bufs := make([]unsafe.Pointer, len(sizes))
	for i, n := range sizes {
		p, err := compute.V41Q8CDeviceAlloc(n)
		if err != nil {
			for _, q := range bufs[:i] {
				compute.V41Q8CDeviceFree(q)
			}
			return fmt.Errorf("%w: device q8 arena: %w", ErrV41StaticPlacement, err)
		}
		bufs[i] = p
	}
	L.arena = bufs
	L.x, L.ids, L.pw, L.qd, L.qq = bufs[0], bufs[1], bufs[2], bufs[3], bufs[4]
	L.h, L.hqd, L.hqq, L.out = bufs[5], bufs[6], bufs[7], bufs[8]
	L.rows, L.k = rows, k
	return nil
}

// freeArena releases the per-call buffers. The tables are kept.
func (L *v41Q8LayerDev) freeArena() {
	for _, p := range L.arena {
		compute.V41Q8CDeviceFree(p)
	}
	L.arena = nil
	L.x, L.ids, L.pw, L.qd, L.qq, L.h, L.hqd, L.hqq, L.out = nil, nil, nil, nil, nil, nil, nil, nil, nil
	L.rows, L.k = 0, 0
}

// release frees every device allocation the layer owns.
func (L *v41Q8LayerDev) release() {
	L.freeArena()
	for _, p := range L.tables {
		compute.V41Q8CDeviceFree(p)
	}
	L.tables = nil
	L.tabG, L.tabU, L.tabD = nil, nil, nil
}

// release frees every layer of the stager.
func (s *v41DeviceQ8CUDAStager) release() {
	if s.binder != nil {
		s.binder.Close()
		s.binder = nil
	}
	for _, L := range s.layers {
		L.release()
	}
	s.layers = nil
}

// Stage uploads the call's rows and picks into the layer arena and returns the layer args. The
// device quantizes X itself, so only the normalized hidden rows and the router output cross the bus.
func (s *v41DeviceQ8CUDAStager) Stage(call v41DeviceQ8Call) (v41DeviceQ8Args, error) {
	L := s.layers[call.Layer]
	if L == nil {
		return v41DeviceQ8Args{}, fmt.Errorf("%w: device q8 layer %d has no device tables", ErrV41HybridRouting, call.Layer)
	}
	if call.Hidden != L.hidden || call.Rows <= 0 || call.K <= 0 || len(call.X) != call.Rows*call.Hidden || len(call.Picks) != call.Rows*call.K {
		return v41DeviceQ8Args{}, fmt.Errorf("%w: device q8 layer %d call shape", ErrV41HybridRouting, call.Layer)
	}
	if err := L.reserve(call.Rows, call.K); err != nil {
		return v41DeviceQ8Args{}, err
	}
	ids := make([]int32, len(call.Picks))
	pw := make([]float32, len(call.Picks))
	for i, p := range call.Picks {
		ids[i] = int32(p.Expert)
		pw[i] = p.Weight
	}
	if err := compute.V41Q8CDeviceUpload(L.x, unsafe.Pointer(&call.X[0]), len(call.X)*4); err != nil {
		return v41DeviceQ8Args{}, err
	}
	if err := compute.V41Q8CDeviceUpload(L.ids, unsafe.Pointer(&ids[0]), len(ids)*4); err != nil {
		return v41DeviceQ8Args{}, err
	}
	if err := compute.V41Q8CDeviceUpload(L.pw, unsafe.Pointer(&pw[0]), len(pw)*4); err != nil {
		return v41DeviceQ8Args{}, err
	}
	return v41DeviceQ8Args{
		Fmt:         int(L.fmt),
		Wg:          L.tabG,
		Wu:          L.tabU,
		Wd:          L.tabD,
		PtrTables:   true,
		FF:          L.ff,
		NExpert:     L.nExpert,
		SwigluLimit: s.limit,
		X:           L.x,
		Ids:         L.ids,
		PW:          L.pw,
		ScratchQD:   L.qd,
		ScratchQQ:   L.qq,
		H:           L.h,
		HQD:         L.hqd,
		HQQ:         L.hqq,
		Out:         L.out,
	}, nil
}

// Read copies n floats of a device output back to host memory, synchronously.
func (s *v41DeviceQ8CUDAStager) Read(out unsafe.Pointer, n int) ([]float32, error) {
	if out == nil || n <= 0 {
		return nil, fmt.Errorf("%w: device q8 read of %d values", ErrV41HybridRouting, n)
	}
	dst := make([]float32, n)
	if err := compute.V41Q8CDeviceDownload(unsafe.Pointer(&dst[0]), out, n*4); err != nil {
		return nil, err
	}
	return dst, nil
}
