package model

import (
	"fmt"
	"strconv"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41_device_q8_tables.go: the build-independent half of the device q8 binding for the static
// hybrid placement (ticket ds41-q8c-expert-ptrs-20261202). It names the ring key of every routed
// projection of a device layer, checks the single device format a layer runs under, and derives
// the keysByLayer map the residency bind reads. Nothing here touches the device. The CUDA stager
// that owns the per-expert pointer tables and the per-layer arenas is v41_device_q8_stager_cuda.go;
// non-CUDA builds get the nil stager from v41_device_q8_stub.go.
//
// The projection order is gate (w1), up (w3), down (w2), the order v41ExpertStemNames returns.

// v41Q8Projections is the number of routed projections per expert the device kernel reads.
const v41Q8Projections = 3

// v41Q8ExpertStem is the expert stem the hybrid names use. The stem is the same one
// v41HybridExpertMats resolves through v41ExpertStemNames.
func v41Q8ExpertStem(expert int) string { return "ffn.experts." + strconv.Itoa(expert) }

// v41Q8FormatOf maps a resident k-quant kind to the device q8 format code. The codes match the
// device fmt values (V41Q8CIQ2XXS=0, V41Q8CIQ2XS=1, V41Q8CIQ1M=2). Other kinds are refused,
// so the device path never reads bytes of a format the kernel does not decode.
func v41Q8FormatOf(k kQuantKind) (int, bool) {
	switch k {
	case kindIQ2XXS:
		return 0, true
	case kindIQ2XS:
		return 1, true
	case kindIQ1M:
		return 2, true
	}
	return 0, false
}

// v41Q8KeysByLayer returns keysByLayer for bindV41DeviceQ8Layers: every device layer lists the ring
// key of each (expert, projection) pair, experts in order and gate/up/down within an expert. keyOf
// returns "" for a projection whose key cannot be resolved; an empty key is never resident, so the
// layer is then skipped with fallback_device_expert_unpinned.
func v41Q8KeysByLayer(layers []int, nExpert int, keyOf func(layer, expert, proj int) string) map[int][]string {
	out := make(map[int][]string, len(layers))
	for _, l := range layers {
		keys := make([]string, 0, nExpert*v41Q8Projections)
		for e := 0; e < nExpert; e++ {
			for p := 0; p < v41Q8Projections; p++ {
				keys = append(keys, keyOf(l, e, p))
			}
		}
		out[l] = keys
	}
	return out
}

// v41Q8ResidentKey returns the device-ring key of one routed projection of a checkpoint-served
// expert, through the same staging descriptor the pin pass uses, so the key is the ring entry the
// pin admitted. It returns "" when the projection cannot be resolved.
func (m *Model) v41Q8ResidentKey(layer, expert, proj int) string {
	if m == nil || m.expertCheckpoint == nil {
		return ""
	}
	names := m.v41ExpertStemNames(layer, v41Q8ExpertStem(expert))
	ew, err := m.expertCheckpoint.fault(names[proj])
	if err != nil {
		return ""
	}
	key, _, _, _, ok := ew.ringStaging()
	if !ok {
		return ""
	}
	return key
}

// v41ExpertPtrHALForBackend selects the ExpertPtrHAL for be, adapting
// compute.Inkling2ExpertPtrDevice when available and falling back to the
// cpu-ref oracle otherwise.
func v41ExpertPtrHALForBackend(be compute.Backend) compute.ExpertPtrHAL {
	if dev, ok := be.(compute.Inkling2ExpertPtrDevice); ok {
		return compute.NewCUDAExpertPtrHALAdapter(dev)
	}
	return compute.NewCPUExpertPtrOracle()
}

// v41NewDeviceQ8Binder constructs an MoEExpertBinder wired with the backend's
// ExpertPtrHAL and a UVA/H2D ExpertRefillSource for the device-placed layers of m.
func v41NewDeviceQ8Binder(m *Model, be compute.Backend, deviceLayers []int, deviceRoutedBytes int64) (*MoEExpertBinder, error) {
	if m == nil || !m.Cfg.IsMoE() {
		return nil, fmt.Errorf("%w: device q8 binder requires an MoE model", ErrV41StaticPlacement)
	}
	moeLayers := MoELayerIndices(m.Cfg)
	if len(moeLayers) == 0 {
		return nil, fmt.Errorf("%w: device q8 binder found no MoE layers", ErrV41StaticPlacement)
	}
	expertBytes := int64(m.Cfg.HiddenSize) * 4
	if expertBytes <= 0 {
		expertBytes = 4096
	}
	if deviceRoutedBytes > 0 && len(deviceLayers) > 0 {
		if perExpert := deviceRoutedBytes / int64(len(deviceLayers)*m.Cfg.NumExperts); perExpert > 0 {
			expertBytes = perExpert
		}
	}
	fullLayers := len(deviceLayers)
	if fullLayers > len(moeLayers) {
		fullLayers = len(moeLayers)
	}
	totalVRAM := int64(len(moeLayers))*int64(m.Cfg.NumExperts)*expertBytes + expertBytes
	hal := v41ExpertPtrHALForBackend(be)
	refillSrc, err := compute.NewHALExpertRefillSource(hal, compute.ExpertRefillTierUVAH2D)
	if err != nil {
		return nil, fmt.Errorf("%w: refill source: %w", ErrV41StaticPlacement, err)
	}
	binder, err := NewMoEExpertBinder(MoEExpertBinderConfig{
		Model:          m.Cfg,
		Family:         MoEFamilyDeepSeek,
		HAL:            hal,
		TotalVRAMBytes: totalVRAM,
		HeadroomRatio:  1.0,
		ExpertBytes:    expertBytes,
		FullLayers:     fullLayers,
	})
	if err != nil {
		return nil, fmt.Errorf("%w: expert binder: %w", ErrV41StaticPlacement, err)
	}
	binder.SetRefillSource(refillSrc)
	return binder, nil
}

// v41InstallDeviceQ8 binds the device q8 path to the device layers of the placement. It runs after
// the routed projections are pinned on ring and the hybrid state is installed. It does nothing
// unless FAK_V41_Q8_CONTRACT=1. A device layer with any non-resident projection is left on the
// existing route (fallback_device_expert_unpinned). Every other device layer gets the stager's
// pointer tables. On a build without the CUDA stager the dispatcher is nil and the hook counts
// fallback_no_device_dispatcher, so no device layer runs under a build that cannot launch it.
func (m *Model) v41InstallDeviceQ8(be compute.Backend, ring *pagedRing, placement V41StaticPlacementOutcome) error {
	if !V41Q8ContractEnabled() || m == nil || m.v41Hybrid == nil {
		return nil
	}
	if ring == nil {
		return fmt.Errorf("%w: device q8 install needs the device ring", ErrV41StaticPlacement)
	}
	nExpert := m.Cfg.NumExperts
	if nExpert <= 0 {
		return fmt.Errorf("%w: device q8 install needs a routed expert count", ErrV41StaticPlacement)
	}
	keys := v41Q8KeysByLayer(placement.DeviceLayers, nExpert, m.v41Q8ResidentKey)
	missing := v41DeviceLayerResidency(ring.isResident, keys)
	built := make([]int, 0, len(placement.DeviceLayers))
	for _, l := range placement.DeviceLayers {
		if _, skip := missing[l]; !skip {
			built = append(built, l)
		}
	}
	stage, err := v41NewDeviceQ8Stager(m, be, ring, built)
	if err != nil {
		return err
	}
	var binder *MoEExpertBinder
	if len(built) > 0 && m.Cfg.IsMoE() && m.Cfg.NumLayers > 0 {
		binder, err = v41NewDeviceQ8Binder(m, be, built, placement.DeviceRoutedBytes)
		if err != nil {
			if stage != nil {
				stage.release()
			}
			return err
		}
	}
	m.bindV41DeviceQ8Layers(v41NewDeviceQ8Dispatcher(stage), ring.isResident, keys)
	m.v41Hybrid.stager = stage
	m.v41Hybrid.binder = binder
	return nil
}

// v41Q8CheckProjShape checks one routed projection against the layer geometry. ff is the layer's
// expert width. Only the first gate projection of expert 0 sets it; every later projection of every
// expert is checked against it. Projection p is 0 gate, 1 up (ff x hidden) or 2 down (hidden x ff).
func v41Q8CheckProjShape(ff *int, hidden, e, p, out, in int) error {
	if e == 0 && p == 0 {
		*ff = out
	}
	wantOut, wantIn := *ff, hidden
	if p == 2 {
		wantOut, wantIn = hidden, *ff
	}
	if *ff <= 0 || *ff%v41Q8BlockSize != 0 || out != wantOut || in != wantIn {
		return fmt.Errorf("%w: expert %d projection %d shape %dx%d, want %dx%d (ff %d)", ErrV41StaticPlacement, e, p, out, in, wantOut, wantIn, *ff)
	}
	return nil
}
