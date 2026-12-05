package model

import (
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41Q8Projections is the number of routed projections per expert the device kernel reads.
const v41Q8Projections = 3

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

func (m *Model) v41Q8ResidentKey(layer, expert, proj int) string {
	if m == nil || m.expertCheckpoint == nil {
		return ""
	}
	names := m.moeExpertProjectionNames(layer, expert)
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

func v41ExpertPtrHALForBackend(be compute.Backend) compute.ExpertPtrHAL {
	if dev, ok := be.(compute.Inkling2ExpertPtrDevice); ok {
		return compute.NewCUDAExpertPtrHALAdapter(dev)
	}
	return compute.NewCPUExpertPtrOracle()
}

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
		Family:         DetectMoEFamily(m.Cfg),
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
