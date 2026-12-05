package model

import (
	"fmt"
	"io"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41_static_install.go: the load-time installer for the static hybrid placement mode
// (ticket ds41-hybrid-serve-20261202, lane P2 fix W2). It is the one production entry point
// that turns FAK_V41_STATIC_PLACEMENT=1 into live state on a loaded model. With the flag unset
// it returns at its first check and the model is not touched.
//
// Order, all fail-closed:
//
//  1. Plan. v41HybridLoadPlacement runs PlanV41StaticPlacement on the tier's measured per-layer
//     routed bytes, the caller's non-routed bytes and the free VRAM.
//  2. Preload. V41StaticPreload warms every device layer through the host prefetch cache.
//  3. Pin. The model-scoped routed-expert ring for the backend is enabled and every device
//     layer's projections are staged once with pinned=true (v41StaticPinDeviceLayers).
//  4. Install. Model.v41Hybrid is set last, so a refused load never leaves a half-installed
//     hybrid state behind.
//
// The sub-steps log to discard; this function writes the single summary line.

// DefaultMoEStaticKVReserveBytes is the default KV-cache and workspace reserve kept free of
// routed weights when static placement does not specify an override (~6 GB baseline).
const DefaultMoEStaticKVReserveBytes = int64(6) << 30

const v41StaticKVReserveBytes = DefaultMoEStaticKVReserveBytes

type MoEModelSpec struct {
	Name                  string
	NumExperts            int
	NumExpertsPerTok      int
	KVReserveBytes        int64
	StagingSlots          int
	ExcludeHostOnlyTensor func(name string) bool
}

type MoEStaticInstallOptions struct {
	KVReserveBytes int64
	StagingSlots   int
}

// MoEStaticPlacementSummary is the result of InstallMoEStaticPlacement.
type MoEStaticPlacementSummary struct {
	Placement MoEStaticPlacementOutcome
	Preload   MoEStaticPreloadResult
	Pin       MoEDevicePinResult
	Seconds   float64
}

// V41StaticPlacementSummary is the legacy DS4.1 alias for MoEStaticPlacementSummary.
type V41StaticPlacementSummary = MoEStaticPlacementSummary

// InstallV41StaticPlacement installs static hybrid placement on m with default options.
func (m *Model) InstallV41StaticPlacement(be compute.Backend, checkpointBytes, freeVRAMBytes int64, log io.Writer) (summary V41StaticPlacementSummary, installed bool, err error) {
	return m.InstallMoEStaticPlacement(be, checkpointBytes, freeVRAMBytes, MoEStaticInstallOptions{}, log)
}

func (m *Model) InstallMoEStaticPlacementWithSpec(be compute.Backend, checkpointBytes, freeVRAMBytes int64, spec MoEModelSpec, log io.Writer) (summary MoEStaticPlacementSummary, installed bool, err error) {
	opts := MoEStaticInstallOptions{
		KVReserveBytes: spec.KVReserveBytes,
		StagingSlots:   spec.StagingSlots,
	}
	return m.installMoEStaticPlacement(be, checkpointBytes, freeVRAMBytes, opts, spec.NumExperts, spec.NumExpertsPerTok, log)
}

func (m *Model) InstallMoEStaticPlacement(be compute.Backend, checkpointBytes, freeVRAMBytes int64, opts MoEStaticInstallOptions, log io.Writer) (summary MoEStaticPlacementSummary, installed bool, err error) {
	return m.installMoEStaticPlacement(be, checkpointBytes, freeVRAMBytes, opts, 0, 0, log)
}

func (m *Model) installMoEStaticPlacement(be compute.Backend, checkpointBytes, freeVRAMBytes int64, opts MoEStaticInstallOptions, numExperts, topK int, log io.Writer) (summary MoEStaticPlacementSummary, installed bool, err error) {
	if !MoEStaticPlacementEnabled() {
		return MoEStaticPlacementSummary{}, false, nil
	}
	if log == nil {
		log = io.Discard
	}
	if m == nil || m.expertCheckpoint == nil {
		return MoEStaticPlacementSummary{}, false, fmt.Errorf("%w: no expert checkpoint tier to place", ErrMoEStaticPlacement)
	}
	if be == nil {
		return MoEStaticPlacementSummary{}, false, fmt.Errorf("%w: no device backend for the static pin set", ErrMoEStaticPlacement)
	}
	reserve := opts.KVReserveBytes
	if reserve <= 0 {
		reserve = DefaultMoEStaticKVReserveBytes
	}
	start := time.Now()
	t := m.expertCheckpoint
	ids, layerBytes := t.ExpertLayerBytes()
	layers := make([]MoEStaticLayerBytes, len(ids))
	for i := range ids {
		layers[i] = MoEStaticLayerBytes{Layer: ids[i], Bytes: layerBytes[i]}
	}
	var routedBytes int64
	for _, b := range layerBytes {
		routedBytes += b
	}
	if checkpointBytes < routedBytes {
		return MoEStaticPlacementSummary{}, false, fmt.Errorf("%w: checkpoint bytes %d below routed tier bytes %d", ErrMoEStaticPlacement, checkpointBytes, routedBytes)
	}
	placement, err := v41HybridLoadPlacement(layers, checkpointBytes-routedBytes, freeVRAMBytes, reserve, nil)
	if err != nil {
		return MoEStaticPlacementSummary{}, false, err
	}
	preload, err := V41StaticPreload(t, placement, nil)
	if err != nil {
		return MoEStaticPlacementSummary{}, false, err
	}
	sh, err := m.EnableSharedExpertRing(be)
	if err != nil {
		return MoEStaticPlacementSummary{}, false, fmt.Errorf("%w: device ring: %w", ErrMoEStaticPlacement, err)
	}
	pin, err := v41StaticPinDeviceLayers(sh.ring, t, placement)
	if err != nil {
		return MoEStaticPlacementSummary{}, false, err
	}
	// Persist the counters of the previous install before the heat file is read back. Dumping
	// first means a same-process re-install sizes residency from the counts it just persisted
	// instead of stale file contents. A failed dump is logged, not fatal: the counts are advisory.
	if err := m.DumpMoEExpertHeat(); err != nil {
		fmt.Fprintf(log, "moe expert heat dump refused: %v\n", err)
	}
	heat, err := moeExpertHeatFromEnv()
	if err != nil {
		return MoEStaticPlacementSummary{}, false, fmt.Errorf("%w: heat file: %w", ErrMoEStaticPlacement, err)
	}
	layerBytesByID := make(map[int]int64, len(ids))
	for i := range ids {
		layerBytesByID[ids[i]] = layerBytes[i]
	}
	if numExperts <= 0 {
		numExperts = m.Cfg.NumExperts
	}
	if topK <= 0 {
		topK = m.Cfg.NumExpertsPerTok
	}
	residency, err := ComputeMoEHotResidency(MoEHotResidencyInput{
		Placement:    placement,
		Heat:         heat.Snapshot(),
		LayerBytes:   layerBytesByID,
		NumExperts:   numExperts,
		TopK:         topK,
		PrefillPanel: moePrefillPanelOn(),
		StagingSlots: opts.StagingSlots,
	})
	if err != nil {
		return MoEStaticPlacementSummary{}, false, err
	}
	// Free the previous install's device tables before its state is dropped; they address pinned residents.
	m.v41ReleaseDeviceQ8()
	m.v41Hybrid = newV41HybridServeState(placement, m.v41HybridHostKernel())
	m.v41Hybrid.heat = heat
	if err := m.v41InstallDeviceQ8(be, sh.ring, placement); err != nil {
		m.v41ReleaseDeviceQ8()
		m.v41Hybrid = nil
		return MoEStaticPlacementSummary{}, false, err
	}
	summary = MoEStaticPlacementSummary{Placement: placement, Preload: preload, Pin: pin, Seconds: time.Since(start).Seconds()}
	fmt.Fprintf(log, "moe static placement: device_layers=%d host_layers=%d device_bytes=%d host_bytes=%d preload_s=%.3f pinned=%d\n",
		len(placement.DeviceLayers), len(placement.HostLayers), placement.DeviceRoutedBytes, placement.HostRoutedBytes, preload.Seconds, pin.Pinned)
	logMoEHotResidency(log, residency)
	return summary, true, nil
}

// v41StaticPinDeviceLayers stages every device layer's routed projections on the ring with
// pinned=true, one layer at a time so only one layer's host sources are live at once. The pass
// fails closed on the first refused stage: the ring rolls back the layer it was pinning, and
// every earlier layer's newly admitted pins are evicted too, so a failed install leaves no
// partial device pin set behind.
func v41StaticPinDeviceLayers(r *pagedRing, t *ExpertCheckpointTier, placement V41StaticPlacementOutcome) (V41DevicePinResult, error) {
	var total V41DevicePinResult
	budget := t.DeviceRingBudget()
	// admitted lists the weights this install newly made resident in earlier layers.
	var admitted []string
	for _, layer := range placement.DeviceLayers {
		specs, err := v41StaticLayerPinSpecs(t, layer)
		if err != nil {
			r.v41PinRollback(admitted)
			return total, err
		}
		if len(specs) == 0 {
			continue
		}
		var layerAdmitted []string
		for _, s := range specs {
			if !r.isResident(s.Name) {
				layerAdmitted = append(layerAdmitted, s.Name)
			}
		}
		res, err := v41StaticPinLayer(r, specs, budget-total.Bytes)
		total.Pinned += res.Pinned
		total.Bytes += res.Bytes
		total.Seconds += res.Seconds
		if err != nil {
			r.v41PinRollback(admitted)
			return total, err
		}
		admitted = append(admitted, layerAdmitted...)
	}
	return total, nil
}

// v41StaticPinLayer runs one V41PinDeviceSet pass. A panic from the ring (a failed transfer is
// raised as a panic by pagedRing.stage) is converted to a fail-closed error.
func v41StaticPinLayer(r *pagedRing, specs []v41PinSpec, budget int64) (res V41DevicePinResult, err error) {
	defer func() {
		if p := recover(); p != nil {
			err = fmt.Errorf("%w: device pin panicked: %v", ErrV41StaticPlacement, p)
		}
	}()
	res, err = V41PinDeviceSet(r, specs, budget, nil)
	if err != nil {
		return res, fmt.Errorf("%w: %w", ErrV41StaticPlacement, err)
	}
	return res, nil
}

// v41StaticLayerPinSpecs builds the pin specs for one device layer. Each projection is faulted
// through the tier and described by its ring staging, so the pinned ring entry carries the same
// key, dtype and bytes the demand path stages under and the pin is hit by it.
func v41StaticLayerPinSpecs(t *ExpertCheckpointTier, layer int) ([]v41PinSpec, error) {
	names, _ := t.v41StaticNamesForLayers(map[int]bool{layer: true})
	specs := make([]v41PinSpec, 0, len(names))
	for _, name := range names {
		w, err := t.fault(name)
		if err != nil {
			return nil, fmt.Errorf("%w: fault device projection %q: %w", ErrV41StaticPlacement, name, err)
		}
		key, mk, dt, bytes, ok := w.ringStaging()
		if !ok {
			return nil, fmt.Errorf("%w: projection %q has no ring staging", ErrV41StaticPlacement, name)
		}
		specs = append(specs, v41PinSpec{Name: key, Bytes: bytes, Make: mk, DType: dt})
	}
	return specs, nil
}
