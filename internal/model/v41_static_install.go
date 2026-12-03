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

// v41StaticKVReserveBytes is the KV-cache and workspace reserve kept free of routed weights when
// the placement is planned (the measured ~6 GB KV/workspace budget from the DS4.1 census).
const v41StaticKVReserveBytes = int64(6) << 30

// V41StaticPlacementSummary is the result of InstallV41StaticPlacement.
type V41StaticPlacementSummary struct {
	Placement V41StaticPlacementOutcome
	Preload   V41StaticPreloadResult
	Pin       V41DevicePinResult
	Seconds   float64
}

// InstallV41StaticPlacement installs the static hybrid placement on m. checkpointBytes is the
// on-disk size of every checkpoint tensor; the non-routed footprint (attention, norms, indexer,
// shared experts, embeddings, head) is that total minus the tier's routed bytes. freeVRAMBytes is
// the device's free memory at load. It returns installed=false with no error when
// FAK_V41_STATIC_PLACEMENT is unset. log receives one summary line (nil discards).
func (m *Model) InstallV41StaticPlacement(be compute.Backend, checkpointBytes, freeVRAMBytes int64, log io.Writer) (summary V41StaticPlacementSummary, installed bool, err error) {
	if !V41StaticPlacementEnabled() {
		return V41StaticPlacementSummary{}, false, nil
	}
	if log == nil {
		log = io.Discard
	}
	if m == nil || m.expertCheckpoint == nil {
		return V41StaticPlacementSummary{}, false, fmt.Errorf("%w: no expert checkpoint tier to place", ErrV41StaticPlacement)
	}
	if be == nil {
		return V41StaticPlacementSummary{}, false, fmt.Errorf("%w: no device backend for the static pin set", ErrV41StaticPlacement)
	}
	start := time.Now()
	t := m.expertCheckpoint
	ids, layerBytes := t.ExpertLayerBytes()
	layers := make([]V41StaticLayerBytes, len(ids))
	for i := range ids {
		layers[i] = V41StaticLayerBytes{Layer: ids[i], Bytes: layerBytes[i]}
	}
	var routedBytes int64
	for _, b := range layerBytes {
		routedBytes += b
	}
	if checkpointBytes < routedBytes {
		return V41StaticPlacementSummary{}, false, fmt.Errorf("%w: checkpoint bytes %d below routed tier bytes %d", ErrV41StaticPlacement, checkpointBytes, routedBytes)
	}
	placement, err := v41HybridLoadPlacement(layers, checkpointBytes-routedBytes, freeVRAMBytes, v41StaticKVReserveBytes, nil)
	if err != nil {
		return V41StaticPlacementSummary{}, false, err
	}
	preload, err := V41StaticPreload(t, placement, nil)
	if err != nil {
		return V41StaticPlacementSummary{}, false, err
	}
	sh, err := m.EnableSharedExpertRing(be)
	if err != nil {
		return V41StaticPlacementSummary{}, false, fmt.Errorf("%w: device ring: %w", ErrV41StaticPlacement, err)
	}
	pin, err := v41StaticPinDeviceLayers(sh.ring, t, placement)
	if err != nil {
		return V41StaticPlacementSummary{}, false, err
	}
	// Hot-expert residency (ticket ds41-hot-expert-residency-20261202): size the pin set from the
	// heat counters and the VRAM left after the device layers. The pin set is installed empty until
	// a device dispatcher for host-layer hot experts is bound (bindV41HotDevice); until then no host
	// layer is split and the expected bytes below are the plan, not a measurement.
	// Persist the counters of the previous install before the heat file is read back. Dumping
	// first means a same-process re-install sizes residency from the counts it just persisted
	// instead of stale file contents. A failed dump is logged, not fatal: the counts are advisory.
	if err := m.DumpV41ExpertHeat(); err != nil {
		fmt.Fprintf(log, "v41 expert heat dump refused: %v\n", err)
	}
	heat, err := v41ExpertHeatFromEnv()
	if err != nil {
		return V41StaticPlacementSummary{}, false, fmt.Errorf("%w: heat file: %w", ErrV41StaticPlacement, err)
	}
	layerBytesByID := make(map[int]int64, len(ids))
	for i := range ids {
		layerBytesByID[ids[i]] = layerBytes[i]
	}
	residency, err := ComputeV41HotResidency(V41HotResidencyInput{
		Placement:    placement,
		Heat:         heat.Snapshot(),
		LayerBytes:   layerBytesByID,
		NumExperts:   m.Cfg.NumExperts,
		TopK:         m.Cfg.NumExpertsPerTok,
		PrefillPanel: v41PrefillPanelOn(),
	})
	if err != nil {
		return V41StaticPlacementSummary{}, false, err
	}
	// Free the previous install's device tables before its state is dropped; they address pinned residents.
	m.v41ReleaseDeviceQ8()
	m.v41Hybrid = newV41HybridServeState(placement, m.v41HybridHostKernel())
	m.v41Hybrid.heat = heat
	if err := m.v41InstallDeviceQ8(be, sh.ring, placement); err != nil {
		m.v41ReleaseDeviceQ8()
		m.v41Hybrid = nil
		return V41StaticPlacementSummary{}, false, err
	}
	summary = V41StaticPlacementSummary{Placement: placement, Preload: preload, Pin: pin, Seconds: time.Since(start).Seconds()}
	fmt.Fprintf(log, "v41 static placement: device_layers=%d host_layers=%d device_bytes=%d host_bytes=%d preload_s=%.3f pinned=%d\n",
		len(placement.DeviceLayers), len(placement.HostLayers), placement.DeviceRoutedBytes, placement.HostRoutedBytes, preload.Seconds, pin.Pinned)
	logV41HotResidency(log, residency)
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
