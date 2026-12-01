package main

import (
	"fmt"
	"os"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/ggufload"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
)

// serve_ncpumoe_graded.go — the GRADED `--n-cpu-moe` placement on the streamed cpu-offload arm
// (ds41 G4 ncpumoe grading).
//
// The ungraded streamed arm pays for the whole expert bulk through one host budget and one device
// ring whose sizes come from a bound the loader derives, so nothing ties the number of spilled MoE
// layers to what the device actually holds. With --n-cpu-moe N|auto set on that arm, this file
// resolves the placement BEFORE the load from the checkpoint's own per-layer expert bytes
// (ExpertCheckpointTier.ExpertLayerBytes, index only, no payload IO) and then loads with:
//
//   - WithStreamedExperts(spilled bytes): the host pool is charged for the spilled layers exactly,
//     so the host-peak admission charges what is actually retained in RAM;
//   - WithSpilledExpertLayers(first N layers): only the spilled layers are host-retained; the rest
//     stream through the tier into the device ring;
//   - WithStreamedExpertDeviceRing(RingBytes): the tier's declared device ring and the session's
//     ExpertRingBytes come from the SAME plan figure, so the tier's equality check holds by
//     construction;
//   - a bounded streamed-dense working set appended directly, so the bounded admission does not
//     depend on FAK_STREAM_Q4K=1.
//
// The resolved plan is installed on the loaded model (SetExpertSpillPlacement) so the in-kernel
// planner's SetExpertSpill consumes it instead of re-sizing against resident stores the streamed
// arm never materializes. Ungraded serves never reach this file's effects: with no grade set it
// returns no plan and no options.

// serveNCPUMoEDeviceHeadroom is the device reserve the graded sizing holds back, the same reserve the
// device preflight uses (serveGGUFDeviceHeadroom), so the two admissions agree.
const serveNCPUMoEDeviceHeadroom = serveGGUFDeviceHeadroom

// serveNCPUMoEDeviceBudget is the device byte budget the resident remainder must fit: FREE device
// memory less the headroom. Total is refused as a stand-in because it would count the bytes the
// CUDA context and any co-tenant already hold. Returns 0 when the backend cannot report capacity.
func serveNCPUMoEDeviceBudget(be compute.Backend) int64 {
	if be == nil {
		return 0
	}
	total, free, known := compute.DeviceMemoryInfo(be)
	if !known {
		return 0
	}
	avail := free
	if avail < 0 {
		avail = total
	}
	if avail <= 0 {
		return 0
	}
	return int64(float64(avail) * (1 - serveNCPUMoEDeviceHeadroom))
}

// serveNCPUMoEGraded resolves the graded placement for a streamed checkpoint and returns the plan
// plus the load options that realize it. It returns (nil, nil, nil) when no grade is set, or when the
// ambient grade does not parse (the planner's env door logs that refusal and serves ungraded), so an
// unset knob leaves the load byte-for-byte unchanged.
//
// It refuses, with the typed model error, when the remainder does not fit the measured device budget
// or when no ring remains for the resident layers. Those refusals run before the multi-minute load.
//
// deviceOverride is the caller's injected device fit (the same pointer the device gate reads), so the
// context rows are sized against the same device window the gate judges on a discrete device.
func serveNCPUMoEGraded(ggufPath string, be compute.Backend, ranks, contextBudgetTokens int, hostFit serveFitBudget, deviceOverride *serveFitBudget) (*fakmodel.ExpertSpillPlacement, []ggufload.Q4KLoadOption, error) {
	n, set, perr := agent.ParseExpertSpillGrade(os.Getenv(agent.ExpertSpillEnv))
	if perr != nil || !set {
		return nil, nil, nil
	}
	if be == nil {
		return nil, nil, fmt.Errorf("fak serve: --%s needs a device backend to size the graded placement against measured device memory", serveNCPUMoEFlag)
	}
	ws, err := ggufload.OpenWeights(ggufPath)
	if err != nil {
		return nil, nil, fmt.Errorf("fak serve: --%s: open checkpoint: %w", serveNCPUMoEFlag, err)
	}
	defer ws.Close()
	layers, layerBytes, err := ws.StreamedExpertLayerBytes()
	if err != nil {
		return nil, nil, fmt.Errorf("fak serve: --%s: checkpoint expert index: %w", serveNCPUMoEFlag, err)
	}
	if len(layers) == 0 {
		return nil, nil, fmt.Errorf("fak serve: --%s: this checkpoint has no streamed routed-expert layers to spill", serveNCPUMoEFlag)
	}
	// The dense device side is the streamed plan's device total: the routed experts are host-scoped or
	// ring-bounded, so they are not part of it. The context rows follow the device gate's rule
	// (fitServeStreamedCPUOffloadPathOnDevice): on a DISCRETE device they are sized against the device
	// window, on a shared pool against the host window, so the graded base and the gate agree.
	sharedPool := ggufload.BackendSharesHostRAM(be)
	contextFit := hostFit
	if !sharedPool {
		contextFit = serveDeviceFitBudgetFromReported(be, deviceOverride)
	}
	// The bounds fold the NET-of-reserve host fit, exactly as the ungraded streamed arm does (G5), so
	// the admitted dense working set leaves the forward-transient scratch its headroom.
	netFit := serveFitNetOfReserve(hostFit, serveStreamedHostReserve(ws))
	plan, _, err := serveStreamedCPUOffloadPlanForAperture(ws, be, ranks, contextBudgetTokens, hostFit, contextFit, sharedPool, serveSplitAperture(be))
	if err != nil {
		return nil, nil, err
	}
	budget := serveNCPUMoEDeviceBudget(be)
	if budget <= 0 {
		return nil, nil, fmt.Errorf("fak serve: --%s auto/explicit sizing needs a measurable device budget, but backend %s reports none", serveNCPUMoEFlag, be.Name())
	}
	p, err := fakmodel.NewGradedExpertSpillPlacement(layers, layerBytes, plan.DeviceTotal(), budget, n)
	if err != nil {
		return nil, nil, fmt.Errorf("fak serve: --%s: %w", serveNCPUMoEFlag, err)
	}
	spilledBytes := p.Fit.HostSpillBytes
	denseBound := serveStreamedDenseQ4KWorkingSetBound(netFit)
	if combined := serveCombinedStreamedDenseResidentBound(netFit, spilledBytes); combined < denseBound {
		denseBound = combined
	}
	opts := serveNCPUMoEGradedLoadOptions(p, denseBound)
	fmt.Fprintf(os.Stderr, "fak serve: --%s graded placement: spill %d of %d MoE layers to host (%d MiB), device-resident %d MiB, expert ring %d MiB, fits=%v\n",
		serveNCPUMoEFlag, p.Fit.SpillLayers, p.Budget.MoELayers, spilledBytes>>20, p.Fit.DeviceResidentBytes>>20, p.RingBytes>>20, p.Fit.Fits)
	return &p, opts, nil
}

// serveNCPUMoEGradedLoadOptions is the pure core of the graded load: the option list a resolved
// placement realizes. Host retention is charged for the spilled layers exactly (WithStreamedExperts),
// only those layers are host-retained (WithSpilledExpertLayers), the device ring is the plan's
// resident-side ring, and denseBound is the bounded streamed-dense working set.
func serveNCPUMoEGradedLoadOptions(p fakmodel.ExpertSpillPlacement, denseBound int64) []ggufload.Q4KLoadOption {
	return []ggufload.Q4KLoadOption{
		ggufload.WithStreamedExperts(p.Fit.HostSpillBytes),
		ggufload.WithStreamedExpertDeviceRing(p.RingBytes),
		ggufload.WithSpilledExpertLayers(p.SpilledLayerOrdinals()),
		ggufload.WithStreamedDenseQ4KWorkingSet(denseBound),
	}
}
