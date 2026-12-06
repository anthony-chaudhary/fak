package main

import (
	"errors"
	"fmt"
	"io"
	"os"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/ggufload"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
)

func fitServeGGUFOnDevice(ws *ggufload.WeightSource, be compute.Backend, f32Resident bool, contextBudgetTokens, gpuLayers int) error {
	if ws == nil || be == nil {
		return nil
	}
	plan, err := serveGGUFMemoryPlan(ws, f32Resident, contextBudgetTokens, serveDeviceFitBudget(be))
	if err != nil {
		return err
	}
	plan = applyDeviceWeightBudget(applyDenseGPULayerSplit(plan, ws, gpuLayers), be)
	return compute.RefuseMemoryPlanIfTooBig(be, plan, serveGGUFDeviceHeadroom)
}

func fitServeGGUFCPUOffloadOnDevice(ws *ggufload.WeightSource, be compute.Backend, ranks, contextBudgetTokens int) error {
	if ws == nil || be == nil {
		return nil
	}
	plan, err := serveGGUFCPUOffloadMemoryPlan(ws, ranks, contextBudgetTokens, serveDeviceFitBudget(be))
	if err != nil {
		return err
	}
	return compute.RefuseMemoryPlanIfTooBig(be, plan, serveGGUFDeviceHeadroom)
}

func resolveHostServeLoadArm(ws *ggufload.WeightSource, f32Resident, cpuOffloadExperts bool) serveLoadArm {
	if f32Resident {
		return serveLoadArmF32
	}
	if ws == nil {
		return serveLoadArmQuantProfileQ8
	}
	if cpuOffloadExperts {
		if ok, err := serveArtifactCPUOffloadExperts(ws); ok && err == nil {
			return serveLoadArmCPUOffloadExperts
		}
	}
	quant := ggufload.ClassifyTensorQuant(ws.File.Tensors)
	if servePQ2Artifact(quant) && os.Getenv("FAK_Q4K") != "0" {
		return serveLoadArmResidentQ4K
	}
	if (quant.Q4KResident || quant.Recipe == "UD-Q2_K_XL") && (serveDeviceResidentQ4K(nil) || (os.Getenv("FAK_Q4K") != "" && os.Getenv("FAK_Q4K") != "0")) {
		return serveLoadArmResidentQ4K
	}
	return serveLoadArmQuantProfileQ8
}

func resolveDeviceServeLoadArm(ws *ggufload.WeightSource, be compute.Backend, f32Resident, cpuOffloadExperts bool) serveLoadArm {
	if f32Resident {
		return serveLoadArmF32
	}
	if be == nil {
		return resolveHostServeLoadArm(ws, false, cpuOffloadExperts)
	}
	if ws == nil {
		return serveLoadArmResidentQ4K
	}
	if cpuOffloadExperts {
		if ok, err := serveArtifactCPUOffloadExperts(ws); ok && err == nil {
			return serveLoadArmCPUOffloadExperts
		}
	}
	quant := ggufload.ClassifyTensorQuant(ws.File.Tensors)
	if serveArtifactResidentQ4K(be, quant) {
		return serveLoadArmResidentQ4K
	}
	if be.Caps().UploadDtype {
		return serveLoadArmQuantProfileQ8
	}
	return serveLoadArmF32
}

func serveNativeContextSizingInputs(ws *ggufload.WeightSource, be compute.Backend, cpuOffloadExperts, useMetal bool, ranks, gpuLayers int, ggufPath ...string) (compute.MemoryPlan, serveFitBudget, error) {
	if ws == nil {
		return nil, serveFitBudget{}, nil
	}
	if be != nil && cpuOffloadExperts {
		if ok, err := serveArtifactCPUOffloadExperts(ws); ok && err == nil {
			devFit := serveDeviceFitBudget(be)
			hostFit := serveStreamedHostFit(be, &devFit)
			if plan, streamed := serveCPUOffloadSizingStreamedPlan(ws, be, max(ranks, 1), hostFit); streamed {
				return plan, devFit, nil
			}
			opts := serveQ4KFitOptions("", ws, be, serveLoadArmCPUOffloadExperts, devFit)
			var weights compute.MemoryPlan
			var perr error
			if bound, bounded := serveBoundedDenseWorkingSetBound(opts); bounded {
				bound = serveCPUOffloadSizingDenseBound(ws, be, devFit, bound)
				weights, perr = ws.EstimateCPUOffloadExpertsBoundedDenseMemoryPlan(max(ranks, 1), bound)
			} else {
				weights, perr = ws.EstimateCPUOffloadExpertsExpertParallelMemoryPlan(max(ranks, 1))
			}
			return weights, devFit, perr
		}
	}
	path := ""
	if len(ggufPath) > 0 {
		path = ggufPath[0]
	}
	arm := resolveServeNativeContextLoadArm(ws, be, cpuOffloadExperts, useMetal)
	if be != nil {
		if ranks > 1 && arm == serveLoadArmResidentQ4K {
			weights, err := ws.EstimateExpertParallelLoadMemoryPlan(ranks)
			return weights, serveExpertParallelDeviceFitBudget(be), err
		}
		fit := serveDeviceFitBudget(be)
		fit.DenseGPULayers = gpuLayers
		weights, err := serveGGUFWeightMemoryPlanForArm(ws, arm, serveQ4KFitOptions(path, ws, be, arm, fit)...)
		return applyDeviceWeightBudget(applyDenseGPULayerSplit(weights, ws, gpuLayers), be), fit, err
	}
	fit := serveHostFitBudget()
	weights, err := serveGGUFWeightMemoryPlanForArm(ws, arm, serveQ4KFitOptions(path, ws, nil, arm, fit)...)
	return weights, fit, err
}

func resolveServeNativeContextLoadArm(ws *ggufload.WeightSource, be compute.Backend, cpuOffloadExperts, useMetal bool) serveLoadArm {
	if be != nil {
		return resolveDeviceServeLoadArm(ws, be, false, cpuOffloadExperts)
	}
	if useMetal {
		return resolveMetalServeLoadArm(ws)
	}
	return resolveHostServeLoadArm(ws, false, cpuOffloadExperts)
}

func serveGGUFMemoryPlanForArm(ws *ggufload.WeightSource, arm serveLoadArm, contextBudgetTokens int, fit serveFitBudget, q4kOpts ...ggufload.Q4KLoadOption) (compute.MemoryPlan, error) {
	if ws == nil {
		return nil, nil
	}
	weights, err := serveGGUFWeightMemoryPlanForArm(ws, arm, q4kOpts...)
	if err != nil {
		return nil, err
	}
	return appendServeGGUFDevicePlan(ws, nil, weights, contextBudgetTokens, fit), nil
}

func serveGGUFWeightMemoryPlanForArm(ws *ggufload.WeightSource, arm serveLoadArm, q4kOpts ...ggufload.Q4KLoadOption) (compute.MemoryPlan, error) {
	if ws == nil {
		return nil, nil
	}
	switch arm {
	case serveLoadArmF32:
		return ws.EstimateF32LoadMemoryPlan()
	case serveLoadArmQuantProfileQ8:
		return ws.EstimateQ8LoadMemoryPlan()
	case serveLoadArmCPUOffloadExperts:
		if bound, ok := serveBoundedDenseWorkingSetBound(q4kOpts); ok {
			return ws.EstimateCPUOffloadExpertsBoundedDenseMemoryPlan(1, bound)
		}
		return ws.EstimateCPUOffloadExpertsMemoryPlan()
	case serveLoadArmResidentQ4K:
		plan, err := ws.EstimateQ4KLoadMemoryPlan(q4kOpts...)
		if errors.Is(err, ggufload.ErrQ4KLoadEstimateUnsupported) {
			return ws.EstimateLoadMemoryPlan()
		}
		if err != nil {
			return nil, fmt.Errorf("resident-Q4K weight admission: %w", err)
		}
		return plan, nil
	default:
		return nil, fmt.Errorf("unknown native weight load arm %q", arm)
	}
}

func serveQ4KFitOptions(path string, ws *ggufload.WeightSource, be compute.Backend, arm serveLoadArm, fit serveFitBudget) []ggufload.Q4KLoadOption {
	if arm == serveLoadArmCPUOffloadExperts {
		return serveCPUOffloadBoundedDenseOptions(be, fit)
	}
	if arm != serveLoadArmResidentQ4K || ws == nil {
		return nil
	}
	opts := serveResidentQ4KLoadOptions(be, path, true, ggufload.ClassifyTensorQuant(ws.File.Tensors))
	if os.Getenv("FAK_STREAM_Q4K") == "1" || os.Getenv("FAK_METAL_STREAM_Q4K") == "1" {
		hostFit := serveStreamedHostFit(be, &fit)
		if hostFit.avail() <= 0 {
			opts = append(opts, ggufload.WithStreamedDenseQ4K(true))
			return opts
		}
		opts = append(opts, ggufload.WithStreamedDenseQ4KWorkingSet(serveStreamedDenseQ4KWorkingSetBound(hostFit)))
	}
	return opts
}

func serveCPUOffloadBoundedDenseOptions(be compute.Backend, fit serveFitBudget) []ggufload.Q4KLoadOption {
	if os.Getenv("FAK_STREAM_Q4K") != "1" && os.Getenv("FAK_METAL_STREAM_Q4K") != "1" {
		return nil
	}
	return []ggufload.Q4KLoadOption{
		ggufload.WithStreamedDenseQ4KWorkingSet(serveStreamedDenseQ4KWorkingSetBound(serveStreamedHostFit(be, &fit))),
	}
}

func serveCPUOffloadSizingStreamedPlan(ws *ggufload.WeightSource, be compute.Backend, ranks int, hostFit serveFitBudget) (compute.MemoryPlan, bool) {
	if ws == nil {
		return nil, false
	}
	_, streamed, selected, err := serveStreamedCPUOffloadCorePlan(ws, be, max(ranks, 1), 0, hostFit, ggufload.BackendSharesHostRAM(be), serveSplitAperture(be))
	if err != nil || !selected {
		return nil, false
	}
	if cfg, cerr := ws.File.Config(); cerr == nil {
		streamed = appendServeV41TransientCharge(streamed, cfg, serveV41TransientCacheBudget(ws))
	}
	return streamed, true
}

func serveCPUOffloadSizingDenseBound(ws *ggufload.WeightSource, be compute.Backend, fit serveFitBudget, declared int64) int64 {
	if declared <= 0 || ws == nil {
		return declared
	}
	hostFit := serveStreamedHostFit(be, &fit)
	if hostFit.avail() <= 0 {
		return declared
	}
	sharedPool := ggufload.BackendSharesHostRAM(be)
	splitAperture := serveSplitAperture(be)
	plan, streamed, err := serveStreamedCPUOffloadPlanForAperture(ws, be, 1, 0, hostFit, hostFit, sharedPool, splitAperture)
	if err != nil || !streamed {
		return declared
	}
	netFit := serveFitNetOfReserve(hostFit, serveStreamedHostReserve(ws))
	expertBound := serveCPUOffloadStreamedResidentBoundForAperture(netFit, plan.DeviceTotal(), sharedPool, splitAperture)
	if combined := serveCombinedStreamedDenseResidentBound(netFit, expertBound); combined < declared {
		return combined
	}
	return declared
}

func serveGGUFMemoryPlan(ws *ggufload.WeightSource, f32Resident bool, contextBudgetTokens int, fit serveFitBudget) (compute.MemoryPlan, error) {
	arm := serveLoadArmResidentQ4K
	if f32Resident {
		arm = serveLoadArmF32
	}
	return serveGGUFMemoryPlanForArm(ws, arm, contextBudgetTokens, fit, serveQ4KFitOptions("", ws, nil, arm, fit)...)
}

func serveGGUFCPUOffloadMemoryPlan(ws *ggufload.WeightSource, ranks, contextBudgetTokens int, fit serveFitBudget, q4kOpts ...ggufload.Q4KLoadOption) (compute.MemoryPlan, error) {
	if ws == nil {
		return nil, nil
	}
	var plan compute.MemoryPlan
	var err error
	if bound, ok := serveBoundedDenseWorkingSetBound(q4kOpts); ok {
		plan, err = ws.EstimateCPUOffloadExpertsBoundedDenseMemoryPlan(ranks, bound)
	} else {
		plan, err = ws.EstimateCPUOffloadExpertsExpertParallelMemoryPlan(ranks)
	}
	if err != nil {
		return nil, err
	}
	return appendServeGGUFDevicePlan(ws, nil, plan, contextBudgetTokens, fit), nil
}

func serveBoundedDenseWorkingSetBound(opts []ggufload.Q4KLoadOption) (int64, bool) {
	if len(opts) == 0 {
		return 0, false
	}
	eff := ggufload.ApplyQ4KLoadOptions(opts)
	if !eff.StreamedDenseBounded {
		return 0, false
	}
	return eff.StreamedDenseBytes, true
}

func appendServeGGUFDevicePlan(ws *ggufload.WeightSource, be compute.Backend, plan compute.MemoryPlan, contextBudgetTokens int, fit serveFitBudget) compute.MemoryPlan {
	cfg, err := ws.File.Config()
	if err != nil {
		return plan
	}
	plan = appendServeV41TransientCharge(plan, cfg, serveV41TransientCacheBudget(ws))
	avail := fit.avail()
	csc := cfg.ContextSizeConfigWithPrecision(serveKVPrecision())
	csc.PoolSharedWithHost = ggufload.BackendSharesHostRAM(be)
	tokens, ctxPlan := compute.AutoSizeContextPlan(csc, plan, avail, serveContextTokenOverride(contextBudgetTokens))
	logServeAutoSizedContext(csc, plan, fit, avail, contextBudgetTokens, tokens)
	return append(plan, ctxPlan...)
}

func logServeExplicitContextClamp(w io.Writer, csc compute.ContextSizeConfig, weights compute.MemoryPlan, fit serveFitBudget, avail int64, requested, resolved int) {
	if requested <= 0 || avail <= 0 || csc.MaxContext <= 0 || resolved >= requested {
		return
	}
	fitted := compute.LargestFittingContextTokens(csc, weights, avail)
	if resolved != fitted {
		return
	}
	weightScoped := weights.DeviceTotal()
	if csc.PoolSharedWithHost {
		weightScoped = weights.Total()
	}
	fmt.Fprintf(w,
		"fak: native context sizing clamped requested=%d resolved=%d fitted_bound=%d source=explicit (kv=%s, weights=%s, fit_budget=%s, headroom=%s)\n",
		requested, resolved, fitted, bytesText(uint64(max(csc.KVBytes(resolved), 0))), bytesText(uint64(max(weightScoped, 0))),
		bytesText(uint64(avail)), bytesText(uint64(max(fit.Base-avail, 0))))
}

func logServeAutoSizedContext(csc compute.ContextSizeConfig, weights compute.MemoryPlan, fit serveFitBudget, avail int64, contextBudgetTokens, tokens int) {
	if contextBudgetTokens > 0 || avail <= 0 || csc.MaxContext <= 0 || tokens >= csc.MaxContext {
		return
	}
	kv := compute.EstimateKVStoreBytes(csc.KV, tokens)
	headroom := fit.Base - avail
	if headroom < 0 {
		headroom = 0
	}
	fmt.Fprintf(os.Stderr,
		"fak: auto-sized context to %d tokens (kv=%s, weights=%s, headroom=%s) Ã¢â‚¬â€ --native-context-tokens=0 selected auto sizing; the model's full %d-token window would overflow the %s fit budget\n",
		tokens, bytesText(uint64(max(kv, 0))), bytesText(uint64(max(weights.DeviceTotal(), 0))),
		bytesText(uint64(headroom)), csc.MaxContext, bytesText(uint64(max(avail, 0))))
}

func serveContextTokenOverride(contextBudgetTokens int) int {
	if contextBudgetTokens > 0 {
		return contextBudgetTokens
	}
	return -1
}

func fitServeGGUFPathOnHost(ggufPath string, f32Resident bool, contextBudgetTokens int, fit *serveFitBudget) error {
	total, free, known := compute.HostSystemMemoryInfo()
	return fitServeGGUFPathOnReportedHost(ggufPath, f32Resident, contextBudgetTokens, total, free, known, fit)
}

func fitServeGGUFPathOnHostForArm(ggufPath string, arm serveLoadArm, contextBudgetTokens int, fit *serveFitBudget) error {
	total, free, known := compute.HostSystemMemoryInfo()
	return fitServeGGUFPathOnReportedHostForArm(ggufPath, arm, contextBudgetTokens, total, free, known, fit)
}

func fitServeGGUFPathOnReportedHostForArm(ggufPath string, arm serveLoadArm, contextBudgetTokens int, total, free int64, known bool, override *serveFitBudget) error {
	if ggufPath == "" {
		return nil
	}
	fit := serveHostFitBudgetFromReported(total, free, known, override)
	plan, err := withGGUFWeights(ggufPath, func(ws *ggufload.WeightSource) (compute.MemoryPlan, error) {
		return serveGGUFMemoryPlanForArm(ws, arm, contextBudgetTokens, fit, serveQ4KFitOptions(ggufPath, ws, nil, arm, fit)...)
	})
	if err != nil {
		return err
	}
	return refuseHostPlanAgainstFit(plan, fit)
}

func fitServeGGUFPathOnReportedHost(ggufPath string, f32Resident bool, contextBudgetTokens int, total, free int64, known bool, override *serveFitBudget) error {
	if ggufPath == "" {
		return nil
	}
	fit := serveHostFitBudgetFromReported(total, free, known, override)
	plan, err := withGGUFWeights(ggufPath, func(ws *ggufload.WeightSource) (compute.MemoryPlan, error) {
		arm := resolveHostServeLoadArm(ws, f32Resident, false)
		return serveGGUFMemoryPlanForArm(ws, arm, contextBudgetTokens, fit, serveQ4KFitOptions(ggufPath, ws, nil, arm, fit)...)
	})
	if err != nil {
		return err
	}
	return refuseHostPlanAgainstFit(plan, fit)
}

func refuseIfTooBigOnDevice(plan compute.MemoryPlan, err error, be compute.Backend, override *serveFitBudget) (compute.MemoryPlan, error) {
	if err != nil {
		return nil, err
	}
	if be == nil {
		return plan, nil
	}
	var admitErr error
	if override != nil {
		plan, admitErr = refuseDevicePlanAgainstFit(be, plan, *override)
	} else {
		admitErr = compute.RefuseMemoryPlanIfTooBig(be, plan, serveGGUFDeviceHeadroom)
	}
	if admitErr != nil {
		return plan, serveAttachSuggestedArms(admitErr, plan, be)
	}
	if unifiedErr := ggufload.RefuseUnifiedHostResidencyIfTooBig(plan, be, serveGGUFDeviceHeadroom); unifiedErr != nil {
		return plan, serveAttachSuggestedArms(unifiedErr, plan, be)
	}
	return plan, nil
}

const (
	serveFitSuggestedArmStreamedExperts  = "streamed-experts"
	serveFitSuggestedArmHostPoolHeadroom = "host-pool-headroom"
	serveFitSuggestedArmStreamedDense    = "streamed-dense"
)

const (
	servePlanDetailHostExpertOffload         = "gguf-host-expert-offload"
	servePlanDetailHostExpertOffloadShard    = "gguf-host-expert-offload-shard"
	servePlanDetailHostExpertOffloadStreamed = "gguf-host-expert-offload-streamed"
)

func planChargesHostResidentRoutedSet(plan compute.MemoryPlan) int64 {
	var bytes int64
	for _, d := range plan {
		if d.Bytes <= 0 || d.ScopeOrDefault() != compute.MemoryScopeHost {
			continue
		}
		if d.Detail == servePlanDetailHostExpertOffload || d.Detail == servePlanDetailHostExpertOffloadShard {
			bytes += d.Bytes
		}
	}
	return bytes
}

func serveSuggestedFitArms(fe *compute.FitError, plan compute.MemoryPlan, be compute.Backend) []string {
	if fe == nil || fe.Verdict != compute.FitTooBig {
		return nil
	}
	switch fe.Scope {
	case compute.MemoryScopeHost:
		if shortfall := fe.Want - fe.Avail; shortfall > 0 && planChargesHostResidentRoutedSet(plan) >= shortfall {
			return []string{serveFitSuggestedArmStreamedExperts}
		}
		return nil
	case compute.MemoryScopeDevice:
		total, free, known := compute.HostMemoryInfo(be)
		if !known {
			total, free, known = compute.HostSystemMemoryInfo()
		}
		base := serveFitBudgetBase(total, free, known)
		if base <= 0 {
			return nil
		}
		spare := compute.BudgetAfterHeadroom(base, serveGGUFHostHeadroom) - plan.HostTotal()
		if spare > 0 && spare >= fe.Want-fe.Avail {
			return []string{serveFitSuggestedArmHostPoolHeadroom}
		}
		return nil
	default:
		return nil
	}
}

func serveAttachSuggestedArms(err error, plan compute.MemoryPlan, be compute.Backend) error {
	if err == nil {
		return nil
	}
	var fe *compute.FitError
	if !errors.As(err, &fe) {
		return err
	}
	if fe.SuggestedArms == nil {
		fe.SuggestedArms = serveSuggestedFitArms(fe, plan, be)
	}
	return err
}

func withGGUFWeights(ggufPath string, plan func(*ggufload.WeightSource) (compute.MemoryPlan, error)) (compute.MemoryPlan, error) {
	if ggufPath == "" {
		return nil, nil
	}
	ws, err := ggufload.OpenWeights(ggufPath)
	if err != nil {
		return nil, err
	}
	defer ws.Close()
	return plan(ws)
}

func fitAndPlanServeGGUFPathOnDevice(ggufPath string, be compute.Backend, f32Resident bool, contextBudgetTokens int, override *serveFitBudget) (compute.MemoryPlan, error) {
	plan, err := withGGUFWeights(ggufPath, func(ws *ggufload.WeightSource) (compute.MemoryPlan, error) {
		return serveGGUFDeviceDemands(ws, ggufPath, be, f32Resident, contextBudgetTokens, override)
	})
	return refuseIfTooBigOnDevice(plan, err, be, override)
}

func serveGGUFDeviceDemands(ws *ggufload.WeightSource, ggufPath string, be compute.Backend, f32Resident bool, contextBudgetTokens int, override *serveFitBudget) (compute.MemoryPlan, error) {
	arm := resolveDeviceServeLoadArm(ws, be, f32Resident, false)
	fit := serveDeviceFitBudgetFromReported(be, override)
	plan, err := serveGGUFMemoryPlanForArm(ws, arm, contextBudgetTokens, fit, serveQ4KFitOptions(ggufPath, ws, be, arm, fit)...)
	if err != nil {
		return nil, err
	}
	return applyDeviceWeightBudget(applyDenseGPULayerSplit(plan, ws, fit.DenseGPULayers), be), nil
}

func fitAndPlanServeGGUFCPUOffloadPathOnDevice(ggufPath string, be compute.Backend, ranks, contextBudgetTokens int, override *serveFitBudget) (compute.MemoryPlan, error) {
	devFit := serveDeviceFitBudgetFromReported(be, override)
	opts := serveQ4KFitOptions(ggufPath, nil, be, serveLoadArmCPUOffloadExperts, devFit)
	plan, err := serveGGUFCPUOffloadPathMemoryPlan(ggufPath, ranks, contextBudgetTokens, devFit, opts...)
	return refuseIfTooBigOnDevice(plan, err, be, override)
}

func serveGGUFCPUOffloadPathMemoryPlan(ggufPath string, ranks, contextBudgetTokens int, fit serveFitBudget, q4kOpts ...ggufload.Q4KLoadOption) (compute.MemoryPlan, error) {
	return withGGUFWeights(ggufPath, func(ws *ggufload.WeightSource) (compute.MemoryPlan, error) {
		return serveGGUFCPUOffloadMemoryPlan(ws, ranks, contextBudgetTokens, fit, q4kOpts...)
	})
}

const serveV41TransientDetail = "v41-forward-transient-scratch"

func appendServeV41TransientCharge(plan compute.MemoryPlan, cfg fakmodel.Config, cacheBudget int64) compute.MemoryPlan {
	for _, d := range plan {
		if d.Detail == serveV41TransientDetail {
			return plan
		}
	}
	tb := cfg.V41TransientResidentBytes(cacheBudget)
	if tb <= 0 {
		return plan
	}
	return append(plan, compute.MemoryDemand{
		Class:  compute.MemoryScratchpad,
		Bytes:  tb,
		Detail: serveV41TransientDetail,
		Scope:  compute.MemoryScopeHost,
		DType:  "f32",
	})
}

func serveV41TransientCacheBudget(ws *ggufload.WeightSource) int64 {
	if !serveStreamedExpertsCapable(ws) {
		return 0
	}
	return fakmodel.V41ExpertLayerCacheDefaultBytes
}

func serveStreamedExpertsCapable(ws *ggufload.WeightSource) bool {
	if ws == nil {
		return false
	}
	shards, err := ws.FusedExpertTensors()
	return err == nil && len(shards) > 0
}
