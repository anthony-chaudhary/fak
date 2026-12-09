// serve_compute.go holds the serve compute-resolution stage: whether this
// process executes the model at all (proxy-only), which device plane decodes
// (backend, Metal, KV precision), the expert-/tensor-parallel rank plan, and the
// native context window sized from GGUF metadata before any tensor payload loads.
package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/compute"
	computestrix "github.com/anthony-chaudhary/fak/internal/compute/strix"
	"github.com/anthony-chaudhary/fak/internal/gateway"
	"github.com/anthony-chaudhary/fak/internal/ggufload"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
)

// proxyOnlyCompute separates upstream planning from this process's model execution.
// A local source or an explicit compute choice keeps the existing device admission.
func (rt *serveRuntime) proxyOnlyCompute(sf *serveFlags, getenv func(string) string) (bool, error) {
	if rt == nil || sf == nil || getenv == nil || sf.baseURL == nil || sf.ggufPath == nil || sf.tokPath == nil || sf.engineID == nil {
		return false, errors.New("serve: proxy compute selection lacks parsed flags")
	}
	proxy, err := gateway.HasProxyUpstream(gateway.Config{BaseURL: *sf.baseURL, ReplicaBaseURLs: sf.replicaBaseURLs.Values()})
	if err != nil || !proxy {
		return false, err
	}
	if *sf.ggufPath != "" || *sf.tokPath != "" || rt.inKernelModel != nil || rt.inKernelTok != nil || rt.chatBackend != nil || rt.useMetal || rt.requireDeviceExecution || rt.ep.sharded || strings.TrimSpace(*sf.engineID) != "mock" {
		return false, nil
	}
	for _, name := range []string{
		"backend", "metal", "gpu-layers", "native-gpu-layers", "cpu-offload-experts", "n-cpu-moe", serveExpertRingBytesFlag,
		"expert-parallel", "tensor-parallel", "cuda-graph", "native-context-tokens", "native-admission-token-budget",
		"native-compact-history-budget", nativeQwenQ4KPrefillChunkFlag, "native-qwen35-metal-gdn-sequence",
		"native-q4k-gateup-slab", "native-v41-prefill-sum-readback", "qwen35-split-prefill", "native-v41-engram-lookahead", "kv-precision", "native-prefix-profile", "vulkan-q4k-profile", "vulkan-stage-q4k",
	} {
		if sf.isExplicitFlag(name) {
			return false, nil
		}
	}
	for _, name := range []string{"FAK_BACKEND", "FAK_METAL", agent.ExpertSpillEnv, FakExpertRingBytesEnv, "FAK_EP_RANK", "FAK_EP_COORD_ADDR", "FAK_CUDA_GRAPH", "FAK_UP_KV_PRECISION"} {
		if strings.TrimSpace(getenv(name)) != "" {
			return false, nil
		}
	}
	// Parsed values may also come from the config file rather than explicit flags.
	if sf.backendName == nil || sf.metal == nil || sf.cpuOffloadExperts == nil || sf.nCPUMoE == nil || sf.expertParallel == nil || sf.tensorParallel == nil || sf.cudaGraph == nil || sf.nativeContextTokens == nil || sf.nativeGPULayers == nil {
		return false, errors.New("serve: proxy compute selection lacks compute flags")
	}
	if strings.TrimSpace(*sf.backendName) != "" || *sf.metal || *sf.cpuOffloadExperts || strings.TrimSpace(*sf.nCPUMoE) != "" || *sf.expertParallel != 1 || *sf.tensorParallel != 1 || *sf.cudaGraph || *sf.nativeContextTokens != 0 || *sf.nativeGPULayers != 0 {
		return false, nil
	}
	controls := []*bool{sf.nativeQwen35MetalGDNSequence, sf.nativeQ4KGateUpOutputSlab, sf.nativeV41PrefillSumReadback, sf.nativeV41EngramLookAhead, sf.vulkanQ4KProfile, sf.vulkanStageQ4K}
	for _, value := range controls {
		if value == nil {
			return false, errors.New("serve: proxy compute selection lacks native controls")
		}
		if *value {
			return false, nil
		}
	}
	if sf.kvPrecision == nil || sf.nativePrefixProfile == nil || sf.nativeQwenQ4KPrefillChunk == nil || sf.nativeCompactHistoryBudget == nil || sf.nativeAdmissionTokenBudget == nil {
		return false, errors.New("serve: proxy compute selection lacks native limits")
	}
	if strings.TrimSpace(*sf.kvPrecision) != "" || strings.TrimSpace(*sf.nativePrefixProfile) != "" || *sf.nativeQwenQ4KPrefillChunk != defaultNativeQwenQ4KPrefillChunk || *sf.nativeCompactHistoryBudget != 0 || *sf.nativeAdmissionTokenBudget != gateway.DefaultAdmissionPolicy().TokenBudget {
		return false, nil
	}
	return true, nil
}

// resolveCompute resolves the decode compute plane before any weights load: the
// optional device --backend, the Apple-Silicon Metal seam, the expert-/tensor-
// parallel rank plan with its device-collective gate, and the CUDA-graph flip.
// Every refusal exits 2 before a tensor byte is read.
func (rt *serveRuntime) resolveCompute(sf *serveFlags) {
	err := rt.resolveComputeWithEnv(sf, os.Getenv)
	if err == nil {
		return
	}
	var unavailable *serveBackendUnavailableError
	if errors.As(err, &unavailable) {
		writeBackendUnavailableBail(os.Stderr, "fak serve", unavailable.backendName)
	} else {
		fmt.Fprintln(os.Stderr, err)
	}
	os.Exit(2)
}

// resolveComputeWithEnv runs the compute decision steps in their load-bearing
// order. getenv covers the variables this stage reads itself; delegated
// resolvers (backend registry, EP rank) still read the process environment.
func (rt *serveRuntime) resolveComputeWithEnv(sf *serveFlags, getenv func(string) string) error {
	if err := rt.resolveExecutionPolicy(sf); err != nil {
		return err
	}
	policy := rt.executionPolicy
	proxyOnly, err := rt.selectProxyOnlyCompute(sf, getenv)
	if err != nil || proxyOnly {
		return err
	}
	// The device backend resolves BEFORE eager model loading, so a known device can
	// refuse an oversize GGUF from its header instead of OOMing during the load.
	chatBackend, err := resolveServeComputeBackend(*sf.backendName, policy)
	if err != nil {
		return err
	}
	halo, err := rt.admitServeHaloPlacement(sf, policy, chatBackend, getenv)
	if err != nil {
		return err
	}
	pq2Checkpoint := servePQ2CheckpointAt(*sf.ggufPath)
	if err := refuseServePQ2DeviceBackend(pq2Checkpoint, halo, chatBackend, getenv); err != nil {
		return err
	}
	if chatBackend != nil {
		rt.addStartupMessage(newServeStartupMessage("serve", "compute-backend", "info",
			fmt.Sprintf("in-kernel chat decode -> device backend %q", chatBackend.Name())))
		if fakmodel.ParkIdleWorkersForDevice(chatBackend.Name()) {
			fmt.Fprintf(os.Stderr, "pool: idle workers park (device backend %s; FAK_PAR_SPIN unset)\n", chatBackend.Name())
		}
	}
	if err := applyNativeControls(chatBackend, serveNativeControlConfig(sf)); err != nil {
		return fmt.Errorf("fak serve: %w", err)
	}
	useMetal, err := rt.resolveServeMetalPlane(sf, pq2Checkpoint, getenv)
	if err != nil {
		return err
	}
	if err := rt.resolveServeKVPlane(sf, chatBackend, useMetal, halo); err != nil {
		return err
	}
	ep, err := resolveServeRankPlan(*sf.expertParallel, *sf.tensorParallel, chatBackend)
	if err != nil {
		return err
	}
	// graphEnabled is consulted per token at GraphBegin, so this post-init flip
	// activates the wired HAL capture/replay path. No-op on a non-cuda build.
	if _, autoGraph := serveCUDABlackwellAutoGraph(sf.isExplicitFlag("cuda-graph"), *sf.cudaGraph, getenv, chatBackend); *sf.cudaGraph || autoGraph {
		compute.EnableCUDAGraph()
	}
	rt.chatBackend, rt.useMetal, rt.ep = chatBackend, useMetal, ep
	return nil
}

// selectProxyOnlyCompute reports whether an upstream planner owns model
// execution, recording that choice as the compute-backend startup message.
func (rt *serveRuntime) selectProxyOnlyCompute(sf *serveFlags, getenv func(string) string) (bool, error) {
	proxyOnly, err := rt.proxyOnlyCompute(sf, getenv)
	if err != nil {
		return false, fmt.Errorf("fak serve: %w", err)
	}
	if proxyOnly {
		rt.addStartupMessage(newServeStartupMessage("serve", "compute-backend", "info", "upstream planner owns model execution"))
	}
	return proxyOnly, nil
}

// serveBackendUnavailableError marks a --backend/FAK_BACKEND name this binary
// never registered; resolveCompute renders it as the structured bail.
type serveBackendUnavailableError struct {
	backendName string
	err         error
}

func (e *serveBackendUnavailableError) Error() string {
	return fmt.Sprintf("fak serve: backend %q unavailable: %v", e.backendName, e.err)
}

func (e *serveBackendUnavailableError) Unwrap() error { return e.err }

// resolveServeComputeBackend looks the device backend up (not Pick), so a typo
// fails loud rather than silently degrading to CPU. Halo refusals pass through.
func resolveServeComputeBackend(backendName string, policy *serveExecutionPolicy) (compute.Backend, error) {
	chatBackend, err := resolveServeChatBackendForPolicy(backendName, policy)
	if err == nil {
		return chatBackend, nil
	}
	var haloErr *haloGPURequiredError
	var detectErr *haloHardwareDetectionError
	if errors.As(err, &haloErr) || errors.As(err, &detectErr) {
		return nil, err
	}
	return nil, &serveBackendUnavailableError{backendName: backendName, err: err}
}

// admitServeHaloPlacement detects GFX1151 hardware, refuses host expert
// placement there unless the policy admits it, and records whether this serve
// must execute on the device.
func (rt *serveRuntime) admitServeHaloPlacement(sf *serveFlags, policy *serveExecutionPolicy, chatBackend compute.Backend, getenv func(string) string) (bool, error) {
	halo, _, err := computestrix.DetectPhysicalGFX1151("", "")
	if err != nil {
		return false, fmt.Errorf("fak serve: detect GFX1151 hardware: %w", err)
	}
	if err := policy.admit(validateServeHaloCPUOffload(halo, *sf.cpuOffloadExperts, *sf.nCPUMoE, getenv(agent.ExpertSpillEnv))); err != nil {
		return false, err
	}
	rt.requireDeviceExecution = policy.requireDeviceExecution(halo, chatBackend)
	return halo, nil
}

// servePQ2CheckpointAt reports whether path names a PQ2-only artifact. Such a
// checkpoint has a resident CPU ternary kernel but no model-wired Metal or
// compute-HAL PQ2 kernel yet, so its CPU forward is chosen before any backend
// receipt is published or the Metal device is reserved.
func servePQ2CheckpointAt(path string) bool {
	path = strings.TrimSpace(path)
	if path == "" {
		return false
	}
	info, err := os.Stat(path)
	if err != nil || info.IsDir() {
		return false
	}
	artifact, err := ggufload.ClassifyArtifactQuant(path)
	return err == nil && servePQ2Artifact(artifact)
}

func refuseServePQ2DeviceBackend(pq2Checkpoint, halo bool, chatBackend compute.Backend, getenv func(string) string) error {
	if !pq2Checkpoint {
		return nil
	}
	if getenv("FAK_Q4K") == "0" {
		return errors.New("fak serve: PQ2_0 checkpoint requires packed resident inference; unset FAK_Q4K=0")
	}
	if chatBackend == nil {
		return nil
	}
	if halo {
		return fmt.Errorf("fak serve: PQ2_0 checkpoint has no native %s kernel on Strix Halo; use a model with a supported GPU kernel", chatBackend.Name())
	}
	return fmt.Errorf("fak serve: PQ2_0 checkpoint has no native %s kernel; use --backend cpu for packed CPU inference", chatBackend.Name())
}

// resolveServeMetalPlane resolves the Apple-Silicon Metal GPU forward. On an
// Apple-Silicon+cgo binary with a usable device it is the default path; an
// explicit --metal/FAK_METAL keeps the fail-loud posture when Metal is
// unavailable. Metal is the CPU-session seam, so it conflicts with a device
// --backend. A PQ2 checkpoint falls back to CPU unless Metal was explicit.
func (rt *serveRuntime) resolveServeMetalPlane(sf *serveFlags, pq2Checkpoint bool, getenv func(string) string) (bool, error) {
	metalEnv := getenv("FAK_METAL") != ""
	useMetal, err := resolveServeMetal(*sf.metal, metalEnv, *sf.backendName)
	if err != nil {
		return false, err
	}
	if pq2Checkpoint && useMetal {
		if *sf.metal || metalEnv {
			return false, errors.New("fak serve: PQ2_0 checkpoint has no model-wired Metal kernel yet; use --backend cpu for packed CPU inference")
		}
		useMetal = false
		rt.addStartupMessage(newServeStartupMessage("serve", "compute-backend", "info",
			"PQ2_0 checkpoint -> packed CPU ternary inference (Metal PQ2 kernel not yet wired)"))
	}
	if useMetal {
		rt.addStartupMessage(newServeStartupMessage("serve", "compute-backend", "info",
			"in-kernel chat decode -> Apple-Silicon Metal GPU (prefill + resident Q8 decode)"))
	}
	return useMetal, nil
}

// resolveServeKVPlane realizes the KV precision for the chosen decode plane. A
// Halo default other than FP32 is written back to the flag so later stages see
// the realized precision.
func (rt *serveRuntime) resolveServeKVPlane(sf *serveFlags, chatBackend compute.Backend, useMetal, halo bool) error {
	deviceBackendName := ""
	if chatBackend != nil {
		deviceBackendName = chatBackend.Name()
	}
	kvRes, err := resolveServeKVPrecision(*sf.kvPrecision, serveKVBackendName(deviceBackendName, useMetal), halo, realizedServeKVPrecisions)
	if err != nil {
		return fmt.Errorf("fak serve: %w", err)
	}
	if kvRes.Source == "halo-default" && kvRes.Realized != fakmodel.KVPrecisionFP32 {
		*sf.kvPrecision = string(kvRes.Realized)
	}
	kvLevel, kvMsg := "info", fmt.Sprintf("kv precision %s (source=%s backend=%s)", kvRes.Realized, kvRes.Source, kvRes.Backend)
	if kvRes.Note != "" {
		kvLevel, kvMsg = "warn", kvMsg+": "+kvRes.Note
	}
	rt.addStartupMessage(newServeStartupMessage("serve", "kv-precision", kvLevel, kvMsg))
	return nil
}

// resolveServeRankPlan resolves this process's expert-/tensor-parallel place.
// A sharded EP serve (FAK_EP_RANK/FAK_EP_COORD_ADDR) reduces across a DistComm
// process group, so it skips the single-process device-collective gate. An
// unsharded N>1 plan is only a real multi-GPU serve over a device collective, so
// it fails loud rather than reduce through LocalCollective and mislabel itself.
func resolveServeRankPlan(expertParallel, tensorParallel int, chatBackend compute.Backend) (epRankConfig, error) {
	if expertParallel < 1 || tensorParallel < 1 {
		return epRankConfig{}, errors.New("fak serve: --expert-parallel and --tensor-parallel must be >= 1")
	}
	ep, err := resolveEPRankConfig(expertParallel)
	if err != nil {
		return epRankConfig{}, fmt.Errorf("fak serve: %w", err)
	}
	if err := validateServeRankTopology(expertParallel, tensorParallel, ep.sharded); err != nil {
		return epRankConfig{}, err
	}
	if (expertParallel > 1 || tensorParallel > 1) && !ep.sharded {
		if err := requireServeDeviceCollective(max(expertParallel, tensorParallel), chatBackend); err != nil {
			return epRankConfig{}, err
		}
	}
	return ep, nil
}

// validateServeRankTopology refuses rank shapes no collective path implements:
// sharded EP combined with TP, and unequal EP/TP worlds in one process (the
// single-process NCCL backend has one communicator world and no subgroup split).
func validateServeRankTopology(expertParallel, tensorParallel int, sharded bool) error {
	if expertParallel > 1 && sharded && tensorParallel > 1 {
		return errors.New("fak serve: sharded --expert-parallel (FAK_EP_COORD_ADDR) does not combine with --tensor-parallel>1 yet (#971)")
	}
	if !sharded && expertParallel > 1 && tensorParallel > 1 && expertParallel != tensorParallel {
		return errors.New("fak serve: --expert-parallel and --tensor-parallel currently must match when both are >1; the single-process NCCL backend has one communicator world and no subgroup split yet (#971)")
	}
	return nil
}

func requireServeDeviceCollective(ranks int, chatBackend compute.Backend) error {
	if init, ok := chatBackend.(compute.CollectiveInitializer); ok {
		if err := init.InitCollective(ranks); err != nil {
			return fmt.Errorf("fak serve: initialize %d-rank device collective: %w", ranks, err)
		}
	}
	if chatBackend == nil || !chatBackend.Caps().Collective {
		return errors.New("fak serve: --expert-parallel/--tensor-parallel N>1 requires a multi-device collective backend: no compute backend advertises Caps().Collective after initialization. Build with the device NCCL CollectiveBackend rung (CUDA: -tags cuda,nccl via FAK_CUDA_NCCL=1) and run on a box with enough visible GPUs (#971).")
	}
	return nil
}

// validateServeHaloCPUOffload refuses any effective expert placement that may execute
// model math on the host. The explicit flag wins the ambient grade, matching applyServeNCPUMoE.
func validateServeHaloCPUOffload(halo, cpuOffloadExperts bool, flagGrade, envGrade string) error {
	if !halo {
		return nil
	}
	if cpuOffloadExperts {
		return &haloGPURequiredError{Reason: haloGPUReasonCPUExpertOffload, Detail: "--cpu-offload-experts enables host expert GEMMs"}
	}
	grade := strings.TrimSpace(flagGrade)
	if grade == "" {
		grade = strings.TrimSpace(envGrade)
	}
	n, set, err := agent.ParseExpertSpillGrade(grade)
	if err != nil {
		return fmt.Errorf("fak serve: Halo expert placement: %w", err)
	}
	if set && (n == agent.ExpertSpillAuto || n > 0) {
		return &haloGPURequiredError{Reason: haloGPUReasonCPUExpertOffload, Detail: fmt.Sprintf("n-cpu-moe grade %q permits host expert GEMMs", grade)}
	}
	return nil
}

// serveRingContextSizing reports whether this serve sizes its native context against the
// activated-expert device-ring placement instead of the full resident weight plan: an eligible
// backend (a device-only serve, or a discrete CUDA backend whose capacity is probeable — see
// serveExpertRingEligible), single rank, and no host expert offload (the offload arm keeps its own
// streamed sizing). The session-wide requireDeviceExecution policy stays false on non-Halo hosts;
// only the ring's context charge is capability-gated here (fak#12640).
func (rt *serveRuntime) serveRingContextSizing(cpuOffloadExperts bool, ranks int) bool {
	return serveExpertRingEligible(rt.chatBackend, rt.requireDeviceExecution) && !cpuOffloadExperts && ranks <= 1
}

// resolveNativeContext reads only GGUF metadata and sizing estimates. It runs
// before loadServeInKernelModel, so an invalid explicit ceiling cannot trigger a
// tensor payload read or device allocation.
func (rt *serveRuntime) resolveNativeContext(sf *serveFlags, ranks int) error {
	requested := *sf.nativeContextTokens
	var graphCfg *fakmodel.Config
	resolution, _, err := resolveServeNativeContext(nil, rt.chatBackend, nil, serveFitBudget{}, requested)
	if err != nil {
		return err
	}
	path := strings.TrimSpace(*sf.ggufPath)
	if path != "" {
		if info, statErr := os.Stat(path); statErr == nil && info.IsDir() {
			resolution, err = resolveServeNativeContextDirectory(path, requested)
			if err != nil {
				return err
			}
		} else {
			ws, openErr := ggufload.OpenWeights(path)
			if openErr != nil {
				return openErr
			}
			defer ws.Close()
			if err := rt.resolveAutoGPULayers(sf, ws, ranks, requested, path); err != nil {
				return err
			}
			weights, fit, inputErr := serveNativeContextSizingInputs(ws, rt.chatBackend, *sf.cpuOffloadExperts, rt.useMetal, ranks, *sf.nativeGPULayers, path)
			if inputErr != nil {
				return inputErr
			}
			if ringSize, sizeErr := resolveServeExpertRingSize("", os.Getenv); sizeErr != nil {
				return sizeErr
			} else if ringWeights, ok := serveExpertRingContextWeights(ws, rt.chatBackend, rt.serveRingContextSizing(*sf.cpuOffloadExperts, ranks), ringSize, weights, fit); ok {
				weights = ringWeights
			}
			rt.fitBudget = &fit
			resolution, _, err = resolveServeNativeContext(ws, rt.chatBackend, weights, fit, requested)
			if err != nil {
				return err
			}
			cfg, cfgErr := ws.File.Config()
			if cfgErr == nil {
				graphCfg = &cfg
			}
			// fak#13286: log the SAME ceiling resolveServeNativeContext sized against, so the
			// operator line's headroom/weights are honest on a shared-pool APU (the device aperture
			// over-reports the physical pool the KV lives in).
			logCfg := cfg.ContextSizeConfigWithPrecision(serveKVPrecision())
			logCfg.PoolSharedWithHost = ggufload.BackendSharesHostRAM(rt.chatBackend)
			logFit := fit
			if logCfg.PoolSharedWithHost {
				logFit = serveSharedPoolSizingFit(rt.chatBackend, fit)
			}
			logServeAutoSizedContext(logCfg, weights, logFit, logFit.avail(), requested, resolution.ResolvedTokens)
			// Two-phase fit commit: retain the exact sizing inputs so the back-off driver
			// re-plans deterministically from these readings.
			rt.contextCSC = logCfg
			rt.contextWeights = weights
			rt.sizingFit = logFit
			rt.contextPinned = requested > 0
		}
	}
	rt.nativeContext = resolution
	*sf.nativeAdmissionTokenBudget = effectiveNativeAdmissionTokenBudget(sf, rt.nativeAdmissionExplicit, resolution.ResolvedTokens)
	if rt.nativeAdmissionExplicit {
		sf.nativeAdmissionProvenance = "explicit"
		serveExplicitBudgetWarning(os.Stderr, *sf.nativeAdmissionTokenBudget, resolution.ResolvedTokens)
	} else if resolution.ResolvedTokens > 0 {
		sf.nativeAdmissionProvenance = "context"
	} else {
		sf.nativeAdmissionProvenance = "default"
	}
	if err := validateServeMaxTotalTokens(sf, *sf.nativeAdmissionTokenBudget); err != nil {
		return err
	}
	if capacity, msg, on := serveCUDAGraphKVWithExplicit(sf.isExplicitFlag("cuda-graph"), *sf.cudaGraph, os.Getenv, rt.chatBackend, graphCfg, resolution.ResolvedTokens); on {
		compute.SetCUDAGraphKVCapacity(capacity)
		rt.addStartupMessage(newServeStartupMessage("serve", "cuda-graph", "info", msg))
	}
	rt.addStartupMessage(newServeStartupMessage("serve", "native-context-window", "info",
		fmt.Sprintf("native context requested=%d model_declared=%d resolved=%d source=%s",
			resolution.RequestedTokens, resolution.ModelDeclaredTokens, resolution.ResolvedTokens, resolution.Source)))
	return nil
}

// serveExplicitBudgetWarning prints the operator diagnostic when an explicit
// --native-admission-token-budget sits below the resolved native model context
// window: requests near the full resolved window would be shed (429) under the
// smaller running-set cap. It stays silent for a non-positive budget (the
// startup validator refuses those before this runs) or a non-positive window
// (nothing resolved to warn against), and reports whether it warned.
func serveExplicitBudgetWarning(w io.Writer, budget, window int) bool {
	if budget <= 0 || window <= 0 || budget >= window {
		return false
	}
	fmt.Fprintf(w, "fak serve: WARNING: explicit --native-admission-token-budget (%d) is smaller than resolved native model context window (%d); requests near full context may be shed\n", budget, window)
	return true
}

func resolveServeNativeContextDirectory(dir string, requested int) (serveNativeContextResolution, error) {
	resolution, _, err := resolveServeNativeContext(nil, nil, nil, serveFitBudget{}, requested)
	if err != nil {
		return resolution, err
	}
	configPath := filepath.Join(dir, "config.json")
	raw, err := os.ReadFile(configPath)
	if err != nil {
		return resolution, fmt.Errorf("safetensors: read config %s: %w", configPath, err)
	}
	var cfg fakmodel.Config
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return resolution, fmt.Errorf("safetensors: parse config %s: %w", configPath, err)
	}
	resolution.ModelDeclaredTokens = cfg.MaxPositionEmbeddings
	if requested > 0 && resolution.ModelDeclaredTokens > 0 && requested > resolution.ModelDeclaredTokens {
		return resolution, fmt.Errorf("--native-context-tokens %d exceeds model-declared context window %d", requested, resolution.ModelDeclaredTokens)
	}
	if requested == 0 {
		resolution.ResolvedTokens = resolution.ModelDeclaredTokens
		resolution.Source = "model-metadata"
	}
	return resolution, nil
}
