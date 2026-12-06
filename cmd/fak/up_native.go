package main

import (
	"context"
	"fmt"
	"os"
	"runtime"
	"runtime/debug"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/gateway"
	"github.com/anthony-chaudhary/fak/internal/gpulease"
	"github.com/anthony-chaudhary/fak/internal/metalgemm"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/tokenizer"
)

// turnkeyNativeResources owns the native objects whose lifetime must extend through
// HTTP shutdown. Close is called after the server has drained its requests: native
// weight handles and streamed checkpoint mappings are released before the admission
// reservation that protected their residency.
type turnkeyNativeResources struct {
	Planner     *agent.InKernelPlanner
	Model       *fakmodel.Model
	Backend     compute.Backend
	LoadProfile *gateway.ModelLoadProfile
	Startup     turnkeyNativeStartup

	closeModel       func() error
	releaseAdmission func()
	closeOnce        sync.Once
	closeErr         error
}

type turnkeyNativeStartup struct {
	BackendName         string                   `json:"backend_name,omitempty"`
	MetalDecision       serveMetalDecision       `json:"-"`
	MetalLive           bool                     `json:"metal_live"`
	MetalCompiled       bool                     `json:"metal_compiled"`
	HostTotalBefore     int64                    `json:"host_total_before_bytes,omitempty"`
	HostAvailableBefore int64                    `json:"host_available_before_bytes,omitempty"`
	HostTotalAfter      int64                    `json:"host_total_after_bytes,omitempty"`
	HostAvailableAfter  int64                    `json:"host_available_after_bytes,omitempty"`
	LoadMode            string                   `json:"load_mode,omitempty"`
	LoadSeconds         float64                  `json:"load_seconds,omitempty"`
	LoadBytes           int64                    `json:"load_bytes,omitempty"`
	LoadTensors         int                      `json:"load_tensors,omitempty"`
	LoadBottleneck      string                   `json:"load_bottleneck,omitempty"`
	Resident            *fakmodel.ResidentReport `json:"resident,omitempty"`
	MetalLiveQ6Weights  int                      `json:"metal_live_q6_weights"`
	MetalLiveQ8Weights  int                      `json:"metal_live_q8_weights"`
	// MetalQ8ResidencyError is the concrete fail-closed reason the exact Qwen3.8 no-copy Q8 band
	// was not published at load time. Empty means either promotion succeeded or it was not
	// applicable (Metal unavailable / not the exact hybrid). This makes a
	// metal_live_q8_weights=0 report self-explaining instead of silent.
	MetalQ8ResidencyError string `json:"metal_q8_residency_error,omitempty"`
	// MTPActive is true only when the reviewed qualification catalog produced an
	// eligible record AND the planner's Metal MTP coordinator is actually admitted
	// for execution. It is false on the fail-closed default: an empty or unmatched
	// catalog leaves ordinary fak-native Metal target decode selected.
	MTPActive bool `json:"mtp_active"`
	// MTPInactiveReason carries the concrete typed reason MTP is not executing. It
	// is empty only when MTPActive is true. The fail-closed reason for an
	// unqualified/empty catalog is the turnkeyMTPNoEligibleContext token
	// ("NO_ELIGIBLE_QUALIFICATION_CONTEXT"), so a metal_live=true + mtp_active=false
	// startup is self-explaining instead of silent.
	MTPInactiveReason string `json:"mtp_inactive_reason,omitempty"`
	// MTPInactiveDetail is the bounded cause behind MTPInactiveReason: which live
	// fact was underivable, or which derived envelope has no reviewed record.
	MTPInactiveDetail string `json:"mtp_inactive_detail,omitempty"`
	// MTPQualification is the exact runtime qualification key derived from live
	// startup facts: the identity a reviewed catalog record must bind. The artifact
	// digest is filled only once a live record matched every other field.
	MTPQualification *turnkeyMTPQualificationKey `json:"mtp_qualification,omitempty"`
	MTPEngine        string                      `json:"mtp_engine,omitempty"`
	MTPReason        string                      `json:"mtp_reason,omitempty"`

	// Single-node auto-acceleration startup receipts (surfaced in startup summary & /healthz).
	FitShrinkEnabled       bool                    `json:"fit_shrink_enabled"`
	FitShrinkAttempts      int                     `json:"fit_shrink_attempts,omitempty"`
	FitShrinkAdjusted      bool                    `json:"fit_shrink_adjusted,omitempty"`
	FitShrinkReason        string                  `json:"fit_shrink_reason,omitempty"`
	EffectiveContextTokens int                     `json:"effective_context_tokens,omitempty"`
	HeapScavenged          bool                    `json:"heap_scavenged"`
	HeapScavengeReason     string                  `json:"heap_scavenge_reason,omitempty"`
	CUDAGraphActive        bool                    `json:"cuda_graph_active"`
	CUDAGraphReason        string                  `json:"cuda_graph_reason,omitempty"`
	CUDAMMQActive          bool                    `json:"cuda_mmq_active"`
	CUDAMMQArm             string                  `json:"cuda_mmq_arm,omitempty"`
	CUDAMMQReason          string                  `json:"cuda_mmq_reason,omitempty"`
	RadixActive            bool                    `json:"radix_kv_cache_active"`
	RadixReason            string                  `json:"radix_kv_cache_reason,omitempty"`
	Envelope               *upAccelerationEnvelope `json:"serve_envelope,omitempty"`
}

func (r *turnkeyNativeResources) Close() error {
	if r == nil {
		return nil
	}
	r.closeOnce.Do(func() {
		if r.closeModel != nil {
			r.closeErr = r.closeModel()
		}
		if r.releaseAdmission != nil {
			r.releaseAdmission()
		}
	})
	return r.closeErr
}

// ReleaseAdmission exposes the residency/GPU-lease release closure so a caller
// that owns the server lifetime can free the lease WITHOUT also tearing down the
// weights: the idle-exit path (#13135) releases admission as one half of the
// bounded stop, then Close releases the rest. It is idempotent (the underlying
// closure is once-guarded by the loader) and returns false when there is no
// admission to release.
func (r *turnkeyNativeResources) ReleaseAdmission() bool {
	if r == nil || r.releaseAdmission == nil {
		return false
	}
	r.releaseAdmission()
	return true
}

type turnkeyNativeLoadDeps struct {
	resolveBackend   func() (compute.Backend, error)
	resolveMetal     func() (serveMetalDecision, error)
	admitAndLoad     func(bool, string, func(), *serveFitBudget) (func(), error)
	refusePeak       func(string) error
	loadModel        func(string, compute.Backend, int, *serveFitBudget) (*fakmodel.Model, bool, *gateway.ModelLoadProfile)
	fitShrinkEnabled bool
	loadModelFitted  func(string, compute.Backend, int, *serveFitBudget, bool, int) (upFittedLoadResult, error)
	// fitOverride is the STABLE, headroom-aware memory budget the turnkey loader
	// admits against, instead of the live host-free probe. It exists so a momentary
	// dip in reclaimable memory (cold cache, a just-loaded sibling) cannot spuriously
	// refuse a context the box's reserve-based envelope holds. nil preserves the
	// historical live-probe admission (every serve/all-in-one caller).
	fitOverride *serveFitBudget
	// fitFloor is the SAME stable budget handed to the local-launcher reservation,
	// so the loader's admission and the persistent reservation agree on one
	// envelope. Without it the reservation re-reads live memory and can refuse a
	// plan the loader just admitted; nil keeps the pure live probe.
	fitFloor       *serveFitBudget
	loadTokenizer  func(string) (*tokenizer.Tokenizer, bool)
	newPlanner     func(*fakmodel.Model, *tokenizer.Tokenizer, string, bool, compute.Backend, bool, int) *agent.InKernelPlanner
	hostMemory     func() (int64, int64, bool)
	metalResidency func() (int, int)
	// eagerMetalResidency promotes GPU Q8 (+Q6_K) residency at model-load time so the first
	// request already finds the device full. It returns the fail-closed reason on decline, or
	// nil when promotion succeeded or was not applicable.
	eagerMetalResidency func(*fakmodel.Model) error
	// scavengeLoaderHeap returns eligible idle Go pages to the OS once the model,
	// eager device residency, and tokenizer are ready, before planner construction.
	// It runs only during successful startup; nil leaves injected loads unchanged.
	scavengeLoaderHeap func()
	// resolveMTPStatus resolves the truthful startup speculative state from the
	// actual qualification result + planner admission. It returns active=true with
	// an empty reason only when a reviewed record matched AND the coordinator was
	// admitted; otherwise active=false plus the concrete typed inactive reason.
	// nil preserves the fail-closed default (inactive, NO_ELIGIBLE_QUALIFICATION_CONTEXT).
	resolveMTPStatus func(*turnkeyMTPQualificationResult, *agent.InKernelPlanner) (bool, string)
	// metalDevice reads the live Metal device name for the qualification device
	// identity; hashArtifact digests the loaded artifact once a reviewed record
	// could match; retainMTPHead keeps the MTP head resident for one load and
	// returns the restore. mtpCatalog overrides the embedded reviewed catalog. A nil
	// seam leaves that fact underivable, so qualification fails closed.
	metalDevice   func() string
	hashArtifact  func(string) (string, error)
	retainMTPHead func() func()
	mtpCatalog    []byte
	// memoryOverride reports an operator memory override of the host probe; nil
	// means none (tests inject host memory through hostMemory instead).
	memoryOverride func() bool
}

func defaultTurnkeyNativeLoadDeps() turnkeyNativeLoadDeps {
	var scavengeLoaderHeap func()
	if enabled, _ := upScavengeLoaderHeapEnabled(); enabled {
		scavengeLoaderHeap = debug.FreeOSMemory
	}
	fitEnabled, _ := upFitShrinkEnabled()
	return turnkeyNativeLoadDeps{
		resolveBackend: func() (compute.Backend, error) { return resolveServeChatBackend("") },
		resolveMetal:   func() (serveMetalDecision, error) { return resolveServeMetalDecision(false, false, "") },
		refusePeak:     refuseOversubscribedMetalGGUF,
		admitAndLoad: func(metal bool, path string, load func(), fitFloor *serveFitBudget) (func(), error) {
			return loadLocalLauncherModelWithMetalLease(metal, path, gpulease.Options{}, load, fitFloor)
		},
		fitShrinkEnabled: fitEnabled,
		// loadModelFitted threads the caller-supplied fit override (when set) through
		// runServeFitCommit for adaptive context/MTP fallback recovery; injected
		// test hooks setting deps.loadModel take precedence when non-nil.
		loadModelFitted: func(path string, backend compute.Backend, contextTokens int, fit *serveFitBudget, retainMTP bool, minContextTokens int) (upFittedLoadResult, error) {
			return loadTurnkeyModelWithFitCommit(path, backend, contextTokens, fit, retainMTP, minContextTokens)
		},
		loadTokenizer:      func(path string) (*tokenizer.Tokenizer, bool) { return resolveServeTokenizer("", path) },
		newPlanner:         newTurnkeyInKernelPlanner,
		hostMemory:         compute.HostSystemMemoryInfo,
		metalResidency:     func() (int, int) { return metalgemm.LiveQ6KWeights(), metalgemm.LiveQ8Weights() },
		scavengeLoaderHeap: scavengeLoaderHeap,
		eagerMetalResidency: func(m *fakmodel.Model) error {
			if m == nil {
				return nil
			}
			return m.EagerMetalQ8Residency()
		},
		resolveMTPStatus: defaultResolveTurnkeyMTPStatus,
		metalDevice:      metalgemm.DeviceName,
		hashArtifact:     turnkeyMTPArtifactSHA256,
		retainMTPHead: func() func() {
			prior := fakmodel.RetainMTP
			fakmodel.SetRetainMTP(true)
			return func() { fakmodel.SetRetainMTP(prior) }
		},
		memoryOverride: func() bool {
			return strings.TrimSpace(os.Getenv("FAK_UP_MEMORY_BYTES")) != "" || strings.TrimSpace(os.Getenv("FAK_UP_AVAILABLE_BYTES")) != ""
		},
	}
}

// defaultResolveTurnkeyMTPStatus is the fail-closed default for the startup MTP
// status seam. An empty or unmatched reviewed catalog resolves to the
// NO_ELIGIBLE_QUALIFICATION_CONTEXT refusal. Reported status is derived from the
// SAME predicate that gates execution (MetalMTPAdmitted: an installed coordinator
// whose canary admission selects MTP), so mtp_active can never contradict
// observed behavior: a matched record alone does not report active, and a canary
// refusal reports its own typed downgrade reason.
func defaultResolveTurnkeyMTPStatus(result *turnkeyMTPQualificationResult, planner *agent.InKernelPlanner) (bool, string) {
	if result == nil || result.Selection == nil {
		reason := turnkeyMTPNoEligibleContext
		if result != nil && result.Refusal != "" {
			reason = result.Refusal
		}
		return false, string(reason)
	}
	if planner == nil {
		// A matched record is not enough: without a planner there is no canary
		// admission, so the status must stay inactive with a concrete typed
		// reason. A successful selection carries an empty Refusal, so fall back to
		// the fail-closed token rather than emit an empty reason that would
		// contradict "empty only when MTPActive is true".
		reason := result.Refusal
		if reason == "" {
			reason = turnkeyMTPNoEligibleContext
		}
		return false, string(reason)
	}
	// Derive the reported status from the same decision that gates execution.
	if planner.MetalMTPAdmitted() {
		return true, ""
	}
	if decision := planner.Qwen38MTPCanaryResult(); decision.DowngradeReason != "" {
		return false, string(decision.DowngradeReason)
	}
	reason := result.Refusal
	if reason == "" {
		reason = turnkeyMTPNoEligibleContext
	}
	return false, string(reason)
}

func loadTurnkeyNativeResourcesWith(_ context.Context, modelPath, modelID string, contextTokens int, deps turnkeyNativeLoadDeps) (*turnkeyNativeResources, error) {
	var startup turnkeyNativeStartup
	if deps.hostMemory != nil {
		startup.HostTotalBefore, startup.HostAvailableBefore, _ = deps.hostMemory()
	}
	backend, err := deps.resolveBackend()
	if err != nil {
		return nil, fmt.Errorf("backend: %w", err)
	}
	metalDecision, err := deps.resolveMetal()
	if err != nil {
		return nil, err
	}
	metal := metalDecision.live
	if metal {
		if err := deps.refusePeak(modelPath); err != nil {
			return nil, err
		}
	}

	mtpCatalog := deps.mtpCatalog
	if mtpCatalog == nil {
		mtpCatalog = turnkeyMTPEvidenceCatalogJSON
	}
	// The MTP head is dropped at load by default; keep it resident only when a
	// live reviewed record exists for this device, so the empty shipped catalog
	// (and every other host) costs no memory. A load that fails only because the
	// head was retained (an MTP layout the loader refuses) retries without it: MTP
	// then refuses on the missing head instead of failing startup.
	retainMTP := false
	if metal && deps.retainMTPHead != nil && deps.metalDevice != nil && (deps.memoryOverride == nil || !deps.memoryOverride()) {
		device := turnkeyMTPDeviceCompatibility(deps.metalDevice(), startup.HostTotalBefore)
		retainMTP = turnkeyMTPCatalogHasLiveRecordFor(mtpCatalog, time.Now(), device)
	}
	retainResidentMTP, specMode, specEnvForced, _, nonMetalMTPPreReason := upShouldRetainResidentMTP(metal, backend, modelID, modelPath, retainMTP)
	var artifactBefore os.FileInfo
	artifactStamp := stampModelArtifact(modelPath)
	if info, statErr := os.Stat(modelPath); statErr == nil {
		artifactBefore = info
	}

	effectiveContextTokens := contextTokens
	startup.FitShrinkEnabled = deps.fitShrinkEnabled
	startup.EffectiveContextTokens = contextTokens
	var model *fakmodel.Model
	var q4k bool
	var profile *gateway.ModelLoadProfile
	var fitLoadErr error
	var mtpDroppedOnOOM bool
	release, err := deps.admitAndLoad(metal, modelPath, func() {
		if deps.loadModel != nil {
			if retainMTP && deps.retainMTPHead != nil {
				func() {
					defer deps.retainMTPHead()()
					model, q4k, profile = deps.loadModel(modelPath, backend, contextTokens, deps.fitOverride)
				}()
				if model != nil {
					return
				}
			}
			model, q4k, profile = deps.loadModel(modelPath, backend, contextTokens, deps.fitOverride)
			return
		}
		if deps.loadModelFitted != nil {
			var restoreMTP func()
			if metal && retainMTP && deps.retainMTPHead != nil {
				restoreMTP = deps.retainMTPHead()
			} else if !metal && retainResidentMTP {
				fakmodel.SetRetainMTP(true)
				restoreMTP = func() { fakmodel.SetRetainMTP(false) }
			}
			if restoreMTP != nil {
				defer restoreMTP()
			}
			fitRes, fErr := deps.loadModelFitted(modelPath, backend, contextTokens, deps.fitOverride, retainResidentMTP || retainMTP, 512)
			startup.FitShrinkAttempts = fitRes.Attempts
			startup.FitShrinkAdjusted = fitRes.Shrunk
			startup.FitShrinkReason = fitRes.ShrinkReason
			if fitRes.EffectiveCtx > 0 {
				effectiveContextTokens = fitRes.EffectiveCtx
				startup.EffectiveContextTokens = fitRes.EffectiveCtx
			}
			mtpDroppedOnOOM = fitRes.MTPDroppedOnOOM
			model, q4k, profile = fitRes.Model, fitRes.Q4K, fitRes.Profile
			fitLoadErr = fErr
		}
	}, deps.fitFloor)
	if err != nil {
		return nil, err
	}
	if model == nil {
		release()
		if fitLoadErr != nil {
			return nil, fitLoadErr
		}
		return nil, fmt.Errorf("failed to load %q into the in-kernel engine", modelPath)
	}
	if profile != nil {
		startup.LoadMode = profile.Mode
		startup.LoadSeconds = profile.TotalSeconds
		startup.LoadBytes = profile.Bytes
		startup.LoadTensors = profile.Tensors
		startup.LoadBottleneck = profile.Bottleneck
	}
	startup.Resident = model.ResidentReport()
	if metal && deps.eagerMetalResidency != nil {
		// Promote the exact Qwen3.8 no-copy Q8 band NOW, at load time, so the first request
		// finds full device residency instead of paying the lazy first-prefill upload. A
		// decline is surfaced (never silent) and is non-fatal: Q8 decode stays on the proven
		// CPU qGemm8 path.
		if err := deps.eagerMetalResidency(model); err != nil {
			startup.MetalQ8ResidencyError = err.Error()
		}
	}
	if deps.metalResidency != nil {
		startup.MetalLiveQ6Weights, startup.MetalLiveQ8Weights = deps.metalResidency()
	}
	if runtime.GOOS == "darwin" && (backend == nil || backend.Name() == "" || backend.Name() == "cpu") {
		startup.MetalDecision = metalDecision
	}
	startup.MetalLive = metalDecision.live
	startup.MetalCompiled = metalgemm.Compiled()
	if backend != nil && backend.Name() != "" {
		startup.BackendName = backend.Name()
	} else if metalDecision.live {
		startup.BackendName = "metal"
	} else {
		startup.BackendName = "cpu"
	}
	tok, ok := deps.loadTokenizer(modelPath)
	if !ok || tok == nil {
		_ = model.CloseWeights()
		release()
		return nil, fmt.Errorf("%q has no usable tokenizer; pass a GGUF with an embedded tokenizer", modelPath)
	}

	if deps.scavengeLoaderHeap != nil {
		deps.scavengeLoaderHeap()
		startup.HeapScavenged = true
		_, startup.HeapScavengeReason = upScavengeLoaderHeapEnabled()
		if startup.HeapScavengeReason == "" {
			startup.HeapScavengeReason = "debug.FreeOSMemory ran after model load"
		}
	} else {
		scavOn, scavReason := upScavengeLoaderHeapEnabled()
		if !scavOn {
			startup.HeapScavengeReason = scavReason
		} else {
			startup.HeapScavengeReason = "loader heap scavenge hook disabled"
		}
	}
	// Sample after residency promotion and loader-heap scavenging so the startup
	// receipt and MTP qualification use the memory state the planner will inherit.
	if deps.hostMemory != nil {
		startup.HostTotalAfter, startup.HostAvailableAfter, _ = deps.hostMemory()
	}

	var freeVRAM int64 = startup.HostAvailableAfter
	if backend != nil {
		if _, free, ok := compute.DeviceMemoryInfo(backend); ok && free > 0 {
			freeVRAM = free
		}
	}
	startup.CUDAGraphActive, startup.CUDAGraphReason, startup.CUDAMMQArm, startup.CUDAMMQActive, startup.CUDAMMQReason = upConfigureCUDAGraphAndMMQ(backend, model, q4k, effectiveContextTokens, freeVRAM)

	planner := deps.newPlanner(model, tok, modelID, q4k, backend, metal, effectiveContextTokens)
	if planner != nil {
		planner.SetWarmDiskModelDigest(artifactStamp.identityAfterLoad(modelPath))
	}
	qualifyTurnkeyNativeMTP(mtpCatalog, model, modelPath, modelID, artifactBefore, metal, q4k, mtpDroppedOnOOM, specMode, specEnvForced, nonMetalMTPPreReason, backend, planner, deps, &startup)
	startup.RadixActive, startup.RadixReason = upEvaluateRadixKVStatus(model, backend)

	return &turnkeyNativeResources{
		Planner:          planner,
		Model:            model,
		Backend:          backend,
		LoadProfile:      profile,
		Startup:          startup,
		closeModel:       model.CloseWeights,
		releaseAdmission: release,
	}, nil
}

func qualifyTurnkeyNativeMTP(mtpCatalog []byte, model *fakmodel.Model, modelPath, modelID string, artifactBefore os.FileInfo, metal, q4k, mtpDroppedOnOOM bool, specMode string, specEnvForced bool, nonMetalMTPPreReason string, backend compute.Backend, planner *agent.InKernelPlanner, deps turnkeyNativeLoadDeps, startup *turnkeyNativeStartup) {
	facts := turnkeyMTPRuntimeFacts{
		Model: model, ArtifactPath: modelPath, ArtifactBefore: artifactBefore, MetalLive: metal, ResidentQ4K: q4k,
		HostTotalBytes: startup.HostTotalAfter, HostAvailableBytes: startup.HostAvailableAfter,
		MTP: fakmodel.DefaultMetalMTPConfig(),
	}
	if metal && deps.metalDevice != nil {
		facts.MetalDevice = deps.metalDevice()
	}
	if deps.memoryOverride != nil {
		facts.MemoryOverride = deps.memoryOverride()
	}
	if planner != nil {
		facts.Planner = planner.RuntimeConfig()
	}
	result, rtQual := qualifyTurnkeyMTP(mtpCatalog, time.Now(), facts, deps.hashArtifact)
	if rtQual.Qualification.ModelFamily != "" {
		key := rtQual.Qualification
		startup.MTPQualification = &key
	}
	if result.Selection != nil && planner != nil {
		if err := admitTurnkeyMTPSelection(planner, result.Selection, facts.MTP); err != nil {
			result.Detail = turnkeyMTPBoundedDetail("admission: " + err.Error())
		}
	}
	resolveMTPStatus := deps.resolveMTPStatus
	if resolveMTPStatus == nil {
		resolveMTPStatus = defaultResolveTurnkeyMTPStatus
	}
	startup.MTPActive, startup.MTPInactiveReason = resolveMTPStatus(&result, planner)
	if !startup.MTPActive {
		startup.MTPInactiveDetail = result.Detail
		if planner != nil && result.Selection != nil && result.Detail == "" {
			startup.MTPInactiveDetail = turnkeyMTPBoundedDetail(planner.Qwen38MTPCanaryResult().RejectionReason)
		}
	}
	if !metal {
		nonMetalActive, nonMetalEngine, nonMetalReason := wireTurnkeyMTPSpecAndEvaluate(planner, false, backend, model, modelID, specMode, specEnvForced, mtpDroppedOnOOM, false, "")
		startup.MTPActive = nonMetalActive
		startup.MTPEngine = nonMetalEngine
		if !nonMetalActive && nonMetalMTPPreReason != "" && (nonMetalReason == "" || strings.Contains(nonMetalReason, "embedded MTP weights")) {
			startup.MTPReason = nonMetalMTPPreReason
		} else {
			startup.MTPReason = nonMetalReason
		}
	} else {
		_, startup.MTPEngine, startup.MTPReason = wireTurnkeyMTPSpecAndEvaluate(planner, true, backend, model, modelID, specMode, specEnvForced, mtpDroppedOnOOM, startup.MTPActive, startup.MTPInactiveDetail)
	}
}
