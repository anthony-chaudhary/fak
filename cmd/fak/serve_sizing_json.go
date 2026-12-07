// serve_sizing_json.go implements `fak serve --plan-json` (#4361): emit the versioned,
// header-derived memory sizing artifact — the classed demands the serve arm's fit check
// would size, the disk/ram/vram tier rollup, the per-pool usable bytes after headroom,
// and any would-be refusals as warnings — as JSON on stdout, then exit BEFORE any load.
// Nothing is allocated and no listener binds (the colibri-inspired pre-load inspection
// dry-run: read the numbers FIRST, before committing hundreds of GB and the RAM budget).
// It mirrors the --policy-check early-exit and reuses the exact serveGGUF…MemoryPlan
// helpers the live arms run, so the emitted numbers are the admission numbers.
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/fitplan"
	"github.com/anthony-chaudhary/fak/internal/ggufload"
)

// serveSizingVersion stamps the artifact schema so a consumer can bind to a shape,
// not a build. Bump on any breaking field change.
const serveSizingVersion = "fak.serve.memory-sizing.v1"

// serveSizingDemandRow is one classed demand of the fit check, json-shaped.
// Scope is always concrete ("device"/"host") — the empty compat scope is resolved.
type serveSizingDemandRow struct {
	Class  string `json:"class"`
	Bytes  int64  `json:"bytes"`
	Detail string `json:"detail,omitempty"`
	Scope  string `json:"scope"`
	DType  string `json:"dtype,omitempty"`
}

// serveSizingTierRollup folds the demands into the three placement tiers an operator
// budgets against: bytes read from disk, bytes resident in host RAM, bytes in VRAM.
type serveSizingTierRollup struct {
	DiskBytes int64 `json:"disk_bytes"`
	RAMBytes  int64 `json:"ram_bytes"`
	VRAMBytes int64 `json:"vram_bytes"`
}

// serveSizingStartup is a header-derived weights-load estimate, separate from
// the steady demand rollup. It is neither measured RSS nor the optional complete
// session-state reservation envelope. Other load arms leave this projection absent.
type serveSizingStartup struct {
	Scope       string `json:"scope"`
	SteadyBytes int64  `json:"steady_bytes"`
	PeakBytes   int64  `json:"peak_bytes"`
}

// serveSizingPool reports one finite capacity pool and the usable budget the fit
// check would size against (the same BudgetAfterHeadroom number, so an emitted
// usable_bytes provably matches a later admission). CapacityKnown=false means the
// pool is unprobeable and every fit check on it fails open.
type serveSizingPool struct {
	Pool          string  `json:"pool"` // "device" | "host"
	Backend       string  `json:"backend,omitempty"`
	TotalBytes    int64   `json:"total_bytes"`
	FreeBytes     int64   `json:"free_bytes"`
	CapacityKnown bool    `json:"capacity_known"`
	Headroom      float64 `json:"headroom_fraction"`
	UsableBytes   int64   `json:"usable_bytes"`
}

// serveSizingArtifact is the emitted dry-run artifact: every derived sizing number
// the selected serve arm would admit against, plus the warnings a live boot would
// print or refuse on. Warnings never empty-marshal to null (always an array).
type serveSizingArtifact struct {
	ActivatedExpertRing         *serveSizingRing       `json:"activated_expert_ring,omitempty"`
	Version                     string                 `json:"version"`
	Model                       string                 `json:"model"`
	Arm                         string                 `json:"arm"`
	NativeContextTokens         int                    `json:"native_context_tokens"`
	ModelDeclaredContextTokens  int                    `json:"model_declared_context_tokens"`
	ResolvedNativeContextTokens int                    `json:"resolved_native_context_tokens"`
	NativeContextSource         string                 `json:"native_context_source"`
	Demands                     []serveSizingDemandRow `json:"demands"`
	Tiers                       serveSizingTierRollup  `json:"tiers"`
	Startup                     *serveSizingStartup    `json:"startup,omitempty"`
	Pools                       []serveSizingPool      `json:"pools"`
	Warnings                    []string               `json:"warnings"`
	FitPlan                     *fitplan.Report        `json:"fit_plan,omitempty"`
	FitSplit                    *fitplan.SplitReport   `json:"fit_split,omitempty"`
	// FitAuto is the T04 joint-search result, present only with --fit auto: the
	// chosen ctx x KV-dtype x slots row (or the typed refusal) against the stated
	// workload and SLO, priced on the same header-derived inputs as FitPlan.
	FitAuto *fitplan.SearchReport `json:"fit_auto,omitempty"`
}

// serveSizingArm names the load arm loadServeInKernelModel's switch would select for
// these inputs — the same case order, so the artifact labels the path a real boot takes.
func serveSizingArm(be compute.Backend, cpuOffloadExperts bool) string {
	switch {
	case be != nil && cpuOffloadExperts:
		return "device-resident-q4k-cpu-offload-experts"
	case serveDeviceResidentQ4K(be):
		return "device-resident-q4k"
	case be != nil && be.Caps().UploadDtype:
		return "device-lean-q8"
	case be != nil:
		return "device-f32"
	case os.Getenv("FAK_Q4K") != "":
		return "cpu-resident-q4k"
	default:
		return "cpu-lean-q8"
	}
}

// serveSizingArmForSelected labels the already resolved load arm without
// independently guessing from the platform or environment. Metal reuses the
// existing device arm names because it is the selected device execution path.
func serveSizingArmForSelected(be compute.Backend, cpuOffloadExperts, useMetal bool, arm serveLoadArm) string {
	if be != nil && cpuOffloadExperts {
		return "device-resident-q4k-cpu-offload-experts"
	}
	prefix := "cpu"
	if be != nil || useMetal {
		prefix = "device"
	}
	switch arm {
	case serveLoadArmResidentQ4K:
		return prefix + "-resident-q4k"
	case serveLoadArmF32:
		return prefix + "-f32"
	default:
		return prefix + "-lean-q8"
	}
}

// buildServeSizingArtifact sizes the SAME classed demands the selected serve arm's
// fit check builds (serveGGUFMemoryPlan / serveGGUFCPUOffloadMemoryPlan, header-only,
// alloc-free) and folds them into the versioned artifact. A demand set that a live
// boot would REFUSE is reported in warnings[] instead of failing: the dry-run's job
// is inspection, so it always emits.
func buildServeSizingArtifact(ws *ggufload.WeightSource, be compute.Backend, cpuOffloadExperts bool, requestedNativeContextTokens int, model string, diskBytes int64) (serveSizingArtifact, error) {
	warnings := []string{}
	pq2Checkpoint := servePQ2Artifact(ggufload.ClassifyTensorQuant(ws.File.Tensors))
	if be != nil && cpuOffloadExperts && !be.Caps().UploadDtype {
		warnings = append(warnings, fmt.Sprintf("--cpu-offload-experts requires backend %q to advertise quantized UploadDtype (Q8_0 upload); a live serve refuses this combination", be.Name()))
	}
	// Live serve chooses the packed CPU path for PQ2_0 even when Metal is
	// available. Keep the dry-run arm, memory fit and pool receipt on that path.
	useMetal := be == nil && !pq2Checkpoint && serveMetalAvailable()
	selectedArm := resolveServeNativeContextLoadArm(ws, be, cpuOffloadExperts, useMetal)
	cpuOffloadActive := false
	if be != nil && cpuOffloadExperts {
		if ok, err := serveArtifactCPUOffloadExperts(ws); ok && err == nil {
			cpuOffloadActive = true
		}
	}
	weights, fit, err := serveNativeContextSizingInputs(ws, be, cpuOffloadExperts, useMetal, 1, 0, model)
	if err != nil {
		return serveSizingArtifact{}, err
	}
	resolution, contextPlan, sizingFit, err := resolveServeNativeContextBudget(ws, be, weights, fit, requestedNativeContextTokens)
	if err != nil {
		return serveSizingArtifact{}, err
	}
	demands := append(append(compute.MemoryPlan(nil), weights...), contextPlan...)

	// Re-run the arm's admission checks and downgrade any refusal to a warning: the
	// operator reading this artifact wants to SEE the shortfall, not lose the numbers.
	if be != nil {
		if _, ferr := refuseDevicePlanAgainstFit(be, demands, fit); ferr != nil {
			warnings = append(warnings, "device fit would refuse: "+ferr.Error())
		}
		if cpuOffloadExperts {
			if ferr := compute.RefuseHostScopedPlanIfTooBigForHost(demands, serveGGUFHostHeadroom); ferr != nil {
				warnings = append(warnings, "host expert pool would refuse: "+ferr.Error())
			}
		}
		if _, _, known := compute.DeviceMemoryInfo(be); !known {
			warnings = append(warnings, fmt.Sprintf("backend %q reports no device capacity — device fit checks fail open", be.Name()))
		}
	} else {
		// Judge against the SAME measured budget the artifact sized the context against, so the
		// dry-run and a live boot cannot disagree on a few MiB of probe drift.
		if ferr := compute.RefuseMemoryPlanIfTooBigForReportedHost(demands, fit.Base, fit.Base, fit.Base > 0, fit.Headroom); ferr != nil {
			warnings = append(warnings, "host fit would refuse: "+ferr.Error())
		}
	}
	if _, _, known := compute.HostSystemMemoryInfo(); !known {
		warnings = append(warnings, "host memory capacity unknown on this platform — host fit checks fail open")
	}

	rows := make([]serveSizingDemandRow, 0, len(demands))
	for _, d := range demands {
		class := d.Class
		if class == "" {
			class = compute.MemoryUnknown
		}
		rows = append(rows, serveSizingDemandRow{
			Class:  string(class),
			Bytes:  d.Bytes,
			Detail: d.Detail,
			Scope:  string(d.ScopeOrDefault()),
			DType:  d.DType,
		})
	}

	tiers := serveSizingTierRollup{DiskBytes: max(diskBytes, 0)}
	if be != nil {
		tiers.VRAMBytes = demands.DeviceTotal()
		tiers.RAMBytes = demands.HostTotal()
	} else {
		// A pure-CPU serve copies every demand into anonymous host RAM — the grand
		// total, matching RefuseMemoryPlanIfTooBigForHost's ceiling.
		tiers.RAMBytes = demands.Total()
	}

	pools := []serveSizingPool{}
	if be != nil {
		total, free, known := compute.DeviceMemoryInfo(be)
		pools = append(pools, serveSizingPool{
			Pool:          "device",
			Backend:       be.Name(),
			TotalBytes:    max(total, 0),
			FreeBytes:     max(free, 0),
			CapacityKnown: known,
			Headroom:      serveGGUFDeviceHeadroom,
			UsableBytes:   max(fit.avail(), 0),
		})
	}
	hostTotal, hostFree, hostKnown := compute.HostSystemMemoryInfo()
	hostFit := serveHostFitBudgetFromReported(hostTotal, hostFree, hostKnown, nil)
	if be == nil {
		hostFit = fit
	}
	pools = append(pools, serveSizingPool{
		Pool:          "host",
		TotalBytes:    max(hostTotal, 0),
		FreeBytes:     max(hostFree, 0),
		CapacityKnown: hostKnown,
		Headroom:      serveGGUFHostHeadroom,
		UsableBytes:   max(hostFit.avail(), 0),
	})
	var startup *serveSizingStartup
	if useMetal && selectedArm == serveLoadArmQuantProfileQ8 && os.Getenv("FAK_STREAM_Q4K") != "1" && os.Getenv("FAK_METAL_STREAM_Q4K") != "1" {
		// The native weights reservation uses this same selected Q8 plan total
		// and shared peak estimator. Streaming has a separately qualified policy.
		var startupWarnings []string
		startup, startupWarnings = serveSizingMetalQ8Startup(weights.Total(), hostTotal, hostKnown, hostFit)
		warnings = append(warnings, startupWarnings...)
	}

	armLabel := serveSizingArmForSelected(be, cpuOffloadActive, useMetal, selectedArm)
	if pq2Checkpoint && be == nil && selectedArm == serveLoadArmResidentQ4K {
		armLabel = "cpu-resident-pq2_0"
	}
	embed, q4kOpts := serveFitPlanEmbed(ws, be, selectedArm, cpuOffloadActive, model, fit)
	sizing := serveFitPlanSizing{
		weights:    weights,
		embed:      embed,
		q4kOpts:    q4kOpts,
		sizingFit:  sizingFit,
		hostFit:    hostFit,
		resolution: resolution,
		arm:        armLabel,
	}
	fitPlan := buildServeSizingFitPlan(ws, be, sizing)
	fitSplit := buildServeSizingFitSplit(ws, be, sizing)
	return serveSizingArtifact{
		Version:                     serveSizingVersion,
		Model:                       model,
		Arm:                         armLabel,
		NativeContextTokens:         resolution.RequestedTokens,
		ModelDeclaredContextTokens:  resolution.ModelDeclaredTokens,
		ResolvedNativeContextTokens: resolution.ResolvedTokens,
		NativeContextSource:         resolution.Source,
		Demands:                     rows,
		Tiers:                       tiers,
		Startup:                     startup,
		Pools:                       pools,
		Warnings:                    warnings,
		FitPlan:                     fitPlan,
		FitSplit:                    fitSplit,
	}, nil
}

func serveSizingMetalQ8Startup(steady, hostTotal int64, hostKnown bool, fit serveFitBudget) (*serveSizingStartup, []string) {
	peak, _ := metalServeStartupPeakBytes(serveLoadArmQuantProfileQ8, steady, 0, false)
	if peak <= 0 {
		return nil, []string{"Metal Q8 weights startup estimate unavailable; inspect the native startup plan before loading"}
	}
	startup := &serveSizingStartup{Scope: "metal-q8-weights-only", SteadyBytes: steady, PeakBytes: peak}
	var warnings []string
	if hostKnown && hostTotal > 0 && peak > hostTotal {
		warnings = append(warnings, fmt.Sprintf("Metal Q8 weights startup peak %d bytes exceeds host capacity %d bytes; select another load arm or a larger-memory host", peak, hostTotal))
	}
	if fit.Base > 0 && peak > fit.avail() {
		warnings = append(warnings, fmt.Sprintf("Metal Q8 weights startup peak %d bytes exceeds usable host budget %d bytes; steady RAM alone does not establish startup fit", peak, fit.avail()))
	}
	return startup, warnings
}

// runServeSizingJSON is the --plan-json early-exit body: resolve the backend the way
// resolveCompute would (Lookup, fail-loud on a typo), open the GGUF header, build the
// artifact, print it, and return without loading a tensor byte or binding a listener.
func runServeSizingJSON(sf *serveFlags) {
	if *sf.ggufPath == "" {
		writeConfigBail(os.Stderr, configBail{
			Verb:    "fak serve",
			Reason:  bailWeightsRequired,
			Summary: "--plan-json requires --gguf WEIGHTS (the artifact is header-derived)",
			Knobs: []bailKnob{
				bailFlag("plan-json", "true"),
				bailFlag("gguf", "").want("a GGUF path, an hf:// URI, or a registry alias"),
			},
			Check: "fak ls   # the locally cached models --gguf can name",
		})
		os.Exit(2)
	}
	be, err := resolveServeChatBackend(*sf.backendName)
	if err != nil {
		writeBackendUnavailableBail(os.Stderr, "fak serve", *sf.backendName)
		os.Exit(2)
	}
	ws, err := ggufload.OpenWeights(*sf.ggufPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "fak serve: --plan-json:", err)
		os.Exit(1)
	}
	defer ws.Close()
	var diskBytes int64
	if st, statErr := os.Stat(*sf.ggufPath); statErr == nil {
		diskBytes = st.Size()
	}
	art, err := buildServeSizingArtifact(ws, be, *sf.cpuOffloadExperts, *sf.nativeContextTokens, *sf.ggufPath, diskBytes)
	if err != nil {
		fmt.Fprintln(os.Stderr, "fak serve: --plan-json:", err)
		os.Exit(1)
	}
	art.ActivatedExpertRing = buildServeSizingRingForFlags(ws, be, sf)
	if *sf.fit == "auto" {
		autoRep, err := buildServeSizingFitAuto(ws, be, *sf.cpuOffloadExperts, *sf.nativeContextTokens, *sf.ggufPath,
			serveFitAutoRequestFromFlags(*sf.fit, *sf.workloadPromptTokens, *sf.workloadOutputTokens, *sf.workloadConcurrency, *sf.sloTPOTMS, *sf.sloTTFTMS),
			serveFitAutoPins(sf))
		if err != nil {
			fmt.Fprintln(os.Stderr, "fak serve: --plan-json --fit auto:", err)
			os.Exit(1)
		}
		art.FitAuto = autoRep
	}
	// The #1062 slow-load-path advisory rides in warnings[] too: on NFS/CIFS weights the
	// multi-minute load tax is exactly what a pre-load reader wants to know about.
	if w := compute.WarnSlowLoadPath(compute.ProbeLoadPath(*sf.ggufPath)); w != "" {
		art.Warnings = append(art.Warnings, w)
	}
	out, err := json.MarshalIndent(art, "", "  ")
	if err != nil {
		fmt.Fprintln(os.Stderr, "fak serve: --plan-json:", err)
		os.Exit(1)
	}
	fmt.Println(string(out))
}

// serveFitPlanSizing is what the artifact already sized, so the fit plan re-reads no pool budget: the
// selected arm's weights plan and embedding storage, the budget the context was resolved
// against, the host pool snapshot the artifact reports, and the resolution.
type serveFitPlanSizing struct {
	weights    compute.MemoryPlan
	embed      ggufload.EmbedStorage
	q4kOpts    []ggufload.Q4KLoadOption
	sizingFit  serveFitBudget
	hostFit    serveFitBudget
	resolution serveNativeContextResolution
	arm        string // the artifact's arm label: the calibration row's kernel path
}

// buildServeSizingFitPlan prices the SAME weights plan, budgets and resolved context the
// artifact sized. It never touches warnings: dry-admit returns art.Warnings verbatim.
func buildServeSizingFitPlan(ws *ggufload.WeightSource, be compute.Backend, in serveFitPlanSizing) *fitplan.Report {
	if ws == nil {
		return nil
	}
	res := in.resolution
	if res.ResolvedTokens <= 0 {
		rep := fitplan.Unavailable(fitplan.OmitContextUnknown)
		return &rep
	}
	m, err := ws.FitPlanModel(in.embed, in.q4kOpts...)
	cfg, cfgErr := ws.File.Config()
	if err != nil || cfgErr != nil {
		rep := fitplan.Unavailable(fitplan.OmitModelFactsUnavailable)
		return &rep
	}
	cur := serveKVPrecision()
	other := compute.KVPrecisionQ8
	if cur == compute.KVPrecisionQ8 {
		other = compute.KVPrecisionF32
	}
	// Label each tier by the storage the geometry realizes: a model may force F32 KV
	// whatever the knob asks, and the pin must name what the engine keeps.
	curCSC, otherCSC := cfg.ContextSizeConfigWithPrecision(cur), cfg.ContextSizeConfigWithPrecision(other)
	tiers := []fitplan.KVTier{
		{Precision: curCSC.KV.Precision.String(), Context: curCSC},
		{Precision: otherCSC.KV.Precision.String(), Context: otherCSC},
	}
	hw := serveFitPlanHardware(be, in.sizingFit, in.hostFit)
	hw.Peaks, _ = fitplan.DevicePeaks(serveFitPlanArch(be))
	var pins fitplan.Pins
	if strings.TrimSpace(os.Getenv("FAK_UP_KV_PRECISION")) != "" {
		pins.KVPrecision = tiers[0].Precision
	}
	// The operator's request is the pin, not the value a live boot clamps it to.
	if res.Source == "explicit" {
		pins.ContextTokens = res.RequestedTokens
	}
	rep := fitplan.Plan(fitplan.Input{
		Model:       m,
		Weights:     in.weights,
		Hardware:    hw,
		Workload:    fitplan.DefaultWorkload(),
		Calibration: resolveServeCalibration(be, m, in.arm),
		Pins:        pins,
		Candidates:  fitplan.BuildCandidates(tiers, res.ResolvedTokens, pins.ContextTokens),
	})
	return &rep
}

var (
	serveCUDADeviceCount = compute.CUDADeviceCount
	serveCUDAPeerAccess  = compute.CUDAPeerAccess
)

func serveFitPlanInterconnect(be compute.Backend) fitplan.Interconnect {
	ic := fitplan.Interconnect{
		Devices:    1,
		Executable: fitplan.ServeExecutableSplits(),
	}
	if be == nil || ggufload.BackendSharesHostRAM(be) {
		return ic
	}
	n, err := serveCUDADeviceCount()
	if err != nil || n <= 0 {
		return ic
	}
	ic.Devices = n
	if n > 1 {
		if ok, perr := serveCUDAPeerAccess(0, 1); perr == nil && ok {
			ic.P2PBytesPerSec = 25.6e9
		}
	}
	return ic
}

func buildServeSizingFitSplit(ws *ggufload.WeightSource, be compute.Backend, in serveFitPlanSizing) *fitplan.SplitReport {
	if ws == nil {
		return nil
	}
	res := in.resolution
	if res.ResolvedTokens <= 0 {
		return nil
	}
	m, err := ws.FitPlanModel(in.embed, in.q4kOpts...)
	cfg, cfgErr := ws.File.Config()
	if err != nil || cfgErr != nil {
		return nil
	}
	cur := serveKVPrecision()
	other := compute.KVPrecisionQ8
	if cur == compute.KVPrecisionQ8 {
		other = compute.KVPrecisionF32
	}
	curCSC, otherCSC := cfg.ContextSizeConfigWithPrecision(cur), cfg.ContextSizeConfigWithPrecision(other)
	tiers := []fitplan.KVTier{
		{Precision: curCSC.KV.Precision.String(), Context: curCSC},
		{Precision: otherCSC.KV.Precision.String(), Context: otherCSC},
	}
	hw := serveFitPlanHardware(be, in.sizingFit, in.hostFit)
	hw.Peaks, _ = fitplan.DevicePeaks(serveFitPlanArch(be))
	var pins fitplan.Pins
	if strings.TrimSpace(os.Getenv("FAK_UP_KV_PRECISION")) != "" {
		pins.KVPrecision = tiers[0].Precision
	}
	if res.Source == "explicit" {
		pins.ContextTokens = res.RequestedTokens
	}
	rep := fitplan.PlanSplit(fitplan.Input{
		Model:       m,
		Weights:     in.weights,
		Hardware:    hw,
		Workload:    fitplan.DefaultWorkload(),
		Calibration: resolveServeCalibration(be, m, in.arm),
		Pins:        pins,
		Candidates:  fitplan.BuildCandidates(tiers, res.ResolvedTokens, pins.ContextTokens),
	}, serveFitPlanInterconnect(be))
	return &rep
}

// serveFitPlanHardware applies resolveServeNativeContext's pool rule: a shared-pool APU and a
// host-only serve price the one pool the context was sized against; a discrete device adds the
// host pool its host-scoped weight rows draw on.
func serveFitPlanHardware(be compute.Backend, sizingFit, hostFit serveFitBudget) fitplan.Hardware {
	switch {
	case be == nil:
		return fitplan.Hardware{Topology: fitplan.TopologyHostOnly, PoolUsableBytes: sizingFit.avail()}
	case ggufload.BackendSharesHostRAM(be):
		return fitplan.Hardware{Topology: fitplan.TopologyUnified, PoolUsableBytes: sizingFit.avail()}
	default:
		return fitplan.Hardware{Topology: fitplan.TopologyDiscrete, PoolUsableBytes: sizingFit.avail(), HostPoolUsableBytes: hostFit.avail()}
	}
}

// serveFitPlanEmbed names the embedding storage of the weights plan serveNativeContextSizingInputs
// built for this arm, with the same Q4K options. Under FAK_STREAM_Q4K rebuilding them re-reads
// host memory; that arm streams weights, so its plan states no throughput anyway.
func serveFitPlanEmbed(ws *ggufload.WeightSource, be compute.Backend, arm serveLoadArm, cpuOffloadActive bool, path string, fit serveFitBudget) (ggufload.EmbedStorage, []ggufload.Q4KLoadOption) {
	switch {
	case cpuOffloadActive:
		return ggufload.EmbedPayload, nil
	case arm == serveLoadArmF32:
		return ggufload.EmbedF32, nil
	case arm == serveLoadArmQuantProfileQ8:
		return ggufload.EmbedQ8, nil
	case arm == serveLoadArmResidentQ4K:
		return ggufload.EmbedQ4K, serveQ4KFitOptions(path, ws, be, arm, fit)
	default:
		return ggufload.EmbedPayload, nil
	}
}

func serveFitPlanArch(be compute.Backend) string {
	if be == nil {
		return ""
	}
	if provider, ok := be.(compute.DeviceMemoryProfileProvider); ok {
		if prof, ok := provider.DeviceMemoryProfile(); ok {
			return prof.Architecture
		}
	}
	if prof, ok := compute.DeviceMemoryProfileForVulkanTier(be.Tier()); ok {
		return prof.Architecture
	}
	return ""
}
