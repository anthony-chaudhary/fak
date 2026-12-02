package main

import (
	"fmt"
	"io"
	"os"
	"runtime"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute"
	computestrix "github.com/anthony-chaudhary/fak/internal/compute/strix"
	"github.com/anthony-chaudhary/fak/internal/gateway"
	"github.com/anthony-chaudhary/fak/internal/ggufload"
	"github.com/anthony-chaudhary/fak/internal/metalgemm"
)

// serveStartupResidency measures the GGUF's page-cache residency before the load reads
// it, so /debug/vars can tell a cold start from a warm restart; nil when the
// platform or the files cannot be measured.
func serveStartupResidency(ggufPath string) *gateway.ModelLoadResidency {
	if ggufPath == "" {
		return nil
	}
	r, err := ggufload.MeasurePageCacheResidency(ggufload.ShardFiles(ggufPath))
	if err != nil {
		return nil
	}
	return &gateway.ModelLoadResidency{StartupCase: r.StartupCase(), ResidentBytes: r.ResidentBytes, FileBytes: r.FileBytes, Files: r.Files}
}

// toGatewayLoadProfile mirrors a ggufload.LoadProfile into the gateway's import-
// decoupled ModelLoadProfile so the boot-time weight-load breakdown surfaces on
// /metrics. Returns nil for a nil profile (no eager load happened).
func toGatewayLoadProfile(p *ggufload.LoadProfile) *gateway.ModelLoadProfile {
	if p == nil {
		return nil
	}
	out := &gateway.ModelLoadProfile{
		Source:       p.Source,
		Mode:         p.Mode,
		TotalSeconds: float64(p.TotalNanos) / 1e9,
		Tensors:      p.TensorCount,
		Bottleneck:   p.Bottleneck,
	}
	for _, ph := range p.Phases {
		out.Bytes += ph.Bytes
		out.Phases = append(out.Phases, gateway.ModelLoadPhase{
			Phase:   ph.Phase,
			Seconds: float64(ph.Nanos) / 1e9,
			Bytes:   ph.Bytes,
			Tensors: ph.Tensors,
		})
	}
	if len(out.Phases) == 0 && (out.TotalSeconds > 0 || out.Tensors > 0) {
		b := out.Bottleneck
		if b == "" {
			b = "weights-load"
			out.Bottleneck = b
		}
		out.Phases = append(out.Phases, gateway.ModelLoadPhase{
			Phase:   b,
			Seconds: out.TotalSeconds,
			Bytes:   out.Bytes,
			Tensors: out.Tensors,
		})
	}
	for _, lp := range p.LoadPaths {
		out.LoadPaths = append(out.LoadPaths, gateway.ModelLoadPath{
			QuantType:       lp.QuantType,
			Expert:          lp.Expert,
			ResidentTensors: lp.ResidentTensors,
			ResidentBytes:   lp.ResidentBytes,
			DequantTensors:  lp.DequantTensors,
			DequantBytes:    lp.DequantBytes,
		})
	}
	for _, alert := range p.Alerts {
		out.Messages = append(out.Messages, gateway.StartupMessage{
			Source: "model-load",
			Kind:   alert.Kind,
			Level:  alert.Level,
			Text:   alert.Text,
		})
	}
	return out
}

func withServeGGUFMemoryProfile(p *gateway.ModelLoadProfile, plan compute.MemoryPlan, be compute.Backend) *gateway.ModelLoadProfile {
	if p == nil {
		return nil
	}
	p.MemoryPlan = toGatewayLoadMemoryPlan(plan)
	if be != nil {
		p.MemoryCapacities = toGatewayLoadMemoryCapacities(be)
		if len(p.MemoryPlan) > 0 {
			p.MemoryHeadroomRatio = serveGGUFDeviceHeadroom
		}
	}
	// Two-phase fit confirm (T03): price the committed plan against the post-load
	// capacity reading, attach the record, and emit the one startup log line.
	attachServeFitConfirm(p, plan, be, p.Source)
	attachServePlanLedgerDiff(p, plan, be)
	return p
}

func toGatewayLoadMemoryPlan(plan compute.MemoryPlan) []gateway.ModelLoadMemoryDemand {
	if len(plan) == 0 {
		return nil
	}
	out := make([]gateway.ModelLoadMemoryDemand, 0, len(plan))
	for _, d := range plan {
		if d.Bytes <= 0 {
			continue
		}
		class := d.Class
		if class == "" {
			class = compute.MemoryUnknown
		}
		out = append(out, gateway.ModelLoadMemoryDemand{
			Class:  string(class),
			Scope:  string(d.ScopeOrDefault()),
			Bytes:  d.Bytes,
			Detail: d.Detail,
			DType:  d.DType,
		})
	}
	return out
}

func toGatewayLoadMemoryCapacities(be compute.Backend) []gateway.ModelLoadMemoryCapacity {
	if be == nil {
		return nil
	}
	deviceTotal, deviceFree, deviceKnown := compute.DeviceMemoryInfo(be)
	hostTotal, hostFree, hostKnown := compute.HostMemoryInfo(be)
	return []gateway.ModelLoadMemoryCapacity{
		toGatewayLoadMemoryCapacity(string(compute.MemoryScopeDevice), deviceTotal, deviceFree, deviceKnown),
		toGatewayLoadMemoryCapacity(string(compute.MemoryScopeHost), hostTotal, hostFree, hostKnown),
	}
}

func toGatewayLoadMemoryCapacity(scope string, total, free int64, known bool) gateway.ModelLoadMemoryCapacity {
	cap := gateway.ModelLoadMemoryCapacity{
		Scope:      scope,
		TotalBytes: total,
		Known:      known,
		FreeKnown:  known && free >= 0,
	}
	if !known {
		cap.TotalBytes = 0
		return cap
	}
	if cap.FreeKnown {
		cap.FreeBytes = free
	}
	return cap
}

// Backend selection lives in the native CLI host rather than internal/compute so
// the portable registry stays independent of process environment and runtime OS.
const (
	serveBackendAuto = "auto"
	serveBackendCPU  = "cpu"
)

type serveBackendLookup func(string) (compute.Backend, error)

// serveBackendSelection is the side-effect-free result shared by the compute-HAL
// and Apple-Silicon Metal resolvers. The CPU floor is represented by name "cpu"
// and a nil backend because the served model's ordinary Session owns that path.
type serveBackendSelection struct {
	name     string
	backend  compute.Backend
	source   string
	explicit bool
	// cudaRefusal names why the Linux/Windows auto branch probed CUDA and fell
	// through instead of selecting it (nil when CUDA was selected or never
	// probed). Typed, never prose: entry points and tests read .Reason.
	cudaRefusal *cudaAutoRefusalError
}

const (
	haloGPUReasonNoDeviceBackend  = "no-device-backend"
	haloGPUReasonCPUBackend       = "cpu-backend"
	haloGPUReasonCPUExpertOffload = "cpu-expert-offload"
)

// haloGPURequiredError is the typed production refusal for a known GFX1151 host.
// Reason is closed vocabulary so entry points and tests do not parse prose.
type haloGPURequiredError struct {
	Reason string
	Detail string
}

type haloHardwareDetectionError struct{ Cause error }

func (e *haloHardwareDetectionError) Error() string {
	return fmt.Sprintf("fak serve: detect GFX1151 hardware: %v", e.Cause)
}
func (e *haloHardwareDetectionError) Unwrap() error { return e.Cause }

func (e *haloGPURequiredError) Error() string {
	return fmt.Sprintf("fak serve: GFX1151 requires device-only model execution (%s): %s", e.Reason, e.Detail)
}

// serveCUDASkipReason is the closed vocabulary naming why the Linux/Windows auto
// branch probed CUDA and did not select it.
type serveCUDASkipReason string

const (
	// cudaSkipNotRegistered: the compute HAL has no "cuda" backend — this binary
	// was built without the cuda tag or its device failed to initialize.
	cudaSkipNotRegistered serveCUDASkipReason = "cuda-not-registered"
	// cudaSkipArchUncovered: the registered CUDA backend's detected device arch is
	// UNCOVERED by this build's cubin set and PTX floor (compute.ClassifyCUDAArch),
	// so kernels would JIT-or-die instead of running — the fail-closed answer.
	cudaSkipArchUncovered serveCUDASkipReason = "cuda-arch-uncovered"
	// cudaSkipProbeError: the arch-coverage probe itself failed — the backend
	// emits no typed device receipt, so there is no detected arch to classify.
	cudaSkipProbeError serveCUDASkipReason = "cuda-probe-error"
)

// cudaAutoRefusalError is the typed refusal recorded when the Linux/Windows auto
// branch probes CUDA and falls through instead of selecting it. Reason is closed
// vocabulary so entry points and tests do not parse prose; Cause preserves the
// underlying lookup or probe failure (nil only for the clean arch-uncovered
// classification). The refusal never aborts
// serve — auto falls through to Vulkan, then the CPU reference — it names why
// CUDA was skipped so startup surfaces can stamp an honest line.
type cudaAutoRefusalError struct {
	Reason serveCUDASkipReason
	Cause  error
}

func (e *cudaAutoRefusalError) Error() string {
	if e.Cause != nil {
		return fmt.Sprintf("fak serve: auto backend skipped cuda (%s): %v", e.Reason, e.Cause)
	}
	return fmt.Sprintf("fak serve: auto backend skipped cuda (%s)", e.Reason)
}

func (e *cudaAutoRefusalError) Unwrap() error { return e.Cause }

// serveCUDAProbe classifies how this build reaches the detected arch of a
// registered CUDA backend's device. The production probe reads the typed device
// receipt the backend captured at init (compute.CUDADeviceReceiptOf); tests
// inject coverage or errors directly.
type serveCUDAProbe func(compute.Backend) (compute.CUDACoverage, error)

// probeServeCUDAArchCoverage is the production serveCUDAProbe: it reports the
// cuda_arch_coverage classification the CUDA backend computed for the detected
// device arch at init. A backend that emits no typed device receipt has no
// detectable arch, so the probe fails closed and auto falls through.
func probeServeCUDAArchCoverage(be compute.Backend) (compute.CUDACoverage, error) {
	receipt, ok := compute.CUDADeviceReceiptOf(be)
	if !ok {
		return compute.CUDAUncovered, fmt.Errorf("backend %q emits no typed CUDA device receipt", be.Name())
	}
	return receipt.Coverage, nil
}

// resolveServeBackendSelection applies the native backend policy without touching
// process globals, so callers can prove it with an injected registry, GOOS, and
// CUDA arch probe. An explicit --backend (including "auto") wins FAK_BACKEND.
// Linux and Windows automatic selection probes CUDA first — selected when the
// backend is registered and cuda_arch_coverage passes for the detected device
// arch — then Vulkan: registration already proves that the tagged backend
// initialized a usable device. Every CUDA probe miss falls through to Vulkan and
// then the CPU reference with a typed refusal reason (cudaAutoRefusalError).
// Darwin leaves automatic execution to the existing metalgemm seam. The
// documented "cpu" name is the portable opt-out.
func resolveServeBackendSelection(requested, envValue, goos string, lookup serveBackendLookup, probe serveCUDAProbe) (serveBackendSelection, error) {
	requested = strings.ToLower(strings.TrimSpace(requested))
	envValue = strings.ToLower(strings.TrimSpace(envValue))
	goos = strings.ToLower(strings.TrimSpace(goos))
	explicit := requested != ""

	name := requested
	source := "explicit"
	if name == "" {
		name = envValue
		source = "env"
	}
	if name == "" {
		name = serveBackendAuto
		source = "auto"
	}

	if name == serveBackendAuto {
		switch goos {
		case "darwin":
			return serveBackendSelection{name: "metal", source: "auto", explicit: explicit}, nil
		case "linux", "windows":
			sel := serveBackendSelection{source: "auto", explicit: explicit}
			cuda, err := lookup("cuda")
			switch {
			case err != nil || cuda == nil:
				if err == nil {
					err = fmt.Errorf("backend lookup returned no backend")
				}
				sel.cudaRefusal = &cudaAutoRefusalError{Reason: cudaSkipNotRegistered, Cause: err}
			default:
				coverage, probeErr := probe(cuda)
				switch {
				case probeErr != nil:
					sel.cudaRefusal = &cudaAutoRefusalError{Reason: cudaSkipProbeError, Cause: probeErr}
				case coverage == compute.CUDAUncovered:
					sel.cudaRefusal = &cudaAutoRefusalError{Reason: cudaSkipArchUncovered}
				default:
					sel.name, sel.backend = "cuda", cuda
					return sel, nil
				}
			}
			if be, err := lookup("vulkan"); err == nil && be != nil {
				sel.name, sel.backend = "vulkan", be
				return sel, nil
			}
			sel.name, sel.source = serveBackendCPU, "default"
			return sel, nil
		}
		return serveBackendSelection{name: serveBackendCPU, source: "default", explicit: explicit}, nil
	}
	if name == serveBackendCPU {
		return serveBackendSelection{name: name, source: source, explicit: explicit}, nil
	}

	selection := serveBackendSelection{name: name, source: source, explicit: explicit}
	be, err := lookup(name)
	if err != nil || be == nil {
		if err == nil {
			err = fmt.Errorf("backend lookup returned no backend")
		}
		selector := "--backend"
		if source == "env" {
			selector = "FAK_BACKEND"
		}
		return selection, fmt.Errorf("fak serve: %s %q is not available: %w", selector, name, err)
	}
	selection.backend = be
	return selection, nil
}

func lookupRegisteredServeBackend(name string) (compute.Backend, error) {
	be, found := compute.Lookup(name)
	if !found {
		return nil, fmt.Errorf("registered backends: %v; a device backend needs both a matching build tag (e.g. -tags %s) and a reachable device at runtime", compute.Registered(), name)
	}
	return be, nil
}

// resolveServeBackendSelectionFromEnv resolves the process-global backend
// selection without Halo admission so startup surfaces can read selection.cudaRefusal.
func resolveServeBackendSelectionFromEnv(backendName string) (serveBackendSelection, error) {
	return resolveServeBackendSelection(backendName, os.Getenv("FAK_BACKEND"), runtime.GOOS, lookupRegisteredServeBackend, probeServeCUDAArchCoverage)
}

// resolveServeBackendSelectionForPolicy resolves the backend selection under an
// execution policy while preserving selection.cudaRefusal for startup logging.
func resolveServeBackendSelectionForPolicy(backendName string, policy *serveExecutionPolicy) (serveBackendSelection, error) {
	halo, _, err := computestrix.DetectPhysicalGFX1151("", "")
	if err != nil {
		return serveBackendSelection{}, &haloHardwareDetectionError{Cause: err}
	}
	return resolveServeBackendSelectionForHostPolicy(backendName, os.Getenv("FAK_BACKEND"), runtime.GOOS, lookupRegisteredServeBackend, probeServeCUDAArchCoverage, halo, policy)
}

func resolveServeChatBackend(backendName string) (compute.Backend, error) {
	return resolveServeChatBackendForPolicy(backendName, nil)
}

// resolveServeChatBackendForPolicy is resolveServeChatBackend under an execution
// policy: an admitted bringup policy lifts the GFX1151 device-only refusal and
// serves the selected backend (nil = host CPU) instead.
func resolveServeChatBackendForPolicy(backendName string, policy *serveExecutionPolicy) (compute.Backend, error) {
	selection, err := resolveServeBackendSelectionForPolicy(backendName, policy)
	if err != nil {
		return nil, err
	}
	return selection.backend, nil
}

// resolveServeChatBackendForHost is the deterministic admission seam. Production passes
// physical Halo evidence; tests inject the host fact and backend registry directly.
func resolveServeChatBackendForHost(backendName, envValue, goos string, lookup serveBackendLookup, halo bool) (compute.Backend, error) {
	return resolveServeChatBackendForHostPolicy(backendName, envValue, goos, lookup, halo, nil)
}

func resolveServeChatBackendForHostPolicy(backendName, envValue, goos string, lookup serveBackendLookup, halo bool, policy *serveExecutionPolicy) (compute.Backend, error) {
	selection, err := resolveServeBackendSelectionForHostPolicy(backendName, envValue, goos, lookup, probeServeCUDAArchCoverage, halo, policy)
	if err != nil {
		return nil, err
	}
	return selection.backend, nil
}

// resolveServeBackendSelectionForHostPolicy is the full-selection admission seam
// that preserves selection.cudaRefusal alongside the admitted compute.Backend.
func resolveServeBackendSelectionForHostPolicy(backendName, envValue, goos string, lookup serveBackendLookup, probe serveCUDAProbe, halo bool, policy *serveExecutionPolicy) (serveBackendSelection, error) {
	selection, err := resolveServeBackendSelection(backendName, envValue, goos, lookup, probe)
	if err != nil {
		return serveBackendSelection{}, err
	}
	if !halo {
		return selection, nil
	}
	if err := policy.admit(haloBackendRefusal(selection)); err != nil {
		return serveBackendSelection{}, err
	}
	return selection, nil
}

// serveCUDARefusalStartupMessage renders a structured startup warning when
// --backend auto probed CUDA and fell back to Vulkan or CPU.
func serveCUDARefusalStartupMessage(selection serveBackendSelection) (gateway.StartupMessage, bool) {
	if selection.cudaRefusal == nil {
		return gateway.StartupMessage{}, false
	}
	fallback := selection.name
	if fallback == "" {
		fallback = serveBackendCPU
	}
	text := fmt.Sprintf("backend=auto skipped cuda (%s) -> fell back to %s", selection.cudaRefusal.Reason, fallback)
	if selection.cudaRefusal.Cause != nil {
		text = fmt.Sprintf("backend=auto skipped cuda (%s: %v) -> fell back to %s", selection.cudaRefusal.Reason, selection.cudaRefusal.Cause, fallback)
	}
	return newServeStartupMessage("serve", "compute-backend-fallback", "warning", text), true
}

// haloBackendRefusal is the GFX1151 device-only verdict on a backend selection.
func haloBackendRefusal(selection serveBackendSelection) error {
	if selection.name == serveBackendCPU || selection.backend == nil {
		reason := haloGPUReasonNoDeviceBackend
		if selection.name == serveBackendCPU && selection.explicit {
			reason = haloGPUReasonCPUBackend
		}
		return &haloGPURequiredError{Reason: reason, Detail: "initialize a supported accelerator backend; CPU execution is reserved for equivalence validation"}
	}
	if !selection.backend.Caps().DeviceMemory {
		return &haloGPURequiredError{Reason: haloGPUReasonNoDeviceBackend, Detail: fmt.Sprintf("backend %q does not prove non-host device residency", selection.backend.Name())}
	}
	return nil
}

// writeBackendUnavailableBail renders the BACKEND_UNAVAILABLE bail for a --backend
// or FAK_BACKEND name this binary never registered. Shared by the serve entry points so both report
// the same knobs; resolveServeChatBackend fails for exactly this one reason, so a
// non-nil error from it is always this bail.
//
// The name is not silently downgraded to CPU: a typo that quietly served on the
// wrong device would misreport every throughput number taken from that run.
func writeBackendUnavailableBail(w io.Writer, verb, backendName string) {
	backendName = strings.ToLower(strings.TrimSpace(backendName))
	fromEnv := backendName == ""
	if fromEnv {
		backendName = strings.ToLower(strings.TrimSpace(os.Getenv("FAK_BACKEND")))
	}
	selector := "--backend"
	knob := bailFlag("backend", backendName).want(fmt.Sprintf("one of %v, %q, or %q", compute.Registered(), serveBackendAuto, serveBackendCPU))
	if fromEnv {
		selector = "FAK_BACKEND"
		knob = bailEnv("FAK_BACKEND", backendName).want(fmt.Sprintf("one of %v, %q, %q, or unset for platform automatic selection", compute.Registered(), serveBackendAuto, serveBackendCPU))
	}
	writeConfigBail(w, configBail{
		Verb:    verb,
		Reason:  bailBackendUnavailable,
		Summary: fmt.Sprintf("%s %q is not registered in this binary", selector, backendName),
		Knobs:   []bailKnob{knob},
		// Keep the build-tag half of the original message: "not registered" reads
		// as a runtime/device problem, but the usual cause is a binary compiled
		// without the tag, which no amount of checking the device will reveal.
		Check: fmt.Sprintf("fak doctor serve   # decode tier and serve readiness; a device backend needs BOTH a build tag (-tags %s) and a reachable device", backendName),
	})
}

// resolveServeMetal decides whether `fak serve` runs the in-kernel chat through the
// Apple-Silicon Metal GPU forward. Metal auto-selects when this binary has the backend
// linked and a usable device is present; --metal/FAK_METAL=1 only changes the unavailable
// case from CPU fallback to a fail-loud error. The error distinguishes a wrong build
// (`metalgemm.Compiled()` false → build on Apple Silicon with cgo) from a right build with
// no device (`Available()` false). Metal is the CPU-session seam (the served session keeps
// s.Backend nil and gets s.Metal=true), so it is mutually exclusive with a selected compute backend.
// Kept side-effect free (no os.Exit) so the decision is unit-testable; on a non-Metal build
// metalgemm.Available()/Compiled() are the stub's deterministic false.
// resolveServeMetalDecision wraps this resolver and additionally names why the auto-target
// was missed (metalgemm.Compiled false → not compiled; else no device), for startup stamp surfaces.
func resolveServeMetal(flag, env bool, backendName string) (bool, error) {
	requested := flag || env
	selection, selectionErr := resolveServeBackendSelection(backendName, os.Getenv("FAK_BACKEND"), runtime.GOOS, lookupRegisteredServeBackend, probeServeCUDAArchCoverage)
	// The main compute resolver reports explicit --backend failures first. Propagate
	// environment failures here as well so direct callers cannot turn a bad
	// FAK_BACKEND value into automatic Metal by accident.
	if selectionErr != nil && strings.TrimSpace(backendName) == "" {
		return false, selectionErr
	}
	if requested && selection.explicit {
		return false, fmt.Errorf("fak serve: --metal and --backend %q are mutually exclusive — Metal is the Apple-Silicon CPU-session forward, not a compute HAL device. Pass one.", backendName)
	}
	backendSelected := selection.backend != nil || selection.source == "explicit" || selection.source == "env"
	if backendSelected {
		if requested {
			return false, fmt.Errorf("fak serve: Metal and FAK_BACKEND=%q are mutually exclusive — Metal is the Apple-Silicon CPU-session forward, not a compute HAL device. Select one.", selection.name)
		}
		return false, nil
	}
	if !metalgemm.Available() {
		if !requested {
			return false, nil
		}
		if !metalgemm.Compiled() {
			return false, fmt.Errorf("fak serve: --metal requested but this binary has no Metal support — build on darwin/arm64 with cgo enabled.")
		}
		return false, fmt.Errorf("fak serve: --metal requested but no usable Metal device is available on this host.")
	}
	return true, nil
}
