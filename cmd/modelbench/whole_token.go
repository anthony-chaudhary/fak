package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"runtime"
	"time"

	"github.com/anthony-chaudhary/fak/internal/benchcli"
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/metalgemm"
	"github.com/anthony-chaudhary/fak/internal/model"
)

const (
	// wholeTokenMinPromptTokens and wholeTokenMaxPromptTokens bound the declared
	// prompt length P for the whole-token witness. P=32 remains the canonical
	// reference shape (#12858/#12860); parameterizing P across 1..512 keeps
	// short and medium prompt shapes admissible without silently clamping
	// out-of-range inputs.
	wholeTokenMinPromptTokens = 1
	wholeTokenMaxPromptTokens = 512

	// wholeTokenMinDecodeSteps and wholeTokenMaxDecodeSteps bound the decode
	// step budget T for a single whole-token witness run. The default upper
	// bound of 64 preserves the canonical P32/T64 envelope (#12858/#12860) and
	// keeps interactive/CI wall-clock and GPU-lease residency bounded while
	// naming the limit in one place. Callers can extend the budget up to
	// wholeTokenHardMaxDecodeSteps via -whole-token-max-steps without a code
	// edit while retaining a hard cost ceiling.
	wholeTokenMinDecodeSteps     = 1
	wholeTokenMaxDecodeSteps     = 64
	wholeTokenHardMaxDecodeSteps = 512
)

var (
	errWholeTokenPromptOutOfBounds      = errors.New("whole-token prompt length out of bounds")
	errWholeTokenDecodeStepsOutOfBounds = errors.New("whole-token decode steps out of bounds")

	wholeTokenOut      = flag.String("whole-token-witness", "", "write a separate native whole-token greedy decode wall-clock witness; no PhaseProfiler")
	wholeTokenRoute    = flag.String("whole-token-expect", "whole-token", "required executed route: whole-token or per-layer (source-control arm)")
	wholeTokenPrompt   = flag.String("whole-token-prompt-ids", "", "comma-separated prompt token IDs for the witness (1..512 tokens)")
	wholeTokenMaxSteps = flag.Int("whole-token-max-steps", wholeTokenMaxDecodeSteps, "upper bound on -decode-steps for the whole-token witness (1..512; default 64)")

	deviceReportMode = flag.Bool("device-report", false, "print the model-free resolved neutral device capability report and host identity, then exit")
	deviceProbeMode  = flag.Bool("device-probe", false, "alias for -device-report")
)

func deviceReportEnabled() bool {
	return (deviceReportMode != nil && *deviceReportMode) || (deviceProbeMode != nil && *deviceProbeMode)
}

func wholeTokenStepBudget() (int, error) {
	limit := wholeTokenMaxDecodeSteps
	if wholeTokenMaxSteps != nil {
		limit = *wholeTokenMaxSteps
	}
	if limit < wholeTokenMinDecodeSteps || limit > wholeTokenHardMaxDecodeSteps {
		return 0, fmt.Errorf("%w: max-steps=%d outside %d..%d", errWholeTokenDecodeStepsOutOfBounds, limit, wholeTokenMinDecodeSteps, wholeTokenHardMaxDecodeSteps)
	}
	return limit, nil
}

func validateWholeTokenShape(promptLen, steps, maxSteps int) error {
	if promptLen < wholeTokenMinPromptTokens || promptLen > wholeTokenMaxPromptTokens {
		return fmt.Errorf("%w: got P=%d, allowed %d..%d", errWholeTokenPromptOutOfBounds, promptLen, wholeTokenMinPromptTokens, wholeTokenMaxPromptTokens)
	}
	if steps < wholeTokenMinDecodeSteps || steps > maxSteps {
		return fmt.Errorf("%w: got T=%d, allowed %d..%d", errWholeTokenDecodeStepsOutOfBounds, steps, wholeTokenMinDecodeSteps, maxSteps)
	}
	return nil
}

type wholeTokenReport struct {
	ModelConfig   *model.Config         `json:"model_config,omitempty"`
	BindingSHA256 string                `json:"binding_sha256"`
	Host          nativeHostIdentity    `json:"host"`
	Operations    []wholeTokenOperation `json:"operations"`
	Schema        string                `json:"schema"`
	Engine        string                `json:"engine"`
	Device        string                `json:"device"`
	ExpectedRoute string                `json:"expected_route"`
	// SequencePath is the capability token the live session declared at build
	// time. Readback pins every operation receipt to it, so a serialized report
	// cannot be revalidated under a fabricated capability path.
	SequencePath string                       `json:"sequence_path"`
	PromptLen    int                          `json:"prompt_len,omitempty"`
	Prompt       []int                        `json:"prompt_ids"`
	Tokens       []int                        `json:"forwarded_token_ids"`
	GreedyNext   []int                        `json:"greedy_next_token_ids"`
	Phases       map[string]float64           `json:"phase_seconds"`
	TotalSeconds float64                      `json:"total_seconds"`
	Prefill      model.WholeSequenceReceipt   `json:"prefill"`
	Decode       []model.WholeSequenceReceipt `json:"decode_operations,omitempty"`
	Handoff      model.WholeSequenceHandoff   `json:"handoff"`
	PeakRSSBytes uint64                       `json:"peak_rss_bytes"`
	Artifact     nativeFileIdentity           `json:"artifact"`
	Source       nativeSourceIdentity         `json:"source"`
	Binary       nativeFileIdentity           `json:"binary"`
	Controls     map[string]any               `json:"controls,omitempty"`
	Error        string                       `json:"error,omitempty"`
}

func validateWholeTokenFlags(f *benchFlags) error {
	if *wholeTokenOut == "" {
		return nil
	}
	if *wholeTokenRoute != "whole-token" && *wholeTokenRoute != "per-layer" {
		return errors.New("whole-token-expect requires whole-token or per-layer")
	}
	ids, err := parsePromptIDs(*wholeTokenPrompt)
	if err != nil {
		return fmt.Errorf("%w: %v", errWholeTokenPromptOutOfBounds, err)
	}
	maxSteps, err := wholeTokenStepBudget()
	if err != nil {
		return err
	}
	if err := validateWholeTokenShape(len(ids), *f.decodeSteps, maxSteps); err != nil {
		return err
	}
	if *f.gguf == "" || !*f.q4k {
		return errors.New("whole-token witness requires -gguf and -q4k")
	}
	// Device admission is capability-gated, not Metal-gated: either the legacy
	// Metal lane (-metal -backend=legacy, whose resolved whole-sequence owner is
	// the Metal graph) or a named compute.Backend that advertises the
	// whole-sequence prefill seam (the TICKET-02 route). A legacy run without
	// -metal is refused by name rather than silently running the witness on a lane
	// it did not select; a -backend run must omit -metal because that flag selects
	// the legacy path.
	if *f.backendName == "legacy" {
		if !*f.metal {
			return errors.New("whole-token witness on the legacy lane requires -metal, or name a -backend that provides a whole-sequence prefill")
		}
	} else if *f.metal {
		return errors.New("-metal selects the legacy Metal path; omit it when naming -backend")
	}
	// Composability wall: -preflight (header-only admission) and -smoke (fast
	// unprofiled forward sanity check) are permitted to compose with the witness.
	// Mutually destructive modes remain excluded by category:
	//
	// 1. Alternate terminal decode / load owners: each owns its own session or
	//    exits before the witness runs, so combining them would silently drop work.
	if rawDecodeEnabled() || *f.qwenSwapOut != "" || *f.loadOnly || *f.workloadPath != "" {
		return errors.New("whole-token witness is exclusive with alternate decode/load/workload owners")
	}
	// 2. Profiling / phase-observation modes: attach a PhaseProfiler or per-layer
	//    instrumentation that violates the unprofiled wall-clock witness contract.
	if *f.nativeProfileOut != "" || *f.phaseProfile {
		return errors.New("whole-token witness is exclusive with profiling and phase-observation modes")
	}
	// 3. Offline readback / comparison modes: validate serialized artifacts
	//    without loading a live model session.
	if *f.nativeProfileCompare != "" || *f.nativeProfileReadback != "" || *f.qwenSwapReadback != "" {
		return errors.New("whole-token witness is exclusive with offline readback/compare modes")
	}
	// 4. Parity verification and multi-cell grid checkpointing: -verify owns a
	//    Metal-vs-CPU parity exit path; -checkpoint/-resume belong to grid sweeps.
	if *f.verify || *f.checkpoint != "" || *f.resume != "" {
		return errors.New("whole-token witness is exclusive with verify and grid checkpoint/resume modes")
	}
	// 5. MTP comparison modes: own a separate 4-way MTP comparison runner/readback.
	if *macbenchMTP || *macbenchMTPAlt || *macbenchMTPDryRun || *macbenchMTPDryRunAlt || *macbenchMTPReadback != "" || *macbenchMTPReadbackAlt != "" {
		return errors.New("whole-token witness is exclusive with MTP comparison modes")
	}
	// 6. Model-free device-report mode: exits before loading any model.
	if deviceReportEnabled() {
		return errors.New("whole-token witness is exclusive with device-report mode")
	}
	return nil
}

// wholeTokenDeviceIdentity resolves the whole-token witness's reported device
// identity device-neutrally: the active session's selected compute.Backend when
// present, else the legacy metalgemm.DeviceName() fallback (Metal path,
// byte-identical). A nil session, or a session with no selected backend, is the
// legacy direct path and MUST fall back to keep its report byte-identical.
func wholeTokenDeviceIdentity(s *model.Session) string {
	return wholeTokenDeviceIdentityWith(s, metalgemm.DeviceName)
}

func wholeTokenDeviceIdentityWith(s *model.Session, metalFallback func() string) string {
	if s == nil || s.Backend == nil {
		if metalFallback == nil {
			return ""
		}
		return metalFallback()
	}
	name := s.Backend.Name()
	tier := s.Backend.Tier()
	if tier == "" {
		return name
	}
	return name + "/" + tier
}

const deviceProbeReportSchema = "fak.modelbench.device-report/1"

// deviceProbeReason is the closed vocabulary explaining why no accelerator lane
// was resolved by the model-free capability probe.
type deviceProbeReason string

const (
	deviceProbeReasonNone                  deviceProbeReason = ""
	deviceProbeReasonNoAcceleratorSelected deviceProbeReason = "no-accelerator-selected"
	deviceProbeReasonMetalNotCompiled      deviceProbeReason = "metal-not-compiled"
	deviceProbeReasonMetalNoDevice         deviceProbeReason = "metal-no-device"
	deviceProbeReasonBackendNotRegistered  deviceProbeReason = "backend-not-registered"
)

type deviceProbeReport struct {
	Schema             string             `json:"schema"`
	Engine             string             `json:"engine"`
	SelectedBackend    string             `json:"selected_backend"`
	ResolvedLane       string             `json:"resolved_lane"`
	Device             string             `json:"device"`
	Name               string             `json:"name"`
	Tier               string             `json:"tier"`
	Available          bool               `json:"available"`
	Reason             deviceProbeReason  `json:"reason,omitempty"`
	RegisteredBackends []string           `json:"registered_backends"`
	Host               nativeHostIdentity `json:"host"`
}

type deviceProbeDeps struct {
	lookupBackend      func(string) (compute.Backend, bool)
	registeredBackends func() []string
	metalCompiled      func() bool
	metalAvailable     func() bool
	metalDevice        func() string
	hostProbe          nativeHostProbe
}

func defaultDeviceProbeDeps() deviceProbeDeps {
	return deviceProbeDeps{
		lookupBackend:      compute.Lookup,
		registeredBackends: compute.Registered,
		metalCompiled:      metalgemm.Compiled,
		metalAvailable:     metalgemm.Available,
		metalDevice:        metalgemm.DeviceName,
		hostProbe:          defaultNativeHostProbe(),
	}
}

// probeDeviceCapability resolves the neutral device identity (name, tier,
// availability, and resolved lane) plus the mbgen-06 host identity without
// loading a model. Non-Metal lanes never invoke Metal probe functions.
func probeDeviceCapability(backendName string, metal bool, deps deviceProbeDeps) (deviceProbeReport, error) {
	if backendName == "" {
		backendName = "legacy"
	}
	if backendName != "legacy" && metal {
		return deviceProbeReport{}, errors.New("-metal selects the legacy Metal path; omit it when naming -backend")
	}
	var registered []string
	if deps.registeredBackends != nil {
		registered = append([]string(nil), deps.registeredBackends()...)
	}
	if registered == nil {
		registered = []string{}
	}
	report := deviceProbeReport{
		Schema:             deviceProbeReportSchema,
		Engine:             "fak-native",
		SelectedBackend:    backendName,
		RegisteredBackends: registered,
	}

	switch {
	case backendName != "legacy":
		var be compute.Backend
		var ok bool
		if deps.lookupBackend != nil {
			be, ok = deps.lookupBackend(backendName)
		}
		if !ok || be == nil {
			host, err := captureNativeHostForProbe(deps.hostProbe, nil, false)
			if err != nil {
				return deviceProbeReport{}, err
			}
			report.ResolvedLane = "none"
			report.Available = false
			report.Reason = deviceProbeReasonBackendNotRegistered
			report.Host = host
			return report, nil
		}
		name := be.Name()
		tier := be.Tier()
		host, err := captureNativeHostForProbe(deps.hostProbe, be, name == "metal")
		if err != nil {
			return deviceProbeReport{}, err
		}
		report.SelectedBackend = name
		report.ResolvedLane = name
		report.Device = wholeTokenDeviceIdentityWith(&model.Session{Backend: be}, nil)
		report.Name = name
		report.Tier = tier
		report.Available = true
		report.Host = host
		return report, nil

	case metal:
		compiled := deps.metalCompiled != nil && deps.metalCompiled()
		available := compiled && deps.metalAvailable != nil && deps.metalAvailable()
		device := ""
		if available {
			device = wholeTokenDeviceIdentityWith(nil, deps.metalDevice)
		}
		report.SelectedBackend = "metal"
		if !compiled {
			host, err := captureNativeHostForProbe(deps.hostProbe, nil, false)
			if err != nil {
				return deviceProbeReport{}, err
			}
			report.ResolvedLane = "cpu"
			report.Available = false
			report.Reason = deviceProbeReasonMetalNotCompiled
			report.Host = host
			return report, nil
		}
		if !available || device == "" {
			host, err := captureNativeHostForProbe(deps.hostProbe, nil, false)
			if err != nil {
				return deviceProbeReport{}, err
			}
			report.ResolvedLane = "cpu"
			report.Available = false
			report.Reason = deviceProbeReasonMetalNoDevice
			report.Host = host
			return report, nil
		}
		hostProbe := deps.hostProbe
		hostProbe.metalDevice = func() string { return device }
		host, err := captureNativeHostForProbe(hostProbe, nil, true)
		if err != nil {
			return deviceProbeReport{}, err
		}
		report.ResolvedLane = "metal"
		report.Device = device
		report.Name = "metal"
		report.Tier = device
		report.Available = true
		report.Host = host
		return report, nil

	default:
		host, err := captureNativeHostForProbe(deps.hostProbe, nil, false)
		if err != nil {
			return deviceProbeReport{}, err
		}
		report.ResolvedLane = "cpu"
		report.Available = false
		report.Reason = deviceProbeReasonNoAcceleratorSelected
		report.Host = host
		return report, nil
	}
}

// wholeTokenHostDeviceIdentity resolves the host block's neutral accelerator
// identity through wholeTokenDeviceIdentity (#13051): an active compute.Backend
// session stamps Name[/Tier], a Metal host without a selected backend stamps its
// Metal device name, and an off-Metal host without a selected backend falls back
// to compute.Default() through the same seam rather than forking device names.
func wholeTokenHostDeviceIdentity(s *model.Session, metalDevice string) string {
	if s != nil && s.Backend != nil {
		return wholeTokenDeviceIdentity(s)
	}
	if metalDevice != "" {
		return metalDevice
	}
	if def := compute.Default(); def != nil {
		return wholeTokenDeviceIdentity(&model.Session{Backend: def})
	}
	return ""
}

// runWholeToken owns an isolated session through cleanup. An unchanged terminal
// receipt is not evidence of another operation: decline/fallback must fail the
// candidate witness, even if an earlier Step successfully used the graph.
func runWholeToken(s *model.Session, prompt []int, steps int, route string, started time.Time, closeWeights func() error) (report wholeTokenReport, err error) {
	report = wholeTokenReport{Schema: "fak.whole-token-witness/1", Engine: "fak-native", Device: wholeTokenDeviceIdentity(s), ExpectedRoute: route, PromptLen: len(prompt), Prompt: append([]int(nil), prompt...), Phases: map[string]float64{}}
	report.Phases["load_setup"] = time.Since(started).Seconds()
	defer func() {
		if p := recover(); p != nil {
			err = fmt.Errorf("whole-token forward failed: %v", p)
		}
		t := time.Now()
		if s != nil {
			s.Close()
		}
		if closeWeights != nil {
			err = errors.Join(err, closeWeights())
		}
		report.Phases["cleanup"] = time.Since(t).Seconds()
		report.TotalSeconds = time.Since(started).Seconds()
		if err != nil {
			report.Error = err.Error()
		}
	}()
	maxSteps, err := wholeTokenStepBudget()
	if err != nil {
		return report, err
	}
	if err := validateWholeTokenShape(len(prompt), steps, maxSteps); err != nil {
		return report, err
	}
	if s == nil || s.M == nil || s.PhaseProfiler != nil || (route != "whole-token" && route != "per-layer") {
		return report, errors.New("whole-token witness requires a fresh whole-sequence-capable session without profiler")
	}
	// Admission is capability-gated before any prompt byte is consumed: the
	// selected session must advertise a whole-sequence owner. A session with no
	// such capability is refused by name (a typed refusal), never silently run
	// through a per-layer fallback.
	capabilityPath, admissible := s.WholeSequenceCapability()
	if !admissible {
		if reason := s.WholeSequenceUnsupportedReason(); reason != nil {
			report.Error = reason.Error()
			return report, reason
		}
		return report, errors.New("whole-token witness requires a whole-sequence-capable session: no native whole-sequence owner is available for this build/device")
	}
	// The legacy lane is exactly the backend-nil resident-Q4_K Metal session; the
	// backend lane is any session whose selected compute.Backend advertises the
	// whole-sequence prefill seam.
	backendLane := s.Backend != nil
	if !backendLane && (!s.Q4K || !s.MetalQ4K) {
		return report, errors.New("whole-token witness on the legacy lane requires a fresh resident-Q4_K Metal session")
	}
	for _, id := range prompt {
		if id < 0 || id >= s.M.Cfg.VocabSize {
			return report, errors.New("prompt ID outside vocabulary")
		}
	}
	cfg := s.M.Cfg
	cfg.LayerTypes = append([]string(nil), cfg.LayerTypes...)
	report.ModelConfig = &cfg
	// Consume the backend-neutral whole-sequence seam: the witness never names the
	// concrete Qwen35 Metal receipt or backend types. The adapter behind this
	// interface is the unchanged Metal path on the legacy lane, and the backend
	// whole-sequence prefill route on the backend lane.
	sequence := s.WholeSequence()
	if path := sequence.WholeSequencePath(); path != "" {
		capabilityPath = path
	}
	report.SequencePath = capabilityPath
	t := time.Now()
	if err = sequence.EnableWholeSequence(); err != nil {
		return report, err
	}
	report.Phases["session_setup"] = time.Since(t).Seconds()
	t = time.Now()
	logits := s.Prefill(prompt)
	report.Phases["prefill"] = time.Since(t).Seconds()
	t = time.Now()
	if executed, e := sequence.FinalizeWholeSequence(); e != nil || !executed {
		return report, fmt.Errorf("resident handoff executed=%v: %w", executed, e)
	}
	report.Phases["finalize"] = time.Since(t).Seconds()
	report.Prefill = sequence.WholeSequenceReceipt()
	if report.Prefill.Tokens != len(prompt) || !report.Prefill.CompletedWait {
		return report, fmt.Errorf("missing physical P%d prefill receipt: got tokens=%d completed_wait=%v", len(prompt), report.Prefill.Tokens, report.Prefill.CompletedWait)
	}
	for i := 0; i < steps; i++ {
		t = time.Now()
		id, e := wholeTokenGreedy(logits)
		if e != nil {
			return report, e
		}
		report.Phases["host_selection_and_receipt_bookkeeping"] += time.Since(t).Seconds()
		before := sequence.WholeSequenceReceipt()
		counts := sequence.WholeSequenceHandoffReceipt()
		base := s.SequencePosition()
		t = time.Now()
		logits = s.Step(id) // Includes the existing output head and cache bookkeeping.
		report.Phases["decode_with_head"] += time.Since(t).Seconds()
		t = time.Now()
		after := sequence.WholeSequenceReceipt()
		nextCounts := sequence.WholeSequenceHandoffReceipt()
		report.Handoff = nextCounts
		operation := wholeTokenOperation{WholeSequenceOperation: model.WholeSequenceOperation{Before: before, After: after, CountsBefore: counts, CountsAfter: nextCounts, CacheBefore: base, CacheAfter: s.SequencePosition()}}
		if backendLane {
			if err := validateWholeTokenBackendOperation(operation, route, sequence); err != nil {
				return report, err
			}
		} else if err := validateWholeTokenOperation(operation, route, sequence, report.SequencePath, report.ModelConfig); err != nil {
			return report, err
		}
		report.Operations = append(report.Operations, operation)
		if route == "whole-token" {
			report.Decode = append(report.Decode, after)
		}
		next, e := wholeTokenGreedy(logits)
		if e != nil {
			return report, e
		}
		report.Tokens = append(report.Tokens, id)
		report.GreedyNext = append(report.GreedyNext, next)
		report.Phases["host_selection_and_receipt_bookkeeping"] += time.Since(t).Seconds()
	}
	if backendLane {
		// The backend lane owns no per-token terminal Metal receipt; the honest
		// evidence is the whole-sequence route still reporting an executed,
		// available receipt after the finite decode loop, plus the finite-logits
		// check the greedy selection above already enforces at every step.
		final := sequence.WholeSequenceReceipt()
		if !final.Available || final.EvidenceState != sequence.WholeSequenceExecutedEvidence() {
			return report, errors.New("whole-token backend decode loop lost its qualifying whole-sequence route")
		}
	}
	report.PeakRSSBytes, err = peakRSSBytes()
	return report, err
}

func wholeTokenGreedy(logits []float32) (int, error) {
	if len(logits) == 0 {
		return 0, errors.New("empty logits")
	}
	best := 0
	for i, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return 0, errors.New("non-finite logits")
		}
		if v > logits[best] {
			best = i
		}
	}
	return best, nil
}

func runWholeTokenCLI(f *benchFlags, m *model.Model, started time.Time, newSession func() *model.Session) error {
	// Bind all loaded weights, including non-streamed synthetic/diagnostic stores,
	// to the existing idempotent lifetime helper before any identity can fail.
	if !streamQ4KEnabled(f) {
		f.bindWeightCloser(m.CloseWeights)
	}
	return runWithTransferredWeightLifetime(f, func() error {
		artifact, err := fileIdentity(*f.gguf)
		if err != nil {
			return err
		}
		source, binary, err := captureNativeBuild()
		if err != nil {
			return err
		}
		if source.Modified {
			return errors.New("whole-token artifact witness requires an immutable committed build; dirty diff identity cannot bind untracked sources")
		}
		prompt, err := parsePromptIDs(*wholeTokenPrompt)
		if err != nil {
			return err
		}
		session := newSession()
		host, err := captureNativeHostForSession(session)
		if err != nil {
			if session != nil {
				session.Close()
			}
			return err
		}
		report, runErr := runWholeToken(session, prompt, *f.decodeSteps, *wholeTokenRoute, started, f.closeTransferredWeights)
		report.Artifact, report.Source, report.Binary, report.Host = artifact, source, binary, host
		report.Controls = loadReportIdentity(f)
		report.Controls["argv"] = append([]string(nil), os.Args[1:]...)
		environment := make(map[string]string)
		for _, key := range nativeProfileDeniedEnvironment {
			if value, present := os.LookupEnv(key); present {
				environment[key] = value
			}
		}
		for _, key := range wholeTokenExecutionEnvironmentKeys() {
			if value, present := os.LookupEnv(key); present {
				environment[key] = value
			}
		}
		report.Controls["environment"] = environment
		options := make(map[string]string)
		flag.VisitAll(func(f *flag.Flag) { options[f.Name] = f.Value.String() })
		report.Controls["flags"] = options
		report.Controls["logical_cpus"] = runtime.NumCPU()
		report.Controls["gomaxprocs"] = runtime.GOMAXPROCS(0)
		report.Controls["workers"] = model.NumWorkers()
		report.Controls["q8_decode_workers"] = model.Q8DecodeWorkers()
		report.BindingSHA256, err = wholeTokenBinding(report)
		if err != nil {
			return errors.Join(runErr, err)
		}
		data, err := json.MarshalIndent(report, "", "  ")
		if err == nil {
			data, err = benchcli.MarshalReport(data)
		}
		if err == nil {
			err = os.WriteFile(*wholeTokenOut, append(data, '\n'), 0o600)
		}
		return errors.Join(runErr, err)
	})
}

// wholeTokenOperation embeds the backend-neutral operation pair retained in the
// serialized report so readback can reject stale receipts without relying on
// pointer identity after JSON decoding.
type wholeTokenOperation struct {
	model.WholeSequenceOperation
}

// validateWholeTokenOperation delegates to the backend-neutral model validator,
// reading the path and executed-evidence tokens from the seam rather than naming
// a concrete Qwen35/Metal constant. A nil sequence means readback of a serialized
// artifact: the caller supplies the capability token recorded at build time
// (report.SequencePath) so a fabricated path still fails.
func validateWholeTokenOperation(op wholeTokenOperation, route string, sequence model.WholeSequenceSession, recordedPath string, configs ...*model.Config) error {
	path := recordedPath
	executed := model.WholeSequenceEvidenceExecuted
	if sequence != nil {
		path = sequence.WholeSequencePath()
		executed = sequence.WholeSequenceExecutedEvidence()
	}
	if len(configs) != 0 {
		if configs[0] == nil && route == "per-layer" {
			return errors.New("per-layer report lacks model configuration")
		}
		if configs[0] != nil {
			return model.ValidateWholeSequenceOperationForConfig(route, path, executed, op.WholeSequenceOperation, *configs[0])
		}
	}
	return model.ValidateWholeSequenceOperation(route, path, executed, op.WholeSequenceOperation)
}

// validateWholeTokenBackendOperation is the backend lane's whole-token lockstep
// gate. A compute.Backend-selected session runs its prompt as one batched
// whole-sequence prefill and decodes through the HAL; it owns no per-token
// terminal Metal command-buffer receipt, so requiring the resident-Metal
// Tokens==1/CommandBuffers==1 lockstep would refuse a real backend. What this
// lane can honestly witness is: the sequence advanced exactly one position, the
// whole-sequence route still reports an executed/available receipt, and the
// prefill-level evidence is unchanged across the step (the route is a
// prefill-level fact, not a per-decode one). A backend that cannot hold the
// route fails FinalizeWholeSequence before this ever runs.
func validateWholeTokenBackendOperation(op wholeTokenOperation, route string, sequence model.WholeSequenceSession) error {
	if op.CacheAfter != op.CacheBefore+1 {
		return errors.New("whole-token backend Step did not advance exactly one sequence position")
	}
	switch route {
	case "whole-token":
		if !op.After.Available || op.After.EvidenceState != sequence.WholeSequenceExecutedEvidence() || !op.After.CompletedWait {
			return errors.New("whole-token backend Step lacks a live executed whole-sequence receipt; fallback is non-qualifying")
		}
		// The backend lane's receipt is prefill-level, so its tokens field tracks
		// the sequence position rather than a per-step command buffer. A zero-
		// progress step (no token advanced) is the corruption this rejects.
		if op.After.Tokens <= op.Before.Tokens {
			return errors.New("whole-token backend Step advanced no whole-sequence token")
		}
	case "per-layer":
		// The backend lane does not distinguish a per-layer source-control arm at
		// the receipt level; the route status is the same executed prefill. Only
		// the position advance is contract-bearing here.
	default:
		return errors.New("unknown whole-token route")
	}
	return nil
}

func wholeTokenBinding(report wholeTokenReport) (string, error) {
	report.BindingSHA256 = ""
	return sha256JSON(report)
}

// This validates an individual serialized observation, not source A/B
// comparability. Comparative qualification requires the separate pairing gate.
func validateWholeTokenReport(report wholeTokenReport) error {
	digest, err := wholeTokenBinding(report)
	if err != nil {
		return err
	}
	if report.BindingSHA256 == "" || digest != report.BindingSHA256 {
		return errors.New("whole-token report binding mismatch")
	}
	if report.Error != "" {
		return errors.New("whole-token report records failed execution")
	}
	if len(report.Operations) == 0 || len(report.Operations) != len(report.Tokens) {
		return errors.New("whole-token operations missing")
	}
	if report.ExpectedRoute == "whole-token" && report.SequencePath == "" {
		return errors.New("whole-token report records no capability path")
	}
	for _, op := range report.Operations {
		// A readback validates a serialized artifact: it pins each receipt to the
		// capability token the live session recorded at build time.
		if err := validateWholeTokenOperation(op, report.ExpectedRoute, nil, report.SequencePath, report.ModelConfig); err != nil {
			return err
		}
	}
	return nil
}

// Missing entries mean unset; a literal zero remains distinct in the report.
func wholeTokenExecutionEnvironmentKeys() []string {
	return []string{"FAK_METAL_STREAM_Q4K", "FAK_Q4K", nativeProfileSequenceSelector, nativeProfileDecodeHandoffControl,
		"FAK_GGUF_MMAP", "FAK_QWEN35_WHOLE_TOKEN_DECODE", "FAK_QWEN35_WHOLE_TOKEN_GEMV", "FAK_QWEN35_WHOLE_TOKEN_GEMV_VEC", "FAK_Q4K_GEMV_KERNEL", "FAK_QWEN35_WHOLE_TOKEN_POOL", "FAK_QWEN35_WHOLE_TOKEN_GDN_FUSED",
		"FAK_QWEN35_WHOLE_TOKEN_FLUSH", "FAK_QWEN35_WHOLE_TOKEN_HEAD", "FAK_QWEN35_DECODE_DKV"}
}
