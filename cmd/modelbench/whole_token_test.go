package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/metalgemm"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func TestWholeTokenWitnessUsesPromotedP1AndPreservesProfilerMode(t *testing.T) {
	// The promoted-P1 resident graph is a Metal-only instrument; the off-Metal
	// backend lane (Linux CPU / ROCm / Vulkan) is covered by
	// TestWholeTokenRunsWithoutMetal. On darwin this remains the physical oracle.
	if runtime.GOOS != "darwin" {
		t.Skipf("resident-Metal whole-token oracle requires darwin/arm64+cgo, this host is %s", runtime.GOOS)
	}
	if !metalgemm.Available() {
		t.Fatal("physical Metal device required")
	}
	cfg := model.Config{
		HiddenSize: 256, NumLayers: 4, NumHeads: 4, NumKVHeads: 2,
		HeadDim: 64, IntermediateSize: 256, VocabSize: 512,
		RMSNormEps: 1e-5, RopeTheta: 10000, TieWordEmbeddings: true, EOSTokenID: -1,
		LayerTypes:          []string{"linear_attention", "linear_attention", "linear_attention", "full_attention"},
		LinearConvKernelDim: 3, LinearKeyHeadDim: 64, LinearNumKeyHeads: 2,
		LinearValueHeadDim: 64, LinearNumValueHeads: 4, AttnOutputGate: true,
		FullAttentionInterval: 4, NormGain1p: true, QKNorm: true,
	}
	m := model.NewSynthetic(cfg)
	var closeOnce sync.Once
	closeCalls := 0
	closeWeights := func() (err error) {
		closeOnce.Do(func() { closeCalls++; err = m.CloseWeights() })
		return err
	}
	t.Cleanup(func() {
		if err := closeWeights(); err != nil {
			t.Error(err)
		}
	})
	m.Quantize()
	newSession := func() *model.Session {
		s := m.NewSession()
		s.Q4K, s.Metal, s.MetalQ4K = true, true, true
		return s
	}
	// Existing profile behavior still opts into per-layer phase observation.
	profileSession := newSession()
	profiler, err := configureNativeProfileSession(profileSession, map[string]string{
		nativeProfileSequenceSelector:     nativeProfileSelectorOn,
		nativeProfileDecodeHandoffControl: model.Qwen35DecodeHandoffAuto.String(),
	})
	profileSession.Close()
	if err != nil || profiler == nil || profileSession.PhaseProfiler != profiler {
		t.Fatalf("existing profiler mode changed: profiler=%v err=%v", profiler, err)
	}
	prompt := make([]int, 32)
	for i := range prompt {
		prompt[i] = (i*19 + 7) % cfg.VocabSize
	}
	report, err := runWholeToken(newSession(), prompt, 2, "whole-token", time.Now(), closeWeights)
	if err != nil {
		t.Fatal(err)
	}
	if closeCalls != 1 || report.Prefill.Tokens != 32 || len(report.Decode) != 2 || len(report.Tokens) != 2 || len(report.GreedyNext) != 2 || report.Handoff.BlockAcceptedCalls != 2 {
		t.Fatalf("runner omitted lifecycle/execution proof: %+v closes=%d", report, closeCalls)
	}
	var totalPhases float64
	for _, phase := range []string{"load_setup", "session_setup", "prefill", "finalize", "decode_with_head", "host_selection_and_receipt_bookkeeping", "cleanup"} {
		if report.Phases[phase] <= 0 {
			t.Fatalf("missing measured %s phase", phase)
		}
		totalPhases += report.Phases[phase]
	}
	if report.TotalSeconds < totalPhases || report.PeakRSSBytes == 0 {
		t.Fatalf("incomplete total/memory: %+v", report)
	}
	for _, receipt := range report.Decode {
		if receipt.Tokens != 1 || !receipt.CompletedWait || receipt.IntermediateReadbacks != 0 {
			t.Fatalf("missing physical P1: %+v", receipt)
		}
	}
	t.Logf("device=%s phases=%v P1=%+v", report.Device, report.Phases, report.Decode)
}

func TestWholeTokenSerializedReceiptRejectsStaleAndTamperedEvidence(t *testing.T) {
	op := wholeTokenOperation{WholeSequenceOperation: model.WholeSequenceOperation{CacheBefore: 32, CacheAfter: 33}}
	op.Before.Tokens = 32
	// A real serialized report carries the runtime's concrete capability path, which
	// the report also records at build time; readback must pin to that recorded token.
	const sequencePath = "metal/qwen35-gdn-preprojected-sequence-v1"
	op.After = model.WholeSequenceReceipt{Tokens: 1, Committed: true, CompletedWait: true, CommandBuffers: 1, TerminalWaits: 1, TerminalReadbacks: 1, Path: sequencePath, EvidenceState: model.WholeSequenceEvidenceExecuted}
	op.CountsAfter.BlockAcceptedCalls = 1
	report := wholeTokenReport{ExpectedRoute: "whole-token", SequencePath: sequencePath, Tokens: []int{7}, Operations: []wholeTokenOperation{op}}
	report.BindingSHA256, _ = wholeTokenBinding(report)
	data, err := json.Marshal(report)
	if err != nil {
		t.Fatal(err)
	}
	var decoded wholeTokenReport
	if err = json.Unmarshal(data, &decoded); err != nil {
		t.Fatal(err)
	}
	if err = validateWholeTokenReport(decoded); err != nil {
		t.Fatal(err)
	}
	decoded.Tokens[0]++
	if validateWholeTokenReport(decoded) == nil {
		t.Fatal("accepted tampered serialized report")
	}
	decoded.Operations[0].Before = decoded.Operations[0].After
	decoded.BindingSHA256, _ = wholeTokenBinding(decoded)
	if validateWholeTokenReport(decoded) == nil {
		t.Fatal("accepted stale receipt with a recomputed binding")
	}
	// A fabricated capability path must not revalidate even with a recomputed
	// binding: readback pins the receipt to the token the report recorded.
	fabricated := report
	fabricated.Operations = append([]wholeTokenOperation(nil), op)
	fabricated.Operations[0].After.Path = "fabricated/other-backend-v1"
	fabricated.Operations[0].Before.Path = "fabricated/other-backend-v1"
	fabricated.BindingSHA256, _ = wholeTokenBinding(fabricated)
	if validateWholeTokenReport(fabricated) == nil {
		t.Fatal("accepted a receipt with a fabricated capability path and recomputed binding")
	}
	op.After = op.Before
	op.CountsAfter.ResidentAcceptedCalls = 0
	op.CountsAfter.BlockAcceptedCalls = 2
	if validateWholeTokenOperation(op, "per-layer", nil, sequencePath) == nil {
		t.Fatal("accepted two block calls for one Step")
	}
	op.CountsAfter.BlockAcceptedCalls = 1
	if err := validateWholeTokenOperation(op, "per-layer", nil, sequencePath); err != nil {
		t.Fatal(err)
	}
}

// deviceIdentitySeamBackend is a fake compute.Backend whose Name/Tier are fixture
// values, so the whole-token device-identity seam can be exercised with no Metal
// device and no registration side effects.
type deviceIdentitySeamBackend struct {
	compute.Backend
	name, tier string
}

func (b deviceIdentitySeamBackend) Name() string { return b.name }
func (b deviceIdentitySeamBackend) Tier() string { return b.tier }

func TestWholeTokenDeviceIdentitySeam(t *testing.T) {
	fallback := metalgemm.DeviceName()

	if got := wholeTokenDeviceIdentity(&model.Session{
		Backend: deviceIdentitySeamBackend{Backend: compute.Default(), name: "fixture-dev", tier: "fixture-tier"},
	}); got != "fixture-dev/fixture-tier" {
		t.Fatalf("backend name/tier identity = %q, want %q", got, "fixture-dev/fixture-tier")
	}

	if got := wholeTokenDeviceIdentity(&model.Session{
		Backend: deviceIdentitySeamBackend{Backend: compute.Default(), name: "fixture-dev", tier: ""},
	}); got != "fixture-dev" {
		t.Fatalf("backend name-only identity = %q, want %q", got, "fixture-dev")
	}

	if got := wholeTokenDeviceIdentity(&model.Session{}); got != fallback {
		t.Fatalf("nil backend identity = %q, want legacy fallback %q", got, fallback)
	}

	if got := wholeTokenDeviceIdentity(nil); got != fallback {
		t.Fatalf("nil session identity = %q, want legacy fallback %q", got, fallback)
	}
}

// wholeTokenBackendFixture is a non-Metal compute.Backend that advertises the
// whole-sequence prefill seam (the TICKET-02 route) and structurally implements
// the Qwen35 GDN contract, so the whole-token witness can run end-to-end on any
// host — Linux CPU included. It owns no GPU kernel: matmuls and attention run on
// the embedded cpu-ref backend, and its sequence/GDN bodies return finite,
// deterministic values. It is a routing fixture, not a model-quality witness.
type wholeTokenBackendFixture struct {
	compute.Backend
	m             *model.Model
	sequenceCalls int
	gdnCalls      int
}

func (b *wholeTokenBackendFixture) Name() string                    { return "linux-cpu-fixture" }
func (b *wholeTokenBackendFixture) Tier() string                    { return "fixture" }
func (b *wholeTokenBackendFixture) Class() compute.CorrectnessClass { return compute.Approx }
func (*wholeTokenBackendFixture) Qwen35GDNPath() string             { return model.Qwen35GDNCUDAPath }

// Qwen35SequencePrefill appends KV rows and returns finite resident products,
// mirroring the model package's recording fixture without any device.
func (b *wholeTokenBackendFixture) Qwen35SequencePrefill(req compute.Qwen35SequencePrefillRequest) (compute.Qwen35SequencePrefillResult, error) {
	b.sequenceCalls++
	for token := range req.TokenIDs {
		pos := req.StartPos + token
		// Like the device sequence paths, only full-attention layers append, at their compact index.
		compact := 0
		for _, layer := range req.Layers {
			if layer.Linear {
				continue
			}
			width := req.NumKVHeads * req.HeadDim
			z := compute.NewF32(b.Backend, []int{width}, make([]float32, width))
			req.KV.AppendKV(compact, z, z, z, pos)
			compact++
		}
	}
	hidden := compute.NewF32(b.Backend, []int{req.Hidden}, make([]float32, req.Hidden))
	var logits compute.Tensor
	if req.NeedLogits {
		logits = compute.NewF32(b.Backend, []int{b.m.Cfg.VocabSize}, make([]float32, b.m.Cfg.VocabSize))
	}
	return compute.Qwen35SequencePrefillResult{LastHidden: hidden, Logits: logits, Tokens: len(req.TokenIDs)}, nil
}

// Qwen35GDNDecode honors the in-place state contract and returns a finite output
// of the correct width; the decode loop's finiteness is what the witness checks,
// not numeric quality.
func (b *wholeTokenBackendFixture) Qwen35GDNDecode(
	normalizedInput,
	inProjQKV, inProjZ, inProjB, inProjA,
	conv1D, aLog, dtBias, norm, outProj,
	convState, recurrentState compute.Tensor,
	numKeyHeads, numValueHeads, keyHeadDim, valueHeadDim, convKernel int,
	rmsNormEpsilon float32,
) (output, nextConvState, nextRecurrentState compute.Tensor, err error) {
	b.gdnCalls++
	width := len(b.Backend.Read(normalizedInput))
	if width == 0 {
		width = b.m.Cfg.HiddenSize
	}
	out := compute.NewF32(b.Backend, []int{width}, make([]float32, width))
	return out, convState, recurrentState, nil
}

// wholeTokenSequenceBackend is the same fixture with the whole-sequence prefill
// capability advertised. The two-type split is deliberate: a Go interface is
// satisfied statically, so "this backend provides no whole-sequence owner" must
// be a type that does not implement the path marker at all — exactly how a real
// non-sequence backend presents itself to the admission gate.
type wholeTokenSequenceBackend struct {
	wholeTokenBackendFixture
}

func (*wholeTokenSequenceBackend) Qwen35SequencePrefillPath() string {
	return compute.Qwen35SequencePrefillPath
}

// wholeTokenFixtureCfg is a small Qwen3.5 GDN hybrid whose vocabulary is large
// enough for 32 distinct prompt IDs and whose full-attention layer exercises the
// standard HAL attention path.
func wholeTokenFixtureCfg() model.Config {
	return model.Config{
		HiddenSize: 32, NumLayers: 4, NumHeads: 4, NumKVHeads: 2,
		HeadDim: 8, IntermediateSize: 64, VocabSize: 97,
		RMSNormEps: 1e-5, RopeTheta: 10000, TieWordEmbeddings: true, EOSTokenID: -1,
		LayerTypes:          []string{"linear_attention", "linear_attention", "linear_attention", "full_attention"},
		LinearConvKernelDim: 3, LinearKeyHeadDim: 8, LinearNumKeyHeads: 2,
		LinearValueHeadDim: 8, LinearNumValueHeads: 4, AttnOutputGate: true,
		FullAttentionInterval: 4, NormGain1p: true,
	}
}

func wholeTokenFixturePrompt(vocab int) []int {
	prompt := make([]int, 32)
	for i := range prompt {
		prompt[i] = (i*19 + 7) % vocab
	}
	return prompt
}

// TestWholeTokenRunsWithoutMetal drives the whole-token witness end-to-end on a
// compute.Backend-selected session: no Metal device, no backend-nil legacy lane.
// It asserts a finite decode loop, an honest non-empty Device stamped from the
// selected backend, and a typed refusal when the selected backend advertises no
// whole-sequence owner.
func TestWholeTokenRunsWithoutMetal(t *testing.T) {
	cfg := wholeTokenFixtureCfg()
	m := model.NewSynthetic(cfg)
	var closeOnce sync.Once
	closeCalls := 0
	closeWeights := func() (err error) {
		closeOnce.Do(func() { closeCalls++; err = m.CloseWeights() })
		return err
	}
	t.Cleanup(func() {
		if err := closeWeights(); err != nil {
			t.Error(err)
		}
	})

	be := &wholeTokenSequenceBackend{wholeTokenBackendFixture: wholeTokenBackendFixture{Backend: compute.Default(), m: m}}
	session, err := m.NewBackendSessionChecked(be)
	if err != nil {
		t.Fatalf("backend-selected session refused on the whole-sequence lane: %v", err)
	}
	if path, admissible := session.WholeSequenceCapability(); !admissible || path != compute.Qwen35SequencePrefillPath {
		t.Fatalf("backend whole-sequence capability = %q admissible=%t, want %q", path, admissible, compute.Qwen35SequencePrefillPath)
	}
	session.Close()

	report, err := runWholeToken(m.NewBackendSession(be), wholeTokenFixturePrompt(cfg.VocabSize), 3, "whole-token", time.Now(), closeWeights)
	if err != nil {
		t.Fatalf("off-Metal whole-token witness failed: %v", err)
	}
	if (report.Device != "linux-cpu-fixture/fixture") && (report.Device != "linux-cpu-fixture") {
		t.Fatalf("device identity = %q, want the selected backend stamp", report.Device)
	}
	if report.SequencePath != compute.Qwen35SequencePrefillPath {
		t.Fatalf("sequence path = %q, want the backend whole-sequence route", report.SequencePath)
	}
	if len(report.Tokens) != 3 || len(report.GreedyNext) != 3 || len(report.Operations) != 3 {
		t.Fatalf("decode loop did not run %d finite steps: %+v", 3, report)
	}
	if report.Prefill.Tokens != 32 || !report.Prefill.CompletedWait || !report.Prefill.Available {
		t.Fatalf("missing backend P32 prefill evidence: %+v", report.Prefill)
	}
	if report.PeakRSSBytes == 0 {
		t.Fatalf("missing peak-RSS evidence: %+v", report)
	}
	if be.sequenceCalls != 1 {
		t.Fatalf("backend sequence prefill calls = %d, want exactly one whole-prompt call", be.sequenceCalls)
	}
	if be.gdnCalls == 0 {
		t.Fatal("decode loop did not exercise the linear-attention GDN route")
	}
	// Greedy selection above rejects non-finite logits per step, so a completed
	// loop with recorded tokens IS the finite-decode assertion.
	for _, id := range report.Tokens {
		if id < 0 || id >= cfg.VocabSize {
			t.Fatalf("forwarded token id %d outside vocabulary", id)
		}
	}
	t.Logf("device=%s path=%s phases=%v", report.Device, report.SequencePath, report.Phases)
}

// TestWholeTokenRefusesBackendWithoutWholeSequence is the Quarantined Fallback
// witness: a backend that advertises no whole-sequence owner is refused with a
// typed admission error before any prompt byte is consumed — never silently run
// through a per-layer host fallback.
func TestWholeTokenRefusesBackendWithoutWholeSequence(t *testing.T) {
	cfg := wholeTokenFixtureCfg()
	m := model.NewSynthetic(cfg)
	t.Cleanup(func() { _ = m.CloseWeights() })

	be := &wholeTokenBackendFixture{Backend: compute.Default(), m: m}
	session, err := m.NewBackendSessionChecked(be)
	if err != nil {
		t.Fatalf("session construction: %v", err)
	}
	if path, admissible := session.WholeSequenceCapability(); admissible || path != "" {
		t.Fatalf("capability = %q admissible=%t, want no whole-sequence owner", path, admissible)
	}
	session.Close()

	report, err := runWholeToken(m.NewBackendSession(be), wholeTokenFixturePrompt(cfg.VocabSize), 2, "whole-token", time.Now(), nil)
	if err == nil {
		t.Fatalf("accepted a backend with no whole-sequence owner: %+v", report)
	}
	if !strings.Contains(err.Error(), "whole-sequence-capable") {
		t.Fatalf("refusal is not typed/named: %v", err)
	}
	if be.sequenceCalls != 0 || be.gdnCalls != 0 {
		t.Fatalf("refused witness still executed: sequence=%d gdn=%d", be.sequenceCalls, be.gdnCalls)
	}
}

// TestWholeTokenDeepSeekV41Admission is the V4.1 admission witness: a DeepSeek
// V4.1 Flash session is admitted to the whole-sequence seam and refused by name
// with a TYPED, non-qualifying report — never a silent per-layer fallback and
// never routed through the Qwen35 backend adapter. The negative control proves
// the refusal is architecture-keyed (a Qwen35 hybrid config returns no V4.1
// reason), not a blanket refusal.
func TestWholeTokenDeepSeekV41Admission(t *testing.T) {
	cfg := wholeTokenFixtureCfg()
	m := model.NewSynthetic(cfg)
	t.Cleanup(func() { _ = m.CloseWeights() })
	// Model.Cfg is an exported value field, so the architecture key is settable
	// from package main without constructing the full official V4.1 wrapper.
	m.Cfg.ModelType = "deepseek_v41"

	if !m.Cfg.IsDeepSeekV41() {
		t.Fatal("fixture config is not recognized as DeepSeek V4.1")
	}
	// Not-mis-admitted-as-Qwen regression: even though this synthetic fixture
	// still carries linear_attention layers (so IsQwen35Hybrid stays true), the
	// V4.1 identity must win at the admission seam — the session exposes no
	// Qwen35 capability and carries the typed V4.1 refusal instead.

	session := m.NewSession()
	t.Cleanup(session.Close)
	if path, admissible := session.WholeSequenceCapability(); admissible || path != "" {
		t.Fatalf("V4.1 capability = %q admissible=%t, want refused", path, admissible)
	}
	reason := session.WholeSequenceUnsupportedReason()
	if reason == nil {
		t.Fatal("V4.1 session exposed no typed whole-sequence refusal")
	}
	if !errors.Is(reason, model.ErrV41WholeSequenceUnsupported) {
		t.Fatalf("refusal is not typed as ErrV41WholeSequenceUnsupported: %v", reason)
	}

	report, err := runWholeToken(session, wholeTokenFixturePrompt(cfg.VocabSize), 2, "whole-token", time.Now(), nil)
	if err == nil {
		t.Fatalf("V4.1 session was admitted to the whole-token witness: %+v", report)
	}
	if !errors.Is(err, model.ErrV41WholeSequenceUnsupported) {
		t.Fatalf("refusal is not the typed V4.1 refusal: %v", err)
	}
	if report.Error == "" {
		t.Fatal("non-qualifying V4.1 report did not record the refusal")
	}
	if report.SequencePath != "" {
		t.Fatalf("non-qualifying V4.1 report claimed a sequence path %q", report.SequencePath)
	}
	if len(report.Tokens) != 0 || len(report.Operations) != 0 {
		t.Fatalf("refused V4.1 witness still executed: tokens=%d operations=%d", len(report.Tokens), len(report.Operations))
	}

	// Negative control: the unchanged Qwen35 fixture is not hit by the V4.1
	// refusal, so the branch is keyed on architecture, not blanket.
	qm := model.NewSynthetic(wholeTokenFixtureCfg())
	t.Cleanup(func() { _ = qm.CloseWeights() })
	qs := qm.NewSession()
	t.Cleanup(qs.Close)
	if r := qs.WholeSequenceUnsupportedReason(); r != nil {
		t.Fatalf("Qwen35 fixture hit by the V4.1 refusal: %v", r)
	}
}

// TestWholeTokenDeepSeekV41BackendLaneRefused is the non-vacuous witness for the
// V4.1-first admission branch: on a BACKEND-SELECTED V4.1 hybrid session — one
// whose backend advertises Qwen35SequencePrefillPath() and whose fixture still
// carries linear_attention layers (so IsQwen35Hybrid stays true) — the V4.1
// identity must win at the admission seam. Without the V4.1-first guard in
// WholeSequenceCapability this predicate reaches the s.Backend != nil branch and
// returns (Qwen35SequencePrefillPath, true), silently mis-admitting a V4.1
// session onto the Qwen35 backend adapter; the guard makes it return ("", false).
func TestWholeTokenDeepSeekV41BackendLaneRefused(t *testing.T) {
	cfg := wholeTokenFixtureCfg()
	m := model.NewSynthetic(cfg)
	t.Cleanup(func() { _ = m.CloseWeights() })
	m.Cfg.ModelType = "deepseek_v41"
	if !m.Cfg.IsDeepSeekV41() {
		t.Fatal("fixture config is not recognized as DeepSeek V4.1")
	}

	be := &wholeTokenSequenceBackend{wholeTokenBackendFixture: wholeTokenBackendFixture{Backend: compute.Default(), m: m}}
	session, err := m.NewBackendSessionChecked(be)
	if err != nil {
		t.Fatalf("backend-selected V4.1 session construction: %v", err)
	}
	t.Cleanup(session.Close)

	// THIS assertion fails before commit a56d9e143's model change (the old
	// predicate order reaches the s.Backend != nil branch and returns the Qwen35
	// sequence path as admissible) and passes after it. It guards the silent
	// mis-admission of a V4.1 session onto the Qwen35 backend adapter.
	if path, admissible := session.WholeSequenceCapability(); admissible || path != "" {
		t.Fatalf("V4.1 backend-lane capability = %q admissible=%t, want refused", path, admissible)
	}
	reason := session.WholeSequenceUnsupportedReason()
	if reason == nil {
		t.Fatal("V4.1 backend-lane session exposed no typed whole-sequence refusal")
	}
	if !errors.Is(reason, model.ErrV41WholeSequenceUnsupported) {
		t.Fatalf("refusal is not typed as ErrV41WholeSequenceUnsupported: %v", reason)
	}

	report, err := runWholeToken(session, wholeTokenFixturePrompt(cfg.VocabSize), 2, "whole-token", time.Now(), nil)
	if err == nil {
		t.Fatalf("V4.1 backend-lane session was admitted to the whole-token witness: %+v", report)
	}
	if !errors.Is(err, model.ErrV41WholeSequenceUnsupported) {
		t.Fatalf("refusal is not the typed V4.1 refusal: %v", err)
	}
	if report.SequencePath != "" {
		t.Fatalf("non-qualifying V4.1 backend-lane report claimed a sequence path %q", report.SequencePath)
	}
	if len(report.Tokens) != 0 || len(report.Operations) != 0 {
		t.Fatalf("refused V4.1 backend-lane witness still executed: tokens=%d operations=%d", len(report.Tokens), len(report.Operations))
	}
	// The refusal happens before any prompt byte or device work: the backend
	// fixture must have executed nothing.
	if be.sequenceCalls != 0 || be.gdnCalls != 0 {
		t.Fatalf("refused V4.1 backend-lane witness still executed: sequence=%d gdn=%d", be.sequenceCalls, be.gdnCalls)
	}
}

// TestValidateWholeTokenFlagsAdmitsBackendLane pins the flag gate: the legacy
// lane still demands -metal, a named backend must omit -metal, and the backend
// lane no longer requires -metal to select the witness.
func TestValidateWholeTokenFlagsAdmitsBackendLane(t *testing.T) {
	f := testCompleteBenchFlags()
	*wholeTokenOut = "witness.json"
	*wholeTokenPrompt = "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32"
	t.Cleanup(func() { *wholeTokenOut = "" })
	*f.gguf, *f.q4k, *f.decodeSteps = "model.gguf", true, 2

	*f.backendName, *f.metal = "legacy", false
	if err := validateWholeTokenFlags(f); err == nil {
		t.Fatal("legacy lane without -metal was admitted")
	}
	*f.backendName, *f.metal = "legacy", true
	if err := validateWholeTokenFlags(f); err != nil {
		t.Fatalf("legacy Metal lane refused: %v", err)
	}
	*f.backendName, *f.metal = "vulkan", false
	if err := validateWholeTokenFlags(f); err != nil {
		t.Fatalf("named backend lane refused: %v", err)
	}
	*f.backendName, *f.metal = "vulkan", true
	if err := validateWholeTokenFlags(f); err == nil {
		t.Fatal("-metal with a named -backend was admitted")
	}
}

func TestWholeTokenControlUsesConfiguredBlockCountAndRecordsSelector(t *testing.T) {
	cfg := model.Config{NumLayers: 4, LayerTypes: []string{"linear_attention", "linear_attention", "linear_attention", "full_attention"}}
	op := wholeTokenOperation{WholeSequenceOperation: model.WholeSequenceOperation{CacheBefore: 32, CacheAfter: 33}}
	op.Before.Tokens = 32
	op.After = op.Before
	op.CountsAfter.BlockAcceptedCalls = 3
	if err := validateWholeTokenOperation(op, "per-layer", nil, "", &cfg); err != nil {
		t.Fatal(err)
	}
	for _, count := range []uint64{0, 1, 2, 4} {
		op.CountsAfter.BlockAcceptedCalls = count
		if validateWholeTokenOperation(op, "per-layer", nil, "", &cfg) == nil {
			t.Fatalf("accepted %d blocks for three linear layers", count)
		}
	}
	op.CountsAfter.BlockAcceptedCalls = 3
	report := wholeTokenReport{ExpectedRoute: "per-layer", ModelConfig: &cfg, Tokens: []int{7}, Operations: []wholeTokenOperation{op}}
	report.BindingSHA256, _ = wholeTokenBinding(report)
	raw, err := json.Marshal(report)
	if err != nil {
		t.Fatal(err)
	}
	var decoded wholeTokenReport
	if err = json.Unmarshal(raw, &decoded); err != nil {
		t.Fatal(err)
	}
	if err = validateWholeTokenReport(decoded); err != nil {
		t.Fatal(err)
	}
	decoded.ModelConfig = nil
	decoded.BindingSHA256, _ = wholeTokenBinding(decoded)
	if validateWholeTokenReport(decoded) == nil {
		t.Fatal("accepted missing configuration")
	}
	cfg.LayerTypes = cfg.LayerTypes[:3]
	if validateWholeTokenOperation(op, "per-layer", nil, "", &cfg) == nil {
		t.Fatal("accepted incomplete layer configuration")
	}
	keys := map[string]bool{}
	for _, key := range wholeTokenExecutionEnvironmentKeys() {
		keys[key] = true
	}
	for _, key := range []string{"FAK_QWEN35_WHOLE_TOKEN_DECODE", "FAK_QWEN35_WHOLE_TOKEN_GEMV", "FAK_QWEN35_WHOLE_TOKEN_GEMV_VEC", "FAK_Q4K_GEMV_KERNEL", "FAK_QWEN35_WHOLE_TOKEN_POOL", "FAK_QWEN35_WHOLE_TOKEN_GDN_FUSED", "FAK_GGUF_MMAP"} {
		if !keys[key] {
			t.Fatalf("unrecorded control %s", key)
		}
	}
}

func makeWholeTokenPrompt(n, vocab int) []int {
	prompt := make([]int, n)
	for i := range prompt {
		prompt[i] = (i*19 + 7) % vocab
	}
	return prompt
}

func makeWholeTokenPromptCSV(n int) string {
	parts := make([]string, n)
	for i := range parts {
		parts[i] = strconv.Itoa(i + 1)
	}
	return strings.Join(parts, ",")
}

// TestWholeTokenShapeGeneralization verifies the parameterized whole-token
// witness envelope: P in 1..512 (P=1, P=32, P=64 and over-bound P refusal),
// the named decode-step budget (and over-bound T refusal), composition with
// -preflight and -smoke, and continued refusal of mutually exclusive modes.
func TestWholeTokenShapeGeneralization(t *testing.T) {
	cfg := wholeTokenFixtureCfg()
	m := model.NewSynthetic(cfg)
	t.Cleanup(func() { _ = m.CloseWeights() })

	// 1. Parameterized prompt lengths P=2, P=32, P=64 execute end-to-end on the
	// backend whole-sequence lane, record PromptLen == P, and assert
	// Prefill.Tokens == len(prompt).
	for _, pLen := range []int{2, 32, 64} {
		be := &wholeTokenSequenceBackend{wholeTokenBackendFixture: wholeTokenBackendFixture{Backend: compute.Default(), m: m}}
		report, err := runWholeToken(m.NewBackendSession(be), makeWholeTokenPrompt(pLen, cfg.VocabSize), 2, "whole-token", time.Now(), nil)
		if err != nil {
			t.Fatalf("P=%d whole-token run failed: %v", pLen, err)
		}
		if report.PromptLen != pLen || len(report.Prompt) != pLen {
			t.Fatalf("P=%d report recorded prompt_len=%d len(prompt)=%d", pLen, report.PromptLen, len(report.Prompt))
		}
		if report.Prefill.Tokens != pLen || !report.Prefill.CompletedWait {
			t.Fatalf("P=%d prefill receipt = %+v, want Tokens=%d CompletedWait=true", pLen, report.Prefill, pLen)
		}
		if len(report.Tokens) != 2 || len(report.Operations) != 2 {
			t.Fatalf("P=%d decode steps = tokens:%d ops:%d, want 2", pLen, len(report.Tokens), len(report.Operations))
		}
	}

	// P=1 is admitted by the whole-token shape envelope (PromptLen == 1, never
	// refused as out-of-bounds). On the backend fixture, internal/model's
	// tryQwen35SequencePrefill requires len(ids) >= 2, so FinalizeWholeSequence
	// honestly reports executed=false rather than fabricating a P1 prefill receipt.
	{
		be := &wholeTokenSequenceBackend{wholeTokenBackendFixture: wholeTokenBackendFixture{Backend: compute.Default(), m: m}}
		report, err := runWholeToken(m.NewBackendSession(be), makeWholeTokenPrompt(1, cfg.VocabSize), 2, "whole-token", time.Now(), nil)
		if errors.Is(err, errWholeTokenPromptOutOfBounds) {
			t.Fatalf("P=1 was refused by shape envelope: %v", err)
		}
		if report.PromptLen != 1 || len(report.Prompt) != 1 {
			t.Fatalf("P=1 report recorded prompt_len=%d len(prompt)=%d", report.PromptLen, len(report.Prompt))
		}
		if err == nil {
			if report.Prefill.Tokens != 1 || !report.Prefill.CompletedWait {
				t.Fatalf("P=1 prefill receipt = %+v, want Tokens=1 CompletedWait=true", report.Prefill)
			}
		} else if !strings.Contains(err.Error(), "resident handoff executed=false") {
			t.Fatalf("P=1 unexpected error: %v", err)
		}
	}

	// 2. Out-of-bounds prompt lengths (P=0 and P=wholeTokenMaxPromptTokens+1)
	// are refused with a typed error before any backend work executes.
	for _, badP := range []int{0, wholeTokenMaxPromptTokens + 1} {
		be := &wholeTokenSequenceBackend{wholeTokenBackendFixture: wholeTokenBackendFixture{Backend: compute.Default(), m: m}}
		_, err := runWholeToken(m.NewBackendSession(be), makeWholeTokenPrompt(badP, cfg.VocabSize), 2, "whole-token", time.Now(), nil)
		if !errors.Is(err, errWholeTokenPromptOutOfBounds) {
			t.Fatalf("P=%d err = %v, want errWholeTokenPromptOutOfBounds", badP, err)
		}
		if be.sequenceCalls != 0 || be.gdnCalls != 0 {
			t.Fatalf("P=%d refused run still executed: sequence=%d gdn=%d", badP, be.sequenceCalls, be.gdnCalls)
		}
	}

	// 3. Flag validation: save and restore package-level flags cleanly.
	origOut, origRoute, origPrompt, origMaxSteps := *wholeTokenOut, *wholeTokenRoute, *wholeTokenPrompt, *wholeTokenMaxSteps
	t.Cleanup(func() {
		*wholeTokenOut, *wholeTokenRoute, *wholeTokenPrompt, *wholeTokenMaxSteps = origOut, origRoute, origPrompt, origMaxSteps
	})

	newValidFlags := func() *benchFlags {
		f := testCompleteBenchFlags()
		*f.gguf, *f.q4k, *f.decodeSteps = "model.gguf", true, 4
		*f.backendName, *f.metal = "vulkan", false
		return f
	}

	*wholeTokenOut = "witness.json"
	*wholeTokenRoute = "whole-token"
	*wholeTokenMaxSteps = wholeTokenMaxDecodeSteps

	// Valid prompt lengths at the flag boundary (P=1, P=32, P=64).
	for _, pLen := range []int{1, 32, 64} {
		*wholeTokenPrompt = makeWholeTokenPromptCSV(pLen)
		if err := validateWholeTokenFlags(newValidFlags()); err != nil {
			t.Fatalf("validateWholeTokenFlags refused P=%d: %v", pLen, err)
		}
	}

	// Over-bound prompt length refused with typed error at the flag boundary.
	*wholeTokenPrompt = makeWholeTokenPromptCSV(wholeTokenMaxPromptTokens + 1)
	if err := validateWholeTokenFlags(newValidFlags()); !errors.Is(err, errWholeTokenPromptOutOfBounds) {
		t.Fatalf("over-bound P err = %v, want errWholeTokenPromptOutOfBounds", err)
	}

	// Over-bound decode steps refused with typed error under default budget,
	// extendable up to wholeTokenHardMaxDecodeSteps via -whole-token-max-steps.
	*wholeTokenPrompt = makeWholeTokenPromptCSV(32)
	overT := newValidFlags()
	*overT.decodeSteps = wholeTokenMaxDecodeSteps + 1
	if err := validateWholeTokenFlags(overT); !errors.Is(err, errWholeTokenDecodeStepsOutOfBounds) {
		t.Fatalf("over-bound T err = %v, want errWholeTokenDecodeStepsOutOfBounds", err)
	}
	*wholeTokenMaxSteps = 128
	if err := validateWholeTokenFlags(overT); err != nil {
		t.Fatalf("extended -whole-token-max-steps=128 refused T=%d: %v", *overT.decodeSteps, err)
	}
	*wholeTokenMaxSteps = wholeTokenHardMaxDecodeSteps + 1
	if err := validateWholeTokenFlags(overT); !errors.Is(err, errWholeTokenDecodeStepsOutOfBounds) {
		t.Fatalf("over hard max-steps err = %v, want errWholeTokenDecodeStepsOutOfBounds", err)
	}
	*wholeTokenMaxSteps = wholeTokenMaxDecodeSteps

	// 4. Composed-mode acceptance: -preflight and -smoke compose cleanly.
	withPreflight := newValidFlags()
	*withPreflight.preflight = true
	if err := validateWholeTokenFlags(withPreflight); err != nil {
		t.Fatalf("-preflight composition refused: %v", err)
	}
	withSmoke := newValidFlags()
	*withSmoke.smoke = true
	if err := validateWholeTokenFlags(withSmoke); err != nil {
		t.Fatalf("-smoke composition refused: %v", err)
	}

	// 5. Still-excluded modes remain refused.
	withPhaseProfile := newValidFlags()
	*withPhaseProfile.phaseProfile = true
	if err := validateWholeTokenFlags(withPhaseProfile); err == nil {
		t.Fatal("-phase-profile was admitted alongside whole-token witness")
	}
	withNativeProfile := newValidFlags()
	*withNativeProfile.nativeProfileOut = "profile.json"
	if err := validateWholeTokenFlags(withNativeProfile); err == nil {
		t.Fatal("-native-performance-profile was admitted alongside whole-token witness")
	}
	withCheckpoint := newValidFlags()
	*withCheckpoint.checkpoint = "ckpt.json"
	if err := validateWholeTokenFlags(withCheckpoint); err == nil {
		t.Fatal("-checkpoint was admitted alongside whole-token witness")
	}
}

func TestWholeTokenHostIdentityDeviceNeutral(t *testing.T) {
	// Live host: captureNativeHost succeeds on any OS/arch without requiring
	// darwin/arm64+Metal and records GOOS, GOARCH, and a non-empty neutral device.
	liveHost, err := captureNativeHost()
	if err != nil {
		t.Fatalf("captureNativeHost failed on %s/%s: %v", runtime.GOOS, runtime.GOARCH, err)
	}
	if liveHost.GOOS != runtime.GOOS || liveHost.GOARCH != runtime.GOARCH || liveHost.Device == "" {
		t.Fatalf("live host identity incomplete: %+v", liveHost)
	}

	cfg := wholeTokenFixtureCfg()
	m := model.NewSynthetic(cfg)
	t.Cleanup(func() { _ = m.CloseWeights() })
	be := &wholeTokenSequenceBackend{wholeTokenBackendFixture: wholeTokenBackendFixture{Backend: compute.Default(), m: m}}

	// 1. Non-darwin fixture host: yields a well-formed identity with GOOS/GOARCH
	// and a non-empty neutral device matching the #13051 report Device seam, never
	// invoking macOS sysctl/system_profiler probes, and remaining pairing-compatible.
	linuxProbe := nativeHostProbe{
		goos:             "linux",
		goarch:           "amd64",
		metalDevice:      func() string { return "" },
		metalMemoryTotal: func() (uint64, bool) { return 0, false },
		commandOutput: func(name string, args ...string) (string, error) {
			t.Fatalf("non-darwin host capture invoked macOS probe %s %v", name, args)
			return "", nil
		},
	}
	backendSession := m.NewBackendSession(be)
	linuxHost, err := captureNativeHostWith(linuxProbe, backendSession)
	if err != nil {
		backendSession.Close()
		t.Fatalf("non-darwin host capture failed: %v", err)
	}
	if linuxHost.GOOS != "linux" || linuxHost.GOARCH != "amd64" {
		backendSession.Close()
		t.Fatalf("non-darwin OS/arch = %s/%s, want linux/amd64", linuxHost.GOOS, linuxHost.GOARCH)
	}
	if linuxHost.Device != "linux-cpu-fixture/fixture" {
		backendSession.Close()
		t.Fatalf("non-darwin host device = %q, want %q", linuxHost.Device, "linux-cpu-fixture/fixture")
	}
	if linuxHost.MetalDevice != "" || linuxHost.CPU != "" || linuxHost.GPUCores != 0 || linuxHost.MemoryBytes != 0 || linuxHost.MetalWorkingSetBytes != 0 {
		backendSession.Close()
		t.Fatalf("non-darwin host unexpectedly populated macOS enrichment: %+v", linuxHost)
	}

	report, err := runWholeToken(backendSession, wholeTokenFixturePrompt(cfg.VocabSize), 2, "whole-token", time.Now(), nil)
	if err != nil {
		t.Fatalf("off-Metal whole-token run failed: %v", err)
	}
	report.Host = linuxHost
	if report.Host.Device != report.Device {
		t.Fatalf("host device %q does not match report device %q", report.Host.Device, report.Device)
	}
	encoded, err := json.Marshal(report)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	var decoded wholeTokenReport
	if err := json.Unmarshal(encoded, &decoded); err != nil {
		t.Fatalf("json.Unmarshal: %v", err)
	}
	if decoded.Host != linuxHost {
		t.Fatalf("decoded host %+v != captured host %+v (pairing broken)", decoded.Host, linuxHost)
	}

	// Verify wholeTokenReport.Host is cryptographically bound into BindingSHA256
	// and remains pairing-compatible on serialized readback.
	const sequencePath = "metal/qwen35-gdn-preprojected-sequence-v1"
	op := wholeTokenOperation{WholeSequenceOperation: model.WholeSequenceOperation{
		Before:      model.WholeSequenceReceipt{Tokens: 32},
		After:       model.WholeSequenceReceipt{Tokens: 1, Committed: true, CompletedWait: true, CommandBuffers: 1, TerminalWaits: 1, TerminalReadbacks: 1, Path: sequencePath, EvidenceState: model.WholeSequenceEvidenceExecuted},
		CountsAfter: model.WholeSequenceHandoff{BlockAcceptedCalls: 1},
		CacheBefore: 32,
		CacheAfter:  33,
	}}
	bound := wholeTokenReport{
		ExpectedRoute: "whole-token",
		SequencePath:  sequencePath,
		Device:        linuxHost.Device,
		Host:          linuxHost,
		Tokens:        []int{7},
		Operations:    []wholeTokenOperation{op},
	}
	bound.BindingSHA256, err = wholeTokenBinding(bound)
	if err != nil {
		t.Fatalf("wholeTokenBinding: %v", err)
	}
	boundRaw, err := json.Marshal(bound)
	if err != nil {
		t.Fatalf("json.Marshal bound: %v", err)
	}
	var boundDecoded wholeTokenReport
	if err := json.Unmarshal(boundRaw, &boundDecoded); err != nil {
		t.Fatalf("json.Unmarshal bound: %v", err)
	}
	if err := validateWholeTokenReport(boundDecoded); err != nil {
		t.Fatalf("validateWholeTokenReport rejected device-neutral host: %v", err)
	}
	if boundDecoded.Host != bound.Host {
		t.Fatalf("bound host %+v != original %+v", boundDecoded.Host, bound.Host)
	}
	boundDecoded.Host.Device = "tampered-device"
	if validateWholeTokenReport(boundDecoded) == nil {
		t.Fatal("validateWholeTokenReport accepted tampered host device without recomputed binding")
	}

	// Default fallback without a session on non-darwin also records a non-empty neutral device.
	defaultLinuxHost, err := captureNativeHostWith(linuxProbe, nil)
	if err != nil {
		t.Fatalf("non-darwin nil-session capture failed: %v", err)
	}
	if defaultLinuxHost.Device == "" || defaultLinuxHost.Device != wholeTokenDeviceIdentity(&model.Session{Backend: compute.Default()}) {
		t.Fatalf("non-darwin default host device = %q, want default backend identity", defaultLinuxHost.Device)
	}

	// 2. Mac-shaped fixture: still records sysctl CPU/memory, system_profiler GPU cores,
	// and Metal working-set enrichment alongside the neutral device field.
	const wantMem = uint64(36) << 30
	const wantWorkingSet = uint64(30150672384)
	macProbe := nativeHostProbe{
		goos:             "darwin",
		goarch:           "arm64",
		metalDevice:      func() string { return "Apple M3 Pro" },
		metalMemoryTotal: func() (uint64, bool) { return wantWorkingSet, true },
		commandOutput: func(name string, args ...string) (string, error) {
			cmd := name + " " + strings.Join(args, " ")
			switch cmd {
			case "sysctl -n machdep.cpu.brand_string":
				return "Apple M3 Pro", nil
			case "sysctl -n hw.memsize":
				return strconv.FormatUint(wantMem, 10), nil
			case "system_profiler SPDisplaysDataType -json":
				return `{"SPDisplaysDataType":[{"_name":"Apple M3 Pro","sppci_model":"Apple M3 Pro","sppci_cores":"18"}]}`, nil
			default:
				return "", errors.New("unexpected command: " + cmd)
			}
		},
	}
	macHost, err := captureNativeHostWith(macProbe, nil)
	if err != nil {
		t.Fatalf("mac-shaped host capture failed: %v", err)
	}
	wantMac := nativeHostIdentity{
		GOOS:                 "darwin",
		GOARCH:               "arm64",
		Device:               "Apple M3 Pro",
		CPU:                  "Apple M3 Pro",
		MetalDevice:          "Apple M3 Pro",
		GPUCores:             18,
		MemoryBytes:          wantMem,
		MetalWorkingSetBytes: wantWorkingSet,
	}
	if macHost != wantMac {
		t.Fatalf("mac-shaped host = %+v, want %+v", macHost, wantMac)
	}

	// 3. Optional enrichment: unavailable sysctl/Metal on darwin degrades cleanly
	// rather than failing host capture.
	degradedMacProbe := nativeHostProbe{
		goos:             "darwin",
		goarch:           "arm64",
		metalDevice:      func() string { return "" },
		metalMemoryTotal: func() (uint64, bool) { return 0, false },
		commandOutput: func(string, ...string) (string, error) {
			return "", errors.New("sysctl unavailable")
		},
	}
	s2 := m.NewBackendSession(be)
	defer s2.Close()
	degradedMacHost, err := captureNativeHostWith(degradedMacProbe, s2)
	if err != nil {
		t.Fatalf("degraded darwin host capture failed: %v", err)
	}
	if degradedMacHost.GOOS != "darwin" || degradedMacHost.GOARCH != "arm64" || degradedMacHost.Device != "linux-cpu-fixture/fixture" {
		t.Fatalf("degraded darwin host = %+v", degradedMacHost)
	}
}

func TestDeviceProbeReportsNeutralDevice(t *testing.T) {
	fixtures := map[string]compute.Backend{
		"rocm-fixture":   deviceIdentitySeamBackend{name: "rocm-fixture", tier: "gfx1100"},
		"vulkan-fixture": deviceIdentitySeamBackend{name: "vulkan-fixture", tier: ""},
	}
	noMetalDeps := deviceProbeDeps{
		lookupBackend: func(name string) (compute.Backend, bool) {
			be, ok := fixtures[name]
			return be, ok
		},
		registeredBackends: func() []string {
			return []string{"cpu-ref", "rocm-fixture", "vulkan-fixture"}
		},
		metalCompiled: func() bool {
			t.Fatal("Metal Compiled probe called on neutral backend path")
			return false
		},
		metalAvailable: func() bool {
			t.Fatal("Metal Available probe called on neutral backend path")
			return false
		},
		metalDevice: func() string {
			t.Fatal("Metal DeviceName probe called on neutral backend path")
			return ""
		},
		hostProbe: nativeHostProbe{
			goos:   "linux",
			goarch: "amd64",
			metalDevice: func() string {
				t.Fatal("host Metal DeviceName probe called on neutral backend path")
				return ""
			},
			metalMemoryTotal: func() (uint64, bool) {
				t.Fatal("host Metal memory probe called on neutral backend path")
				return 0, false
			},
			commandOutput: func(name string, args ...string) (string, error) {
				t.Fatalf("non-darwin host probe invoked command %s %v", name, args)
				return "", nil
			},
		},
	}

	runJSON := func(edit func(*benchFlags), deps deviceProbeDeps) (deviceProbeReport, int, string) {
		t.Helper()
		f := testCompleteBenchFlags()
		edit(f)
		var stdout, stderr bytes.Buffer
		code := runDeviceReport(f, &stdout, &stderr, deps)
		var got deviceProbeReport
		if code == 0 && *f.out == "" {
			if err := json.Unmarshal(stdout.Bytes(), &got); err != nil {
				t.Fatalf("json.Unmarshal(%q): %v", stdout.String(), err)
			}
		}
		return got, code, stderr.String()
	}

	// 1. Fixture backend with neutral name + tier: zero Metal symbols required.
	rocmReport, code, stderr := runJSON(func(f *benchFlags) {
		*f.backendName = "rocm-fixture"
	}, noMetalDeps)
	if code != 0 || stderr != "" {
		t.Fatalf("rocm-fixture exit=%d stderr=%q", code, stderr)
	}
	if rocmReport.Schema != deviceProbeReportSchema ||
		rocmReport.SelectedBackend != "rocm-fixture" ||
		rocmReport.ResolvedLane != "rocm-fixture" ||
		rocmReport.Name != "rocm-fixture" ||
		rocmReport.Tier != "gfx1100" ||
		rocmReport.Device != "rocm-fixture/gfx1100" ||
		!rocmReport.Available ||
		rocmReport.Reason != "" {
		t.Fatalf("unexpected rocm-fixture report: %+v", rocmReport)
	}
	if rocmReport.Host.GOOS != "linux" ||
		rocmReport.Host.GOARCH != "amd64" ||
		rocmReport.Host.Device != "rocm-fixture/gfx1100" ||
		rocmReport.Host.MetalDevice != "" {
		t.Fatalf("unexpected rocm-fixture host: %+v", rocmReport.Host)
	}

	// Tierless fixture backend omits the slash while keeping neutral identity.
	vkReport, code, _ := runJSON(func(f *benchFlags) {
		*f.backendName = "vulkan-fixture"
	}, noMetalDeps)
	if code != 0 || vkReport.Name != "vulkan-fixture" || vkReport.Tier != "" || vkReport.Device != "vulkan-fixture" || !vkReport.Available || vkReport.Host.Device != "vulkan-fixture" {
		t.Fatalf("unexpected tierless fixture report: code=%d report=%+v", code, vkReport)
	}

	// Even on a darwin host, probing a non-Metal backend never calls Metal symbols.
	darwinNeutralDeps := noMetalDeps
	darwinNeutralDeps.hostProbe.goos = "darwin"
	darwinNeutralDeps.hostProbe.goarch = "arm64"
	darwinNeutralDeps.hostProbe.commandOutput = func(name string, args ...string) (string, error) {
		if name == "system_profiler" {
			t.Fatal("darwin neutral backend probe queried SPDisplaysDataType")
		}
		return "", errors.New("sysctl stub")
	}
	darwinNeutralReport, code, _ := runJSON(func(f *benchFlags) {
		*f.backendName = "rocm-fixture"
	}, darwinNeutralDeps)
	if code != 0 || darwinNeutralReport.Device != "rocm-fixture/gfx1100" || darwinNeutralReport.Host.MetalDevice != "" || darwinNeutralReport.Host.Device != "rocm-fixture/gfx1100" {
		t.Fatalf("darwin neutral backend report leaked Metal state: code=%d report=%+v", code, darwinNeutralReport)
	}

	// 2. No accelerator selected (-backend=legacy, -metal=false): CPU lane + typed reason, exit 0.
	cpuReport, code, _ := runJSON(func(f *benchFlags) {}, noMetalDeps)
	if code != 0 ||
		cpuReport.SelectedBackend != "legacy" ||
		cpuReport.ResolvedLane != "cpu" ||
		cpuReport.Available ||
		cpuReport.Device != "" ||
		cpuReport.Name != "" ||
		cpuReport.Tier != "" ||
		cpuReport.Reason != deviceProbeReasonNoAcceleratorSelected {
		t.Fatalf("unexpected default CPU-lane report: code=%d report=%+v", code, cpuReport)
	}

	// 3. Unregistered backend: resolved_lane="none" + typed reason, never fabricated.
	missingReport, code, _ := runJSON(func(f *benchFlags) {
		*f.backendName = "cuda-missing"
	}, noMetalDeps)
	if code != 0 ||
		missingReport.SelectedBackend != "cuda-missing" ||
		missingReport.ResolvedLane != "none" ||
		missingReport.Available ||
		missingReport.Device != "" ||
		missingReport.Name != "" ||
		missingReport.Tier != "" ||
		missingReport.Reason != deviceProbeReasonBackendNotRegistered {
		t.Fatalf("unexpected unregistered-backend report: code=%d report=%+v", code, missingReport)
	}

	// 4. Legacy -metal arms: not-compiled, no-device, and live Metal.
	metalDeps := func(compiled, available bool, dev string) deviceProbeDeps {
		return deviceProbeDeps{
			lookupBackend:      func(string) (compute.Backend, bool) { return nil, false },
			registeredBackends: func() []string { return []string{"cpu-ref"} },
			metalCompiled:      func() bool { return compiled },
			metalAvailable:     func() bool { return available },
			metalDevice:        func() string { return dev },
			hostProbe: nativeHostProbe{
				goos:             "darwin",
				goarch:           "arm64",
				metalDevice:      func() string { return dev },
				metalMemoryTotal: func() (uint64, bool) { return 0, false },
				commandOutput:    func(string, ...string) (string, error) { return "", errors.New("stub") },
			},
		}
	}
	notCompiled, code, _ := runJSON(func(f *benchFlags) { *f.metal = true }, metalDeps(false, false, ""))
	if code != 0 || notCompiled.ResolvedLane != "cpu" || notCompiled.Available || notCompiled.Device != "" || notCompiled.Reason != deviceProbeReasonMetalNotCompiled {
		t.Fatalf("unexpected metal-not-compiled report: code=%d report=%+v", code, notCompiled)
	}
	noDevice, code, _ := runJSON(func(f *benchFlags) { *f.metal = true }, metalDeps(true, false, ""))
	if code != 0 || noDevice.ResolvedLane != "cpu" || noDevice.Available || noDevice.Device != "" || noDevice.Reason != deviceProbeReasonMetalNoDevice {
		t.Fatalf("unexpected metal-no-device report: code=%d report=%+v", code, noDevice)
	}
	liveMetal, code, _ := runJSON(func(f *benchFlags) { *f.metal = true }, metalDeps(true, true, "Apple M3 Pro"))
	if code != 0 || !liveMetal.Available || liveMetal.ResolvedLane != "metal" || liveMetal.Name != "metal" || liveMetal.Tier != "Apple M3 Pro" || liveMetal.Device != "Apple M3 Pro" || liveMetal.Reason != "" || liveMetal.Host.Device != "Apple M3 Pro" {
		t.Fatalf("unexpected live-metal report: code=%d report=%+v", code, liveMetal)
	}

	// 5. -out file path writes valid JSON, live default deps succeed, and conflicting modes fail.
	outPath := filepath.Join(t.TempDir(), "device-report.json")
	_, code, _ = runJSON(func(f *benchFlags) {
		*f.backendName = "rocm-fixture"
		*f.out = outPath
	}, noMetalDeps)
	if code != 0 {
		t.Fatalf("-out exit=%d, want 0", code)
	}
	rawOut, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("os.ReadFile(%s): %v", outPath, err)
	}
	var fromFile deviceProbeReport
	if err := json.Unmarshal(rawOut, &fromFile); err != nil || fromFile.Device != "rocm-fixture/gfx1100" {
		t.Fatalf("-out report=%+v err=%v", fromFile, err)
	}

	liveRef, err := probeDeviceCapability("cpu-ref", false, defaultDeviceProbeDeps())
	if err != nil || !liveRef.Available || liveRef.Name != "cpu-ref" || liveRef.Host.GOOS != runtime.GOOS {
		t.Fatalf("live cpu-ref probe = %+v, err=%v", liveRef, err)
	}

	if _, code, _ := runJSON(func(f *benchFlags) {
		*f.backendName = "rocm-fixture"
		*f.metal = true
	}, noMetalDeps); code != 2 {
		t.Fatalf("-metal + -backend exit=%d, want 2", code)
	}
	if _, code, _ := runJSON(func(f *benchFlags) {
		*f.smoke = true
	}, noMetalDeps); code != 2 {
		t.Fatalf("-device-report + -smoke exit=%d, want 2", code)
	}

	origReport, origOut, origPrompt := *deviceReportMode, *wholeTokenOut, *wholeTokenPrompt
	t.Cleanup(func() {
		*deviceReportMode, *wholeTokenOut, *wholeTokenPrompt = origReport, origOut, origPrompt
	})
	*deviceReportMode = true
	*wholeTokenOut = "witness.json"
	*wholeTokenPrompt = makeWholeTokenPromptCSV(32)
	wtFlags := testCompleteBenchFlags()
	*wtFlags.gguf, *wtFlags.q4k, *wtFlags.backendName, *wtFlags.decodeSteps = "model.gguf", true, "vulkan", 2
	if err := validateWholeTokenFlags(wtFlags); err == nil {
		t.Fatal("validateWholeTokenFlags admitted -whole-token-witness alongside -device-report")
	}
}
