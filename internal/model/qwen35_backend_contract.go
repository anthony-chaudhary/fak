package model

import (
	"errors"
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

const Qwen35GDNPreprojectedSequencePath = "qwen35/gdn-preprojected-sequence-v1"

type Qwen35GDNAuxHandle uint64

type Qwen35GDNAuxState struct {
	Convolution Qwen35GDNAuxHandle
	Recurrent   Qwen35GDNAuxHandle
}

func (s Qwen35GDNAuxState) valid() bool {
	return s.Convolution != 0 && s.Recurrent != 0 && s.Convolution != s.Recurrent
}

func (s Qwen35GDNAuxState) present() bool {
	return s.Convolution != 0 || s.Recurrent != 0
}

type Qwen35GDNSequenceGeometry struct {
	NumKeyHeads, NumValueHeads int
	KeyHeadDim, ValueHeadDim   int
	ConvKernel                 int
}

type Qwen35GDNPreprojectedSequenceRequest struct {
	Layer, Tokens              int
	Mixed, Z, B, A             []float32
	Conv1D, ALog, DTBias, Norm []float32
	RMSNormEpsilon             float32
	State                      Qwen35GDNAuxState
	Geometry                   Qwen35GDNSequenceGeometry
}

type Qwen35GDNPreprojectedSequenceResult struct {
	Core  []float32
	State Qwen35GDNAuxState
}

type Qwen35GDNPreprojectedSequenceBackend interface {
	Qwen35GDNPreprojectedSequencePath() string
	NewQwen35GDNAuxState(layer int, geometry Qwen35GDNSequenceGeometry) (Qwen35GDNAuxState, error)
	Qwen35GDNPreprojectedSequence(Qwen35GDNPreprojectedSequenceRequest) (Qwen35GDNPreprojectedSequenceResult, error)
	FreeQwen35GDNAuxState(Qwen35GDNAuxState) error
}

type qwen35GDNPreprojectedSequencePathMarker interface {
	Qwen35GDNPreprojectedSequencePath() string
}

type UnsupportedGDNPreprojectedSequenceError struct {
	Path   string
	Reason string
}

func (e *UnsupportedGDNPreprojectedSequenceError) Error() string {
	return fmt.Sprintf("model: cannot admit Qwen GDN preprojected sequence via %q: %s; refusing host recurrence fallback", e.Path, e.Reason)
}

var ErrV41WholeSequenceUnsupported = errors.New("model: DeepSeek V4.1 Flash has no whole-sequence owner")

type UnsupportedV41WholeSequenceError struct {
	Path   string
	Reason string
}

func (e *UnsupportedV41WholeSequenceError) Error() string {
	return fmt.Sprintf("model: cannot admit DeepSeek V4.1 Flash whole-sequence owner via %q: %s; refusing per-layer fallback (%v)", e.Path, e.Reason, ErrV41WholeSequenceUnsupported)
}

func (e *UnsupportedV41WholeSequenceError) Unwrap() error { return ErrV41WholeSequenceUnsupported }

func qwen35GDNPreprojectedSequenceBackend(candidate any) (Qwen35GDNPreprojectedSequenceBackend, bool, error) {
	marker, advertised := candidate.(qwen35GDNPreprojectedSequencePathMarker)
	if !advertised {
		return nil, false, nil
	}
	path := marker.Qwen35GDNPreprojectedSequencePath()
	backend, ok := candidate.(Qwen35GDNPreprojectedSequenceBackend)
	if !ok {
		return nil, true, &UnsupportedGDNPreprojectedSequenceError{Path: path, Reason: "path marker has no lifecycle/operation implementation"}
	}
	if path != Qwen35GDNPreprojectedSequencePath {
		return nil, true, &UnsupportedGDNPreprojectedSequenceError{Path: path, Reason: "wrong capability identity"}
	}
	return backend, true, nil
}

const Qwen35GDNCapabilityIdentity = "qwen35/gdn-token-mixer-v1"

const (
	Qwen35GDNCUDAPath   = "cuda/qwen35-gdn-ssm-decode-v1"
	Qwen35GDNVulkanPath = "vulkan/qwen35-gdn-ssm-decode-v1"
)

func IsSupportedQwen35GDNPath(p string) bool {
	return p == Qwen35GDNCapabilityIdentity || p == Qwen35GDNCUDAPath || p == Qwen35GDNVulkanPath
}

// Qwen35GDNParityCosineMin is the deterministic device/reference acceptance floor.
const Qwen35GDNParityCosineMin = 0.999

type Qwen35GDNBackend interface {
	Qwen35GDNPath() string
	Qwen35GDNDecode(
		normalizedInput,
		inProjQKV, inProjZ, inProjB, inProjA,
		conv1D, aLog, dtBias, norm, outProj,
		convState, recurrentState compute.Tensor,
		numKeyHeads, numValueHeads, keyHeadDim, valueHeadDim, convKernel int,
		rmsNormEpsilon float32,
	) (output, nextConvState, nextRecurrentState compute.Tensor, err error)
}

type qwen35GDNPathMarker interface {
	Qwen35GDNPath() string
}

type UnsupportedBackendForwardError struct {
	Backend         string
	Forward         ForwardPathKind
	IntendedPath    string
	ParityCosineMin float64
	Reason          string
}

const forwardGenericHAL ForwardPathKind = "generic-hal"

func (e *UnsupportedBackendForwardError) Error() string {
	if e.Forward == forwardGenericHAL {
		return fmt.Sprintf("model: backend %q cannot execute forward %q via %q: %s", e.Backend, e.Forward, e.IntendedPath, e.Reason)
	}
	return fmt.Sprintf(
		"model: backend %q cannot execute forward %q via %q: %s; refusing generic QKV/CPU fallback (required deterministic CPU-reference parity cosine >= %.3f; issue #4714)",
		e.Backend, e.Forward, e.IntendedPath, e.Reason, e.ParityCosineMin,
	)
}

func ValidateBackendForwardConfig(cfg Config, be compute.Backend) error {
	if be == nil {
		return nil
	}
	if !cfg.IsQwen35Hybrid() {
		dedicated := cfg.IsDeepSeekV41() || cfg.usesMLAMoELayout() || cfg.isMiniMaxSparseAttn() || cfg.isGemma4() || cfg.IsErgo()
		if cfg.LayerNorm && !dedicated {
			return &UnsupportedBackendForwardError{
				Backend:      be.Name(),
				Forward:      forwardGenericHAL,
				IntendedPath: "compute HAL",
				Reason:       "LayerNorm requires mean subtraction; the generic HAL supports RMSNorm only (issue #12607)",
			}
		}
		if !dedicated {
			if reason := genericHALRoPERefusal(cfg); reason != "" {
				return &UnsupportedBackendForwardError{
					Backend:      be.Name(),
					Forward:      forwardGenericHAL,
					IntendedPath: "compute HAL",
					Reason:       reason + "; the generic HAL RoPE contract supports only full-head rotary width and global theta (issue #12608)",
				}
			}
			for l := 0; l < cfg.NumLayers && l < len(cfg.Window); l++ {
				if cfg.windowForLayer(l) > 0 {
					return &UnsupportedBackendForwardError{
						Backend:      be.Name(),
						Forward:      forwardGenericHAL,
						IntendedPath: "compute HAL",
						Reason:       fmt.Sprintf("sliding-window attention at layer %d requires a window bound; the generic HAL Attention contract is unwindowed (issue #12609)", l),
					}
				}
			}
		}
		return nil
	}
	gdn, ok := be.(Qwen35GDNBackend)
	if ok && IsSupportedQwen35GDNPath(gdn.Qwen35GDNPath()) {
		return nil
	}
	reason := "backend does not structurally implement model.Qwen35GDNBackend"
	if marker, marked := be.(qwen35GDNPathMarker); marked {
		if !ok {
			reason = fmt.Sprintf("backend advertises marker path %q but does not structurally implement model.Qwen35GDNBackend", marker.Qwen35GDNPath())
		} else {
			reason = fmt.Sprintf("backend implements model.Qwen35GDNBackend with wrong path %q", marker.Qwen35GDNPath())
		}
	}
	return &UnsupportedBackendForwardError{
		Backend:         be.Name(),
		Forward:         ForwardQwen35GDN,
		IntendedPath:    Qwen35GDNCUDAPath + " or " + Qwen35GDNVulkanPath,
		ParityCosineMin: Qwen35GDNParityCosineMin,
		Reason:          reason,
	}
}

func genericHALRoPERefusal(cfg Config) string {
	if cfg.RopeScaling != "" && cfg.RopeScaling != "none" {
		return fmt.Sprintf("configured RoPE scaling %q is unsupported", cfg.RopeScaling)
	}
	if cfg.rotaryDim() != cfg.HeadDim {
		return fmt.Sprintf("partial rotary width %d differs from head width %d", cfg.rotaryDim(), cfg.HeadDim)
	}
	for l := 0; l < cfg.NumLayers && l < len(cfg.RopeThetaPerLayer); l++ {
		if cfg.ropeThetaForLayer(l) != cfg.RopeTheta {
			return fmt.Sprintf("per-layer RoPE theta at layer %d differs from global theta", l)
		}
	}
	for i, factor := range ropeLongFactor(cfg) {
		if i >= cfg.HeadDim/2 {
			break
		}
		if factor != 0 && factor != 1 {
			return fmt.Sprintf("longrope factor at rotary dimension %d is non-identity", i)
		}
	}
	return ""
}

func (m *Model) ValidateBackendForwardPath(be compute.Backend) error {
	if m == nil {
		return nil
	}
	if err := ValidateBackendForwardConfig(m.Cfg, be); err != nil {
		return err
	}
	if be != nil && m.HasQwen35TiledOutProj() {
		if _, ok := be.(compute.Qwen35GDNTiledOutBackend); !ok {
			return &UnsupportedBackendForwardError{
				Backend:         be.Name(),
				Forward:         ForwardQwen35GDN,
				IntendedPath:    Qwen35GDNVulkanPath,
				ParityCosineMin: Qwen35GDNParityCosineMin,
				Reason:          "the model holds GDN out_proj in the GGUF tiled input-column order and the backend cannot tile the GDN core",
			}
		}
	}
	return nil
}

const WholeSequencePath = "native/whole-sequence-v1"

type WholeSequenceSelectorState string

const (
	WholeSequenceSelectorOff WholeSequenceSelectorState = "off"
	WholeSequenceSelectorOn  WholeSequenceSelectorState = "on"
)

type WholeSequenceEvidenceState string

const (
	WholeSequenceEvidenceNotSelected WholeSequenceEvidenceState = "not_selected"
	WholeSequenceEvidenceUnsupported WholeSequenceEvidenceState = "unsupported"
	WholeSequenceEvidenceUnavailable WholeSequenceEvidenceState = "unavailable"
	WholeSequenceEvidenceExecuted    WholeSequenceEvidenceState = "executed"
)

type WholeSequenceReceipt struct {
	Path                  string                     `json:"path"`
	Available             bool                       `json:"available"`
	SelectorState         WholeSequenceSelectorState `json:"selector_state"`
	EvidenceState         WholeSequenceEvidenceState `json:"evidence_state"`
	Tokens                int                        `json:"tokens"`
	CommandBuffers        int                        `json:"command_buffers"`
	Encoders              int                        `json:"encoders"`
	IntermediateWaits     int                        `json:"intermediate_waits"`
	IntermediateReadbacks int                        `json:"intermediate_readbacks"`
	TerminalWaits         int                        `json:"terminal_waits"`
	TerminalReadbacks     int                        `json:"terminal_readbacks"`
	HostUploadBytes       uint64                     `json:"host_upload_bytes"`
	HostReadbackBytes     uint64                     `json:"host_readback_bytes"`
	Committed             bool                       `json:"committed"`
	CompletedWait         bool                       `json:"completed_wait"`
	TimingAvailable       bool                       `json:"timing_available"`
	GPUMilliseconds       float64                    `json:"gpu_milliseconds"`
	WaitMilliseconds      float64                    `json:"wait_milliseconds"`
	SelectedPanels        int                        `json:"selected_panels,omitempty"`
	ExecutedPanels        int                        `json:"executed_panels,omitempty"`
	FallbackCount         int                        `json:"fallback_count,omitempty"`
	Device                string                     `json:"device,omitempty"`
	SourceRevision        string                     `json:"source_revision,omitempty"`
	ArtifactSHA256        string                     `json:"artifact_sha256,omitempty"`
}

type WholeSequenceHandoff struct {
	Mode                  string `json:"mode"`
	BlockAcceptedCalls    uint64 `json:"block_accepted_calls"`
	MixerAcceptedCalls    uint64 `json:"mixer_accepted_calls"`
	ResidentAcceptedCalls uint64 `json:"resident_gdn_accepted_calls"`
}

type WholeSequenceSession interface {
	EnableWholeSequence() error
	FinalizeWholeSequence() (bool, error)
	WholeSequenceReceipt() WholeSequenceReceipt
	WholeSequenceHandoffReceipt() WholeSequenceHandoff
	WholeSequencePath() string
	WholeSequenceExecutedEvidence() WholeSequenceEvidenceState
	WholeSequenceSelectorOnState() WholeSequenceSelectorState
}

type wholeSequenceAdapter struct{ s *Session }

func (s *Session) WholeSequence() WholeSequenceSession {
	if s != nil && s.Backend != nil {
		return wholeSequenceBackendAdapter{s: s, backend: s.Backend}
	}
	return wholeSequenceAdapter{s: s}
}

func (s *Session) WholeSequenceCapability() (path string, admissible bool) {
	if s == nil || s.M == nil {
		return "", false
	}
	if s.M.Cfg.IsDeepSeekV41() {
		return "", false
	}
	if !s.M.Cfg.IsQwen35Hybrid() {
		return "", false
	}
	if s.Backend != nil {
		seq, advertised, err := qwen35SequencePrefillBackend(s.Backend)
		if err != nil || !advertised || seq == nil {
			return "", false
		}
		return seq.Qwen35SequencePrefillPath(), true
	}
	if !s.Q4K || !s.MetalQ4K || !Qwen35MetalGDNPreprojectedSequenceAvailable() {
		return "", false
	}
	return Qwen35MetalGDNSequenceForwardPath, true
}

func (s *Session) WholeSequenceUnsupportedReason() error {
	if s == nil || s.M == nil || !s.M.Cfg.IsDeepSeekV41() {
		return nil
	}
	return &UnsupportedV41WholeSequenceError{
		Path:   WholeSequencePath,
		Reason: "no native V4.1 whole-sequence owner is implemented (pending the V4.1 engine leaves)",
	}
}

func (s *Session) SequencePosition() int {
	if s == nil {
		return 0
	}
	if s.v41Forward != nil {
		return len(s.v41Forward.history)
	}
	if s.Backend != nil && s.halKV != nil {
		return s.halKV.Len()
	}
	if s.Cache == nil {
		return 0
	}
	return s.Cache.Len()
}

type wholeSequenceBackendAdapter struct {
	s       *Session
	backend compute.Backend
}

func (a wholeSequenceBackendAdapter) EnableWholeSequence() error {
	seq, advertised, err := qwen35SequencePrefillBackend(a.backend)
	if err != nil {
		return err
	}
	if !advertised || seq == nil {
		return &UnsupportedSequencePrefillError{
			Backend: a.backend.Name(), Path: compute.Qwen35SequencePrefillPath,
			Reason: "backend advertises no whole-sequence prefill capability",
		}
	}
	if a.s == nil || a.s.Cache == nil || a.s.Cache.Len() != 0 {
		return &UnsupportedSequencePrefillError{
			Backend: a.backend.Name(), Path: seq.Qwen35SequencePrefillPath(),
			Reason: "requires a fresh session before prompt-state mutation",
		}
	}
	return nil
}

func (a wholeSequenceBackendAdapter) FinalizeWholeSequence() (bool, error) {
	status, ok := a.s.Qwen35SequencePrefillRouteStatus()
	if !ok {
		return false, nil
	}
	if !status.NativePerformanceQualifying || status.FallbackActive || status.EffectivePath != compute.Qwen35SequencePrefillPath {
		return true, &UnsupportedSequencePrefillError{
			Backend: a.backend.Name(), Path: status.EffectivePath,
			Reason: fmt.Sprintf("prefill route non-qualifying: requested=%q effective=%q fallback=%t reason=%q", status.RequestedPath, status.EffectivePath, status.FallbackActive, status.DeclineReason),
		}
	}
	return true, nil
}

func (a wholeSequenceBackendAdapter) WholeSequenceReceipt() WholeSequenceReceipt {
	status, ok := a.s.Qwen35SequencePrefillRouteStatus()
	if !ok || !status.NativePerformanceQualifying || status.FallbackActive || status.EffectivePath != compute.Qwen35SequencePrefillPath {
		return WholeSequenceReceipt{}
	}
	return WholeSequenceReceipt{
		Path:          status.EffectivePath,
		Available:     true,
		SelectorState: WholeSequenceSelectorOn,
		EvidenceState: WholeSequenceEvidenceExecuted,
		Tokens:        a.s.halKV.Len(),
		Committed:     true,
		CompletedWait: true,
		Device:        a.backend.Name(),
	}
}

func (a wholeSequenceBackendAdapter) WholeSequenceHandoffReceipt() WholeSequenceHandoff {
	return WholeSequenceHandoffFromQwen35(a.s.Qwen35DecodeHandoffReceipt())
}

func (a wholeSequenceBackendAdapter) WholeSequencePath() string {
	seq, advertised, err := qwen35SequencePrefillBackend(a.backend)
	if err != nil || !advertised || seq == nil {
		return ""
	}
	return seq.Qwen35SequencePrefillPath()
}

func (a wholeSequenceBackendAdapter) WholeSequenceExecutedEvidence() WholeSequenceEvidenceState {
	return WholeSequenceEvidenceExecuted
}

func (a wholeSequenceBackendAdapter) WholeSequenceSelectorOnState() WholeSequenceSelectorState {
	return WholeSequenceSelectorOn
}

func (a wholeSequenceAdapter) EnableWholeSequence() error {
	if a.s == nil {
		return &UnsupportedGDNPreprojectedSequenceError{Path: Qwen35MetalGDNSequenceForwardPath, Reason: "session is nil"}
	}
	return a.s.EnableQwen35MetalGDNPreprojectedSequence()
}

func (a wholeSequenceAdapter) FinalizeWholeSequence() (bool, error) {
	if a.s == nil {
		return false, nil
	}
	return a.s.FinalizeQwen35MetalGDNPreprojectedSequence()
}

func (a wholeSequenceAdapter) WholeSequenceReceipt() WholeSequenceReceipt {
	if a.s == nil {
		return WholeSequenceReceipt{}
	}
	return WholeSequenceReceiptFromQwen35(a.s.Qwen35MetalForwardSequenceReceipt())
}

func (a wholeSequenceAdapter) WholeSequenceHandoffReceipt() WholeSequenceHandoff {
	if a.s == nil {
		return WholeSequenceHandoff{Mode: "AUTO"}
	}
	return WholeSequenceHandoffFromQwen35(a.s.Qwen35DecodeHandoffReceipt())
}

func (a wholeSequenceAdapter) WholeSequencePath() string { return Qwen35MetalGDNSequenceForwardPath }

func (a wholeSequenceAdapter) WholeSequenceExecutedEvidence() WholeSequenceEvidenceState {
	return WholeSequenceEvidenceExecuted
}

func (a wholeSequenceAdapter) WholeSequenceSelectorOnState() WholeSequenceSelectorState {
	return WholeSequenceSelectorOn
}

func WholeSequenceReceiptFromQwen35(r Qwen35MetalForwardSequenceReceipt) WholeSequenceReceipt {
	return WholeSequenceReceipt{
		Path: r.Path, Available: r.Available,
		SelectorState: WholeSequenceSelectorState(r.SelectorState),
		EvidenceState: WholeSequenceEvidenceState(r.EvidenceState),
		Tokens:        r.Tokens, CommandBuffers: r.CommandBuffers, Encoders: r.Encoders,
		IntermediateWaits: r.IntermediateWaits, IntermediateReadbacks: r.IntermediateReadbacks,
		TerminalWaits: r.TerminalWaits, TerminalReadbacks: r.TerminalReadbacks,
		HostUploadBytes: r.HostUploadBytes, HostReadbackBytes: r.HostReadbackBytes,
		Committed: r.Committed, CompletedWait: r.CompletedWait, TimingAvailable: r.TimingAvailable,
		GPUMilliseconds: r.GPUMilliseconds, WaitMilliseconds: r.WaitMilliseconds,
		SelectedPanels: r.SelectedPanels, ExecutedPanels: r.ExecutedPanels, FallbackCount: r.FallbackCount,
		Device: r.Device, SourceRevision: r.SourceRevision, ArtifactSHA256: r.ArtifactSHA256,
	}
}

func WholeSequenceHandoffFromQwen35(r Qwen35DecodeHandoffReceipt) WholeSequenceHandoff {
	return WholeSequenceHandoff{
		Mode: string(r.Mode), BlockAcceptedCalls: r.BlockAcceptedCalls,
		MixerAcceptedCalls: r.MixerAcceptedCalls, ResidentAcceptedCalls: r.ResidentGDNAcceptedCalls,
	}
}

type WholeSequenceOperation struct {
	Before       WholeSequenceReceipt `json:"before"`
	After        WholeSequenceReceipt `json:"after"`
	CountsBefore WholeSequenceHandoff `json:"counts_before"`
	CountsAfter  WholeSequenceHandoff `json:"counts_after"`
	CacheBefore  int                  `json:"cache_before"`
	CacheAfter   int                  `json:"cache_after"`
}

func ValidateWholeSequenceOperation(route, path string, executed WholeSequenceEvidenceState, op WholeSequenceOperation) error {
	return validateWholeSequenceOperationBlocks(route, path, executed, op, 1)
}

func ValidateWholeSequenceOperationForConfig(route, path string, executed WholeSequenceEvidenceState, op WholeSequenceOperation, cfg Config) error {
	expectedBlocks := uint64(1)
	if route == "per-layer" {
		if cfg.NumLayers <= 0 || len(cfg.LayerTypes) != cfg.NumLayers {
			return fmt.Errorf("model: incomplete per-layer configuration")
		}
		expectedBlocks = 0
		for l := 0; l < cfg.NumLayers; l++ {
			if cfg.isLinearAttnLayer(l) {
				expectedBlocks++
			}
		}
		if expectedBlocks == 0 {
			return fmt.Errorf("model: per-layer configuration has no linear-attention blocks")
		}
	}
	return validateWholeSequenceOperationBlocks(route, path, executed, op, expectedBlocks)
}

func validateWholeSequenceOperationBlocks(route, path string, executed WholeSequenceEvidenceState, op WholeSequenceOperation, expectedBlocks uint64) error {
	if op.CacheAfter != op.CacheBefore+1 {
		return fmt.Errorf("model: whole-sequence Step did not advance exactly one cache position")
	}
	a, c, n := op.After, op.CountsBefore, op.CountsAfter
	switch route {
	case "whole-token":
		if path == "" {
			return fmt.Errorf("model: whole-sequence capability path is required")
		}
		if op.Before == op.After || a.Tokens != 1 || !a.Committed || !a.CompletedWait || a.CommandBuffers < 1 || a.TerminalWaits != 1 || a.TerminalReadbacks != 1 || a.IntermediateReadbacks != 0 || a.IntermediateWaits != 0 || a.Path != path || a.EvidenceState != executed || n.BlockAcceptedCalls != c.BlockAcceptedCalls+1 || n.ResidentAcceptedCalls != c.ResidentAcceptedCalls || n.MixerAcceptedCalls != c.MixerAcceptedCalls {
			return fmt.Errorf("model: whole-sequence Step lacks a fresh successful whole-token receipt; fallback is non-qualifying")
		}
	case "per-layer":
		if op.Before != op.After || n.BlockAcceptedCalls != c.BlockAcceptedCalls+expectedBlocks || n.MixerAcceptedCalls != c.MixerAcceptedCalls || n.ResidentAcceptedCalls != c.ResidentAcceptedCalls {
			return fmt.Errorf("model: whole-sequence source-control Step did not execute the configured AUTO per-layer block count")
		}
	default:
		return fmt.Errorf("model: unknown whole-sequence route %q", route)
	}
	return nil
}

type Qwen35SequencePrefillBackend interface {
	Qwen35SequencePrefillPath() string
	Qwen35SequencePrefill(compute.Qwen35SequencePrefillRequest) (compute.Qwen35SequencePrefillResult, error)
}

type qwen35SequencePrefillPathMarker interface {
	Qwen35SequencePrefillPath() string
}

type UnsupportedSequencePrefillError struct {
	Backend string
	Path    string
	Reason  string
}

func (e *UnsupportedSequencePrefillError) Error() string {
	return fmt.Sprintf("model: backend %q cannot execute Qwen hybrid sequence prefill via %q: %s; refusing scalar/CPU fallback", e.Backend, e.Path, e.Reason)
}

func qwen35SequencePrefillBackend(be compute.Backend) (Qwen35SequencePrefillBackend, bool, error) {
	marker, advertised := be.(qwen35SequencePrefillPathMarker)
	if !advertised {
		return nil, false, nil
	}
	path := marker.Qwen35SequencePrefillPath()
	seq, ok := be.(Qwen35SequencePrefillBackend)
	if !ok {
		return nil, true, &UnsupportedSequencePrefillError{Backend: be.Name(), Path: path, Reason: "path marker has no operation implementation"}
	}
	if path != compute.Qwen35SequencePrefillPath {
		return nil, true, &UnsupportedSequencePrefillError{Backend: be.Name(), Path: path, Reason: "wrong capability identity"}
	}
	return seq, true, nil
}
