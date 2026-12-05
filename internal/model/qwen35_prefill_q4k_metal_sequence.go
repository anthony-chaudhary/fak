package model

import (
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/metalgemm"
)

const Qwen35MetalGDNSequenceForwardPath = "metal/qwen35-gdn-preprojected-sequence-v1"

const PrefillPanelRoundTripBudget = 1

const PrefillPanelRoundTripBudgetPromptTokens = 256

var newQwen35MetalGDNSequenceBackend func() Qwen35GDNPreprojectedSequenceBackend

// Native projection admission runs before allocating sequence auxiliary state.
var qwen35MetalForwardProjectionAdmission func(*Session) error

func Qwen35MetalGDNPreprojectedSequenceAvailable() bool {
	return newQwen35MetalGDNSequenceBackend != nil
}

type Qwen35MetalSequenceSelectorState string

const (
	Qwen35MetalSequenceSelectorOff Qwen35MetalSequenceSelectorState = "off"
	Qwen35MetalSequenceSelectorOn  Qwen35MetalSequenceSelectorState = "on"
)

type Qwen35MetalSequenceEvidenceState string

const (
	Qwen35MetalSequenceEvidenceNotSelected Qwen35MetalSequenceEvidenceState = "not_selected"
	Qwen35MetalSequenceEvidenceUnsupported Qwen35MetalSequenceEvidenceState = "unsupported"
	Qwen35MetalSequenceEvidenceUnavailable Qwen35MetalSequenceEvidenceState = "unavailable"
	Qwen35MetalSequenceEvidenceExecuted    Qwen35MetalSequenceEvidenceState = "executed"
)

type qwen35GDNSequenceSnapshotter interface {
	SnapshotQwen35GDNAuxState(Qwen35GDNAuxState) (conv, recurrent []float32, err error)
}

type Qwen35MetalForwardSequenceReceipt struct {
	Path                        string                           `json:"path"`
	Available                   bool                             `json:"available"`
	SelectorState               Qwen35MetalSequenceSelectorState `json:"selector_state"`
	EvidenceState               Qwen35MetalSequenceEvidenceState `json:"evidence_state"`
	Tokens                      int                              `json:"tokens"`
	CommandBuffers              int                              `json:"command_buffers"`
	Encoders                    int                              `json:"encoders"`
	IntermediateWaits           int                              `json:"intermediate_waits"`
	IntermediateReadbacks       int                              `json:"intermediate_readbacks"`
	TerminalWaits               int                              `json:"terminal_waits"`
	TerminalReadbacks           int                              `json:"terminal_readbacks"`
	HostUploadBytes             uint64                           `json:"host_upload_bytes"`
	HostReadbackBytes           uint64                           `json:"host_readback_bytes"`
	DeviceKVAttentionLayers     int                              `json:"device_kv_attention_layers,omitempty"`
	DeviceKVPrefixUploadBytes   uint64                           `json:"device_kv_prefix_upload_bytes,omitempty"`
	DeviceKVSuffixReadbackBytes uint64                           `json:"device_kv_suffix_readback_bytes,omitempty"`
	Committed                   bool                             `json:"committed"`
	CompletedWait               bool                             `json:"completed_wait"`
	TimingAvailable             bool                             `json:"timing_available"`
	GPUMilliseconds             float64                          `json:"gpu_milliseconds"`
	WaitMilliseconds            float64                          `json:"wait_milliseconds"`
	StateIdentity               *Qwen35MetalStateIdentityReceipt `json:"state_identity,omitempty"`
	SelectedPanels              int                              `json:"selected_panels,omitempty"`
	ExecutedPanels              int                              `json:"executed_panels,omitempty"`
	FallbackCount               int                              `json:"fallback_count,omitempty"`
	Device                      string                           `json:"device,omitempty"`
	SourceRevision              string                           `json:"source_revision,omitempty"`
	ArtifactSHA256              string                           `json:"artifact_sha256,omitempty"`
	AllocatedBuffers            int                              `json:"allocated_buffers"`
	RetainedBufferBytes         uint64                           `json:"retained_buffer_bytes"`
}

var (
	qwen35MetalReceiptSourceRevision string
	qwen35MetalReceiptArtifactSHA256 string
)

type qwen35MetalForwardSequenceRunner interface {
	Qwen35MetalForwardSequence(*Session, []int) ([]float32, Qwen35MetalForwardSequenceReceipt, bool, error)
	Qwen35MetalForwardSequenceReceipt() (Qwen35MetalForwardSequenceReceipt, bool)
}

type qwen35MetalDeviceKVAdmitter interface {
	AdmitDeviceKV(s *Session, tokens int) *metalgemm.DeviceKV
	DetachDeviceKV() *metalgemm.DeviceKV
	ReconcileDeviceKV(s *Session, base, rows int) error
}

type qwen35MetalDeviceKVKeeper interface{ KeepDeviceKV(*Session) bool }

type qwen35MetalStateIdentityBinder interface {
	bindQwen35MetalStateIdentity(Qwen35MetalStateIdentityReceipt)
}

func (s *Session) EnableQwen35MetalGDNPreprojectedSequence() error {
	path := Qwen35MetalGDNSequenceForwardPath
	if s == nil || s.M == nil || !s.M.Cfg.IsQwen35Hybrid() {
		return &UnsupportedGDNPreprojectedSequenceError{Path: path, Reason: "session is not a Qwen hybrid"}
	}
	if s.M.prism != nil {
		return &UnsupportedGDNPreprojectedSequenceError{Path: path, Reason: "Prism Hadamard activation transform is not in the fused Metal graph"}
	}
	if s.Backend != nil || !s.Q4K || !s.MetalQ4K {
		return &UnsupportedGDNPreprojectedSequenceError{Path: path, Reason: "requires backend-nil resident-Q4_K Metal session"}
	}
	if s.Cache == nil {
		return &UnsupportedGDNPreprojectedSequenceError{Path: path, Reason: "requires a session cache before prompt-state mutation"}
	}
	if q := s.qwen35HAL; q != nil {
		switch {
		case q.sequenceFailure != nil:
			return &UnsupportedGDNPreprojectedSequenceError{Path: path, Reason: "session carries a recorded resident GDN failure: " + q.sequenceFailure.Error()}
		case q.decodeAccepted:
			return &UnsupportedGDNPreprojectedSequenceError{Path: path, Reason: "session already holds promoted resident GDN decode owners"}
		case q.sequenceAccepted || q.sequenceBackend != nil:
			return &UnsupportedGDNPreprojectedSequenceError{Path: path, Reason: "session already owns sequence auxiliary state"}
		}
	}
	var restored []qwen35GDNLayerSnapshot
	if s.Cache.Len() != 0 {
		var reason string
		if restored, reason = s.qwen35HostGDNSeedSnapshots(); reason != "" {
			return &UnsupportedGDNPreprojectedSequenceError{Path: path, Reason: "restored prefix cannot seed resident owners: " + reason}
		}
	}
	if newQwen35MetalGDNSequenceBackend == nil {
		return &UnsupportedGDNPreprojectedSequenceError{Path: path, Reason: "native Metal GDN sequence is unavailable in this build"}
	}
	if qwen35MetalForwardProjectionAdmission != nil {
		if err := qwen35MetalForwardProjectionAdmission(s); err != nil {
			return err
		}
	}
	accepted, err := s.initQwen35GDNPreprojectedSequence(newQwen35MetalGDNSequenceBackend())
	if !accepted && err == nil {
		err = &UnsupportedGDNPreprojectedSequenceError{Path: path, Reason: "native capability did not advertise the canonical sequence contract"}
	}
	if err != nil || s.Cache.Len() == 0 {
		return err
	}
	if seedErr := s.seedQwen35GDNOwnersFromHost(restored); seedErr != nil {
		s.qwen35HAL.freeSequence()
		s.qwen35HAL.sequenceAccepted = false
		return &UnsupportedGDNPreprojectedSequenceError{Path: path, Reason: "restored prefix GDN state could not seed resident owners: " + seedErr.Error()}
	}
	return nil
}

func (s *Session) FinalizeQwen35MetalGDNPreprojectedSequence() (bool, error) {
	if s == nil || s.qwen35HAL == nil || !s.qwen35HAL.sequenceAccepted {
		return false, nil
	}
	q := s.qwen35HAL
	if q.sequenceFailure != nil {
		return true, q.sequenceFailure
	}
	cfg := s.M.Cfg
	snapshots, failLayer, failStage, err := s.snapshotQwen35GDNOwners()
	if err != nil {
		return true, s.failQwen35GDNSequence(failLayer, failStage, err)
	}
	writeQwen35GDNSnapshotsToHost(cfg, s.Cache, snapshots)
	var stateIdentity *Qwen35MetalStateIdentityReceipt
	if s.qwen35MetalStateIdentity != nil {
		if _, ok := q.sequenceBackend.(qwen35GDNStateSeeder); !ok {
			return len(snapshots) > 0, s.failQwen35GDNSequence(-1, "state identity accounting", fmt.Errorf("receipt-opted sequence backend cannot seed the finalized GDN owners"))
		}
		stateBytes := uint64(0)
		for _, snapshot := range snapshots {
			stateBytes += uint64(len(snapshot.conv)+len(snapshot.recurrent)) * 4
		}
		receipt, err := s.buildQwen35MetalStateIdentityReceipt(Qwen35MetalStateAuthoritySequence, snapshots, qwen35MetalStateIdentityAccounting{
			GDNSnapshotOps: len(snapshots), GDNSeedOps: len(snapshots),
			GDNStateD2HBytes: stateBytes, GDNStateH2DBytes: stateBytes,
		})
		if err != nil {
			return len(snapshots) > 0, s.failQwen35GDNSequence(-1, "state identity", err)
		}
		stateIdentity = &receipt
	}
	selected, err := s.promoteQwen35MetalGDNDecode(snapshots)
	if err != nil {
		return len(snapshots) > 0, err
	}
	if selected && stateIdentity != nil {
		s.installQwen35MetalStateIdentityReceipt(*stateIdentity)
	}
	return len(snapshots) > 0, nil
}

func (s *Session) failQwen35MetalForwardSequence(cause error) error {
	err := &Qwen35GDNSequenceOperationError{Layer: -1, Stage: "whole-sequence forward", Cause: cause}
	if s == nil || s.qwen35HAL == nil {
		return err
	}
	q := s.qwen35HAL
	backend := q.sequenceBackend
	states := q.sequenceLayers
	q.sequenceLayers = nil
	q.metalForwardReceipt = nil
	for _, state := range states {
		if state.valid() && backend != nil {
			_ = backend.FreeQwen35GDNAuxState(state)
		}
	}
	q.sequenceAccepted = true
	q.decodeAccepted = false
	q.sequenceFailure = err
	return err
}

func (s *Session) Qwen35MetalForwardSequenceStatus() Qwen35MetalForwardSequenceReceipt {
	base := Qwen35MetalForwardSequenceReceipt{
		Path:          Qwen35MetalGDNSequenceForwardPath,
		SelectorState: Qwen35MetalSequenceSelectorOff,
		EvidenceState: Qwen35MetalSequenceEvidenceUnsupported,
	}
	if s == nil || s.M == nil || !s.M.Cfg.IsQwen35Hybrid() || s.Backend != nil || !s.Q4K || !s.MetalQ4K {
		return base
	}
	if s.qwen35HAL != nil && (s.qwen35HAL.sequenceAccepted || s.qwen35HAL.decodeAccepted) {
		if agg, ok := s.qwen35HAL.getMetalForwardReceipt(); ok && agg.Available {
			agg.SelectorState = Qwen35MetalSequenceSelectorOn
			if runner, ok := s.qwen35HAL.sequenceBackend.(qwen35MetalForwardSequenceRunner); ok {
				if r, ok := runner.Qwen35MetalForwardSequenceReceipt(); ok && r.StateIdentity != nil {
					if agg.StateIdentity == nil || agg.StateIdentity.BindingSHA256 != r.StateIdentity.BindingSHA256 {
						agg.StateIdentity = r.StateIdentity
						agg.HostUploadBytes += r.StateIdentity.GDNStateH2DBytes
						agg.HostReadbackBytes += r.StateIdentity.GDNStateD2HBytes
					}
				}
			}
			return agg
		}
	}
	if newQwen35MetalGDNSequenceBackend == nil {
		base.EvidenceState = Qwen35MetalSequenceEvidenceUnavailable
		return base
	}
	base.EvidenceState = Qwen35MetalSequenceEvidenceNotSelected
	if s.qwen35HAL == nil || !s.qwen35HAL.sequenceAccepted && !s.qwen35HAL.decodeAccepted {
		return base
	}
	base.SelectorState = Qwen35MetalSequenceSelectorOn
	base.EvidenceState = Qwen35MetalSequenceEvidenceUnavailable
	runner, ok := s.qwen35HAL.sequenceBackend.(qwen35MetalForwardSequenceRunner)
	if !ok {
		return base
	}
	receipt, ok := runner.Qwen35MetalForwardSequenceReceipt()
	if !ok {
		return base
	}
	receipt.SelectorState = Qwen35MetalSequenceSelectorOn
	receipt.EvidenceState = Qwen35MetalSequenceEvidenceExecuted
	return receipt
}

func (s *Session) Qwen35MetalForwardSequenceReceipt() Qwen35MetalForwardSequenceReceipt {
	receipt := s.Qwen35MetalForwardSequenceStatus()
	if receipt.EvidenceState != Qwen35MetalSequenceEvidenceExecuted {
		return Qwen35MetalForwardSequenceReceipt{}
	}
	return receipt
}
