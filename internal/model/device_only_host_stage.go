package model

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// HostStage names one host-side operation a Session can run during a forward.
type HostStage string

const (
	HostStageEmbeddingRowUpload HostStage = "embedding-row-upload"
	HostStageLogitsReadback     HostStage = "logits-readback-sample"

	// HostStageHostMatKernel selects a host matmul kernel for a decode layer.
	HostStageHostMatKernel HostStage = "host-mat-kernel"
	// HostStageHostMatmul runs one projection GEMV on the host.
	HostStageHostMatmul          HostStage = "host-matmul"
	HostStageMTPDraftHostForward HostStage = "mtp-draft-host-forward"
)

var unsanctionedHostStages = []HostStage{HostStageHostMatKernel, HostStageHostMatmul, HostStageMTPDraftHostForward}

func init() {
	for _, stage := range unsanctionedHostStages {
		compute.DeclareHostFallbackStage(hostFallbackLabel(stage))
	}
}

// hostFallbackLabel maps a HostStage onto compute's snake_case stage grammar.
func hostFallbackLabel(stage HostStage) string { return strings.ReplaceAll(string(stage), "-", "_") }

// ErrDeviceOnlyHostStage is the sentinel under every device-only host refusal.
var ErrDeviceOnlyHostStage = errors.New("model: device-only execution refuses an unsanctioned host stage")

var deviceOnlyAllowedHostStages = []HostStage{
	HostStageEmbeddingRowUpload,
	HostStageLogitsReadback,
}

// DeviceOnlyAllowedHostStages returns the sanctioned host stages in order.
func DeviceOnlyAllowedHostStages() []HostStage { return slices.Clone(deviceOnlyAllowedHostStages) }

// DeviceOnlyHostStageAllowed reports whether stage is sanctioned under device-only.
func DeviceOnlyHostStageAllowed(stage HostStage) bool {
	return slices.Contains(deviceOnlyAllowedHostStages, stage)
}

var observeUnsanctionedHostStage = func(stage HostStage) { compute.CountHostFallback(hostFallbackLabel(stage)) }

func (s *Session) SetHostPathBypass(token string, release func()) {
	if s == nil {
		return
	}
	s.hostPathBypass, s.hostPathBypassRelease = token, release
}

// HostPathBypass is the admitted bypass token this session runs under, or "".
func (s *Session) HostPathBypass() string {
	if s == nil {
		return ""
	}
	return s.hostPathBypass
}

func (s *Session) releaseHostPathBypass() {
	if s == nil || s.hostPathBypassRelease == nil {
		return
	}
	release := s.hostPathBypassRelease
	s.hostPathBypassRelease = nil
	release()
}

func (s *Session) admitHostStage(stage HostStage) {
	if s == nil || DeviceOnlyHostStageAllowed(stage) {
		return
	}
	if s.executionPolicy != ExecutionPolicyDeviceOnly {
		if s.hostPathBypass != "" {
			observeUnsanctionedHostStage(stage)
		}
		return
	}
	observeUnsanctionedHostStage(stage)
	s.refuseHostFallbackCause(string(stage), fmt.Errorf("%w: %s", ErrDeviceOnlyHostStage, stage))
}
