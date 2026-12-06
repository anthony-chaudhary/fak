package enginekit

import "slices"

// EnginePlane identifies one of the 8 root composition planes of a fak engine.
type EnginePlane string

const (
	PlaneHardware    EnginePlane = "hardware"
	PlaneModel       EnginePlane = "model"
	PlaneKVMMU       EnginePlane = "kvmmu"
	PlaneScheduler   EnginePlane = "scheduler"
	PlaneDecoding    EnginePlane = "decoding"
	PlaneCybernetics EnginePlane = "cybernetics"
	PlaneCyber       EnginePlane = "cyber"
	PlaneSurface     EnginePlane = "surface"
)

// SupportedPlanes returns a fresh copy of all 8 root engine composition planes.
func SupportedPlanes() []EnginePlane {
	return []EnginePlane{
		PlaneHardware,
		PlaneModel,
		PlaneKVMMU,
		PlaneScheduler,
		PlaneDecoding,
		PlaneCybernetics,
		PlaneCyber,
		PlaneSurface,
	}
}

func isSupportedPlane(p EnginePlane) bool {
	return slices.Contains(SupportedPlanes(), p)
}

// HardwareTarget declares the physical compute target for the engine.
type HardwareTarget struct {
	Backend      string            `json:"backend"`
	Device       string            `json:"device,omitempty"`
	VRAMGB       int               `json:"vram_gb,omitempty"`
	Count        int               `json:"count,omitempty"`
	Interconnect string            `json:"interconnect,omitempty"`
	Metadata     map[string]string `json:"metadata,omitempty"`
}

// ModelTarget declares the model artifact and serving format.
type ModelTarget struct {
	ID            string `json:"id"`
	Family        string `json:"family,omitempty"`
	Format        string `json:"format,omitempty"`
	Quantization  string `json:"quantization,omitempty"`
	ContextWindow int    `json:"context_window,omitempty"`
	Source        string `json:"source,omitempty"`
	Digest        string `json:"digest,omitempty"`
}

// UseCaseProfile captures the intended audience, workload, and SLO envelope.
type UseCaseProfile struct {
	Audience        string  `json:"audience,omitempty"`
	UseCase         string  `json:"use_case,omitempty"`
	Workload        string  `json:"workload,omitempty"`
	LatencySLOMs    float64 `json:"latency_slo_ms,omitempty"`
	PrivacyBoundary string  `json:"privacy_boundary,omitempty"`
}

// PinMode defines how a component's version is resolved relative to the root engine.
type PinMode string

const (
	PinFollowRoot PinMode = "follow-root"
	PinSemver     PinMode = "semver"
	PinSHA        PinMode = "sha"
	PinLocal      PinMode = "local"
)

func isSupportedPinMode(m PinMode) bool {
	switch m {
	case "", PinFollowRoot, PinSemver, PinSHA, PinLocal:
		return true
	default:
		return false
	}
}

type ComponentTier string

const (
	TierFree       ComponentTier = "free"
	TierInternal   ComponentTier = "internal"
	TierMetered    ComponentTier = "metered"
	TierCommercial ComponentTier = "commercial"
)

type ComponentCommercial struct {
	Tier           ComponentTier `json:"tier,omitempty"`
	UnitBasis      string        `json:"unit_basis,omitempty"`
	Owner          string        `json:"owner,omitempty"`
	CostCenter     string        `json:"cost_center,omitempty"`
	RatePerUnitUSD float64       `json:"rate_per_unit_usd,omitempty"`
}

// Component describes one pluggable module attached to an engine plane.
type Component struct {
	ID            string               `json:"id"`
	Plane         EnginePlane          `json:"plane"`
	Version       string               `json:"version,omitempty"`
	PinMode       PinMode              `json:"pin_mode,omitempty"`
	Pin           string               `json:"pin,omitempty"`
	Override      string               `json:"override,omitempty"`
	Compatibility string               `json:"compatibility,omitempty"`
	Requires      []Capability         `json:"requires,omitempty"`
	Provides      []Capability         `json:"provides,omitempty"`
	Config        map[string]string    `json:"config,omitempty"`
	Provenance    Provenance           `json:"provenance"`
	Commercial    *ComponentCommercial `json:"commercial,omitempty"`
}

// CyberPosture defines the top-level security adjudication posture.
type CyberPosture string

const (
	CyberDefaultOpen CyberPosture = "default_open"
	CyberFailClosed  CyberPosture = "fail_closed"
)

// CyberPolicy declares the security posture and non-negotiable locked floors.
type CyberPolicy struct {
	Posture           CyberPosture `json:"posture"`
	LockedFloors      []string     `json:"locked_floors,omitempty"`
	QuarantineEnabled bool         `json:"quarantine_enabled"`
	ZeroEgress        bool         `json:"zero_egress"`
	TenantIsolation   bool         `json:"tenant_isolation"`
	SignedReceipts    bool         `json:"signed_receipts"`
}
