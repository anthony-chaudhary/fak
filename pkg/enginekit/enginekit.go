// Package enginekit defines fak's contract-only public SDK for composing
// custom inference engines across fak's 8 root component planes.
//
// Importing enginekit never exposes fak/internal/* packages.
package enginekit

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
)

// ContractVersion is the public compatibility line implemented by enginekit.
const ContractVersion = "v1alpha1"

// Capability names a feature or authority provided or required by a component.
type Capability string

// Provenance identifies the reviewed source and version of a component.
type Provenance struct {
	Source  string `json:"source"`
	Version string `json:"version"`
	Digest  string `json:"digest,omitempty"`
}

// Code is a stable, machine-actionable error category.
type Code string

const (
	CodeInvalid         Code = "invalid"
	CodeUnsupported     Code = "unsupported"
	CodeConflict        Code = "conflict"
	CodePolicyViolation Code = "policy_violation"
	CodeUnauthorized    Code = "unauthorized"
)

// Error preserves a stable error code while retaining the underlying cause.
type Error struct {
	Code Code
	Op   string
	Err  error
}

func (e *Error) Error() string {
	if e == nil {
		return "<nil>"
	}
	return fmt.Sprintf("enginekit %s: %s: %v", e.Code, e.Op, e.Err)
}

func (e *Error) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Err
}

// EngineSpec is the portable, serializable specification of a composed engine.
type EngineSpec struct {
	ContractVersion string            `json:"contract_version"`
	ID              string            `json:"id"`
	Version         string            `json:"version"`
	Hardware        HardwareTarget    `json:"hardware"`
	Model           ModelTarget       `json:"model"`
	UseCase         UseCaseProfile    `json:"use_case"`
	Capabilities    []Capability      `json:"capabilities,omitempty"`
	Components      []Component       `json:"components,omitempty"`
	Invariants      []Invariant       `json:"invariants,omitempty"`
	Cybernetics     CyberneticsPolicy `json:"cybernetics"`
	Cyber           CyberPolicy       `json:"cyber"`
}

// Engine is an immutable, validated engine specification with a deterministic SHA-256 digest.
type Engine struct {
	spec        EngineSpec
	digest      string
	evalGates   []EvalGate
	receiptSink ReceiptSink
}

// Spec returns a deep copy of the validated EngineSpec.
func (e Engine) Spec() EngineSpec {
	return cloneEngineSpec(e.spec)
}

// SpecDigest returns the deterministic SHA-256 digest of the engine specification.
func (e Engine) SpecDigest() string {
	return e.digest
}

// EvalGates returns a copy of the attached runtime EvalGates.
func (e Engine) EvalGates() []EvalGate {
	return slices.Clone(e.evalGates)
}

// ReceiptSink returns the attached runtime ReceiptSink, if any.
func (e Engine) ReceiptSink() ReceiptSink {
	return e.receiptSink
}

// Builder composes and validates an EngineSpec.
type Builder struct {
	spec        EngineSpec
	evalGates   []EvalGate
	receiptSink ReceiptSink
}

// New creates a Builder for an engine identity and version.
func New(id, version string) *Builder {
	return &Builder{
		spec: EngineSpec{
			ContractVersion: ContractVersion,
			ID:              id,
			Version:         version,
			Cyber: CyberPolicy{
				Posture: CyberDefaultOpen,
			},
		},
	}
}

// WithHardware sets the hardware target.
func (b *Builder) WithHardware(h HardwareTarget) *Builder {
	b.spec.Hardware = h
	return b
}

// WithModel sets the model target.
func (b *Builder) WithModel(m ModelTarget) *Builder {
	b.spec.Model = m
	return b
}

// WithUseCase sets the use-case profile.
func (b *Builder) WithUseCase(u UseCaseProfile) *Builder {
	b.spec.UseCase = u
	return b
}

// WithCapabilities appends top-level capabilities granted to the engine.
func (b *Builder) WithCapabilities(caps ...Capability) *Builder {
	b.spec.Capabilities = append(b.spec.Capabilities, caps...)
	return b
}

// WithComponent attaches a component to one of the 8 engine planes.
func (b *Builder) WithComponent(c Component) *Builder {
	b.spec.Components = append(b.spec.Components, c)
	return b
}

// WithCyber configures the closed-loop cybernetics policy.
func (b *Builder) WithCybernetics(c CyberneticsPolicy) *Builder {
	b.spec.Cybernetics = c
	return b
}

// WithCyber configures the cyber posture and locked safety floors.
func (b *Builder) WithCyber(c CyberPolicy) *Builder {
	b.spec.Cyber = c
	return b
}

// WithInvariants appends serializable invariant descriptors to the engine specification.
func (b *Builder) WithInvariants(invariants ...Invariant) *Builder {
	b.spec.Invariants = append(b.spec.Invariants, invariants...)
	return b
}

// WithEvalGates attaches runtime EvalGates to the built Engine.
func (b *Builder) WithEvalGates(gates ...EvalGate) *Builder {
	b.evalGates = append(b.evalGates, gates...)
	return b
}

// WithReceiptSink attaches a runtime ReceiptSink to the built Engine.
func (b *Builder) WithReceiptSink(sink ReceiptSink) *Builder {
	b.receiptSink = sink
	return b
}

// Build validates the specification and returns an immutable Engine.
func (b *Builder) Build() (Engine, error) {
	if b == nil {
		return Engine{}, &Error{Code: CodeInvalid, Op: "build", Err: errors.New("nil builder")}
	}
	s := cloneEngineSpec(b.spec)
	if s.ContractVersion == "" {
		s.ContractVersion = ContractVersion
	}
	if s.ID == "" || s.Version == "" {
		return Engine{}, &Error{Code: CodeInvalid, Op: "build", Err: errors.New("engine id and version are required")}
	}
	if s.Hardware.Backend == "" {
		return Engine{}, &Error{Code: CodeInvalid, Op: "hardware", Err: errors.New("hardware backend is required")}
	}
	if s.Model.ID == "" {
		return Engine{}, &Error{Code: CodeInvalid, Op: "model", Err: errors.New("model id is required")}
	}

	seen := make(map[string]bool, len(s.Components))
	provided := make(map[Capability]bool, len(s.Capabilities))
	for _, capName := range s.Capabilities {
		provided[capName] = true
	}

	for _, c := range s.Components {
		if c.ID == "" {
			return Engine{}, &Error{Code: CodeInvalid, Op: "component", Err: errors.New("component id is required")}
		}
		if !isSupportedPlane(c.Plane) {
			return Engine{}, &Error{Code: CodeUnsupported, Op: "component", Err: fmt.Errorf("unsupported plane %q", c.Plane)}
		}
		if !isSupportedPinMode(c.PinMode) {
			return Engine{}, &Error{Code: CodeInvalid, Op: "component", Err: fmt.Errorf("unsupported pin mode %q", c.PinMode)}
		}
		key := string(c.Plane) + "/" + c.ID
		if seen[key] {
			return Engine{}, &Error{Code: CodeConflict, Op: "component", Err: fmt.Errorf("duplicate component %q", key)}
		}
		seen[key] = true
		for _, capName := range c.Provides {
			provided[capName] = true
		}
	}

	for _, c := range s.Components {
		for _, req := range c.Requires {
			if !provided[req] {
				return Engine{}, &Error{
					Code: CodeInvalid,
					Op:   "capabilities",
					Err:  fmt.Errorf("component %q (%s) requires unsatisfied capability %q", c.ID, c.Plane, req),
				}
			}
		}
	}

	if err := ValidateGuardrails(s.Cybernetics.Guardrails); err != nil {
		return Engine{}, err
	}

	if err := validateCyberPolicy(&s.Cyber); err != nil {
		return Engine{}, err
	}

	digest, err := computeSpecDigest(s)
	if err != nil {
		return Engine{}, &Error{Code: CodeInvalid, Op: "digest", Err: err}
	}

	return Engine{
		spec:        s,
		digest:      digest,
		evalGates:   slices.Clone(b.evalGates),
		receiptSink: b.receiptSink,
	}, nil
}

func validateCyberPolicy(c *CyberPolicy) error {
	if c.Posture == "" {
		c.Posture = CyberDefaultOpen
	}
	if c.Posture != CyberDefaultOpen && c.Posture != CyberFailClosed {
		return &Error{
			Code: CodeInvalid,
			Op:   "cyber",
			Err:  fmt.Errorf("invalid cyber posture %q", c.Posture),
		}
	}
	for _, floor := range c.LockedFloors {
		switch floor {
		case "quarantine":
			if !c.QuarantineEnabled {
				return &Error{Code: CodePolicyViolation, Op: "cyber.floor", Err: errors.New("locked floor \"quarantine\" requires QuarantineEnabled")}
			}
		case "zero_egress":
			if !c.ZeroEgress {
				return &Error{Code: CodePolicyViolation, Op: "cyber.floor", Err: errors.New("locked floor \"zero_egress\" requires ZeroEgress")}
			}
		case "tenant_isolation":
			if !c.TenantIsolation {
				return &Error{Code: CodePolicyViolation, Op: "cyber.floor", Err: errors.New("locked floor \"tenant_isolation\" requires TenantIsolation")}
			}
		case "signed_receipts":
			if !c.SignedReceipts {
				return &Error{Code: CodePolicyViolation, Op: "cyber.floor", Err: errors.New("locked floor \"signed_receipts\" requires SignedReceipts")}
			}
		default:
			return &Error{Code: CodeUnsupported, Op: "cyber.floor", Err: fmt.Errorf("unknown locked floor %q", floor)}
		}
	}
	return nil
}

func computeSpecDigest(s EngineSpec) (string, error) {
	raw, err := json.Marshal(s)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(raw)
	return "sha256:" + hex.EncodeToString(sum[:]), nil
}

// ResolveComponents resolves each component in the spec against rootVersion.
func (s EngineSpec) ResolveComponents(rootVersion string) []ComponentLock {
	if len(s.Components) == 0 {
		return nil
	}
	if rootVersion == "" {
		rootVersion = s.Version
	}
	locks := make([]ComponentLock, 0, len(s.Components))
	for _, c := range s.Components {
		locks = append(locks, resolveComponentToLock(c, rootVersion))
	}
	return locks
}

// ApplyComponentLocks returns a copy of the spec with matching component pins applied.
func (s EngineSpec) ApplyComponentLocks(locks []ComponentLock) EngineSpec {
	out := cloneEngineSpec(s)
	if len(locks) == 0 || len(out.Components) == 0 {
		return out
	}
	byID := make(map[string]ComponentLock, len(locks))
	for _, l := range locks {
		byID[l.ID] = l
	}
	for i := range out.Components {
		l, ok := byID[out.Components[i].ID]
		if !ok {
			continue
		}
		out.Components[i].Version = l.Version
		out.Components[i].PinMode = l.PinMode
		out.Components[i].Pin = l.Pin
		out.Components[i].Override = l.Override
	}
	return out
}

// Digest computes the deterministic SHA-256 digest of the EngineSpec.
func (s EngineSpec) Digest() (string, error) {
	return computeSpecDigest(s)
}

func cloneEngineSpec(s EngineSpec) EngineSpec {
	out := s
	out.Hardware.Metadata = maps.Clone(s.Hardware.Metadata)
	out.Capabilities = slices.Clone(s.Capabilities)
	out.Components = slices.Clone(s.Components)
	for i := range out.Components {
		out.Components[i].Requires = slices.Clone(s.Components[i].Requires)
		out.Components[i].Provides = slices.Clone(s.Components[i].Provides)
		out.Components[i].Config = maps.Clone(s.Components[i].Config)
	}
	out.Invariants = slices.Clone(s.Invariants)
	for i := range out.Invariants {
		out.Invariants[i].Params = maps.Clone(s.Invariants[i].Params)
	}
	out.Cybernetics.Guardrails.AllowedKVTIers = slices.Clone(s.Cybernetics.Guardrails.AllowedKVTIers)
	out.Cyber.LockedFloors = slices.Clone(s.Cyber.LockedFloors)
	return out
}
