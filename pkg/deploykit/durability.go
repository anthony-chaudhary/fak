package deploykit

import (
	"errors"
	"fmt"
	"strings"
)

var (
	ErrUnknownDurabilityClass    = errors.New("deploykit: unknown durability class")
	ErrUnknownProcessPersistence = errors.New("deploykit: unknown process persistence")
	ErrUnknownUpgradeStrategy    = errors.New("deploykit: unknown upgrade strategy")
	ErrInvalidDurabilitySpec     = errors.New("deploykit: invalid durability spec")
)

// DurabilityClass classifies what state a deployable component owns across replace or upgrade boundaries.
type DurabilityClass string

const (
	DurabilityEphemeral          DurabilityClass = "ephemeral"
	DurabilityDerivedRebuildable DurabilityClass = "derived-rebuildable"
	DurabilityDeclarativeConfig  DurabilityClass = "declarative-config"
	DurabilitySoftStateful       DurabilityClass = "soft-stateful"
	DurabilityIdentityPreserved  DurabilityClass = "identity-preserved"
	DurabilityStatefulDurable    DurabilityClass = "stateful-durable"
)

var durabilityOrder = [...]DurabilityClass{
	DurabilityEphemeral,
	DurabilityDerivedRebuildable,
	DurabilityDeclarativeConfig,
	DurabilitySoftStateful,
	DurabilityIdentityPreserved,
	DurabilityStatefulDurable,
}

// DurabilityClasses returns all durability classes in ascending durability rank order.
func DurabilityClasses() []DurabilityClass {
	return append([]DurabilityClass(nil), durabilityOrder[:]...)
}

// ParseDurabilityClass parses a closed-vocabulary durability class token.
func ParseDurabilityClass(s string) (DurabilityClass, error) {
	for _, c := range durabilityOrder {
		if string(c) == s {
			return c, nil
		}
	}
	return "", fmt.Errorf("%w %q", ErrUnknownDurabilityClass, s)
}

// Valid reports whether c is a recognized durability class.
func (c DurabilityClass) Valid() bool {
	_, err := ParseDurabilityClass(string(c))
	return err == nil
}

// String returns the canonical token for c.
func (c DurabilityClass) String() string { return string(c) }

// Rank returns the 0..5 durability rank (higher means stricter preservation), or -1 if invalid.
func (c DurabilityClass) Rank() int {
	for i, v := range durabilityOrder {
		if v == c {
			return i
		}
	}
	return -1
}

// AllowsDestructiveReplace reports whether the state can be safely discarded and recreated.
func (c DurabilityClass) AllowsDestructiveReplace() bool {
	return c == DurabilityEphemeral || c == DurabilityDerivedRebuildable
}

// RequiresPreserveAcrossReplace reports whether upgrade/replace must preserve existing state.
func (c DurabilityClass) RequiresPreserveAcrossReplace() bool {
	return c == DurabilitySoftStateful || c == DurabilityIdentityPreserved || c == DurabilityStatefulDurable
}

// DefaultUpgradeStrategy returns the default upgrade strategy for c, or "" if c is invalid.
func (c DurabilityClass) DefaultUpgradeStrategy() UpgradeStrategy {
	switch c {
	case DurabilityEphemeral:
		return UpgradeRecreate
	case DurabilityDerivedRebuildable, DurabilityDeclarativeConfig:
		return UpgradeConvergeInPlace
	case DurabilitySoftStateful, DurabilityIdentityPreserved:
		return UpgradePreserveAndSwap
	case DurabilityStatefulDurable:
		return UpgradeStatefulMigrate
	default:
		return ""
	}
}

// MarshalText refuses to encode an unknown durability class.
func (c DurabilityClass) MarshalText() ([]byte, error) {
	if _, err := ParseDurabilityClass(string(c)); err != nil {
		return nil, err
	}
	return []byte(c), nil
}

// UnmarshalText decodes a durability class and fails closed on unknown tokens.
func (c *DurabilityClass) UnmarshalText(b []byte) error {
	parsed, err := ParseDurabilityClass(string(b))
	if err != nil {
		return err
	}
	*c = parsed
	return nil
}

// ProcessPersistence describes how a process survives crash, exit, or reboot.
type ProcessPersistence string

const (
	PersistenceOneshot            ProcessPersistence = "oneshot"
	PersistenceEphemeralProcess   ProcessPersistence = "ephemeral-process"
	PersistenceSupervisedResident ProcessPersistence = "supervised-resident"
)

var persistenceOrder = [...]ProcessPersistence{
	PersistenceOneshot,
	PersistenceEphemeralProcess,
	PersistenceSupervisedResident,
}

// ProcessPersistences returns all process persistence modes in canonical order.
func ProcessPersistences() []ProcessPersistence {
	return append([]ProcessPersistence(nil), persistenceOrder[:]...)
}

// ParseProcessPersistence parses a closed-vocabulary process persistence token.
func ParseProcessPersistence(s string) (ProcessPersistence, error) {
	for _, p := range persistenceOrder {
		if string(p) == s {
			return p, nil
		}
	}
	return "", fmt.Errorf("%w %q", ErrUnknownProcessPersistence, s)
}

// Valid reports whether p is a recognized process persistence mode.
func (p ProcessPersistence) Valid() bool {
	_, err := ParseProcessPersistence(string(p))
	return err == nil
}

// String returns the canonical token for p.
func (p ProcessPersistence) String() string { return string(p) }

// MarshalText refuses to encode an unknown process persistence mode.
func (p ProcessPersistence) MarshalText() ([]byte, error) {
	if _, err := ParseProcessPersistence(string(p)); err != nil {
		return nil, err
	}
	return []byte(p), nil
}

// UnmarshalText decodes a process persistence mode and fails closed on unknown tokens.
func (p *ProcessPersistence) UnmarshalText(b []byte) error {
	parsed, err := ParseProcessPersistence(string(b))
	if err != nil {
		return err
	}
	*p = parsed
	return nil
}

// UpgradeStrategy describes the permitted rollout/replacement mechanism for a component.
type UpgradeStrategy string

const (
	UpgradeRecreate        UpgradeStrategy = "recreate"
	UpgradeConvergeInPlace UpgradeStrategy = "converge-in-place"
	UpgradeDrainAndSwap    UpgradeStrategy = "drain-and-swap"
	UpgradePreserveAndSwap UpgradeStrategy = "preserve-and-swap"
	UpgradeStatefulMigrate UpgradeStrategy = "stateful-migrate"
)

var upgradeStrategyOrder = [...]UpgradeStrategy{
	UpgradeRecreate,
	UpgradeConvergeInPlace,
	UpgradeDrainAndSwap,
	UpgradePreserveAndSwap,
	UpgradeStatefulMigrate,
}

// UpgradeStrategies returns all upgrade strategies in canonical order.
func UpgradeStrategies() []UpgradeStrategy {
	return append([]UpgradeStrategy(nil), upgradeStrategyOrder[:]...)
}

// ParseUpgradeStrategy parses a closed-vocabulary upgrade strategy token.
func ParseUpgradeStrategy(s string) (UpgradeStrategy, error) {
	for _, u := range upgradeStrategyOrder {
		if string(u) == s {
			return u, nil
		}
	}
	return "", fmt.Errorf("%w %q", ErrUnknownUpgradeStrategy, s)
}

// Valid reports whether u is a recognized upgrade strategy.
func (u UpgradeStrategy) Valid() bool {
	_, err := ParseUpgradeStrategy(string(u))
	return err == nil
}

// String returns the canonical token for u.
func (u UpgradeStrategy) String() string { return string(u) }

// MarshalText refuses to encode an unknown upgrade strategy.
func (u UpgradeStrategy) MarshalText() ([]byte, error) {
	if _, err := ParseUpgradeStrategy(string(u)); err != nil {
		return nil, err
	}
	return []byte(u), nil
}

// UnmarshalText decodes an upgrade strategy and fails closed on unknown tokens.
func (u *UpgradeStrategy) UnmarshalText(b []byte) error {
	parsed, err := ParseUpgradeStrategy(string(b))
	if err != nil {
		return err
	}
	*u = parsed
	return nil
}

// StateSurface classifies one distinct state surface inside a composite component.
type StateSurface struct {
	Name        string          `json:"name"`
	Class       DurabilityClass `json:"class"`
	PathOrKind  string          `json:"path_or_kind,omitempty"`
	RebuildFrom string          `json:"rebuild_from,omitempty"`
	Notes       string          `json:"notes,omitempty"`
}

// DurabilitySpec declares durability, persistence, upgrade strategy, and composite sub-surfaces.
type DurabilitySpec struct {
	Class             DurabilityClass    `json:"class"`
	Persistence       ProcessPersistence `json:"persistence,omitempty"`
	UpgradeStrategy   UpgradeStrategy    `json:"upgrade_strategy,omitempty"`
	MigrationRequired bool               `json:"migration_required,omitempty"`
	RebuildFrom       string             `json:"rebuild_from,omitempty"`
	StateSurfaces     []StateSurface     `json:"state_surfaces,omitempty"`
}

// IsZero reports whether all fields of d are unset.
func (d DurabilitySpec) IsZero() bool {
	return d.Class == "" && d.Persistence == "" && d.UpgradeStrategy == "" &&
		!d.MigrationRequired && d.RebuildFrom == "" && len(d.StateSurfaces) == 0
}

// EffectiveUpgradeStrategy returns UpgradeStrategy when set, or the default for Class.
func (d DurabilitySpec) EffectiveUpgradeStrategy() UpgradeStrategy {
	if d.UpgradeStrategy != "" {
		return d.UpgradeStrategy
	}
	return d.Class.DefaultUpgradeStrategy()
}

// RequiresStatefulMigration reports whether mutating this component requires a stateful-migration gate.
func (d DurabilitySpec) RequiresStatefulMigration() bool {
	return d.MigrationRequired || d.Class == DurabilityStatefulDurable || d.UpgradeStrategy == UpgradeStatefulMigrate
}

// Validate enforces fail-closed enum, cross-field, and surface-ceiling invariants.
func (d DurabilitySpec) Validate() error {
	if !d.Class.Valid() {
		return fmt.Errorf("%w: invalid class %q", ErrInvalidDurabilitySpec, d.Class)
	}
	if d.Persistence != "" && !d.Persistence.Valid() {
		return fmt.Errorf("%w: invalid persistence %q", ErrInvalidDurabilitySpec, d.Persistence)
	}
	if d.UpgradeStrategy != "" && !d.UpgradeStrategy.Valid() {
		return fmt.Errorf("%w: invalid upgrade_strategy %q", ErrInvalidDurabilitySpec, d.UpgradeStrategy)
	}

	if d.Class == DurabilityStatefulDurable && d.UpgradeStrategy != "" && d.UpgradeStrategy != UpgradeStatefulMigrate {
		return fmt.Errorf("%w: class %q requires upgrade_strategy %q, got %q", ErrInvalidDurabilitySpec, d.Class, UpgradeStatefulMigrate, d.UpgradeStrategy)
	}
	if (d.Class == DurabilityIdentityPreserved || d.Class == DurabilitySoftStateful) && d.UpgradeStrategy == UpgradeRecreate {
		return fmt.Errorf("%w: class %q refuses destructive upgrade_strategy %q", ErrInvalidDurabilitySpec, d.Class, d.UpgradeStrategy)
	}
	if d.Class == DurabilityEphemeral && (d.UpgradeStrategy == UpgradeStatefulMigrate || d.MigrationRequired) {
		return fmt.Errorf("%w: class %q cannot require stateful migration", ErrInvalidDurabilitySpec, d.Class)
	}

	seen := make(map[string]bool, len(d.StateSurfaces))
	parentRank := d.Class.Rank()
	for i, s := range d.StateSurfaces {
		name := strings.TrimSpace(s.Name)
		if name == "" {
			return fmt.Errorf("%w: state_surfaces[%d] empty name", ErrInvalidDurabilitySpec, i)
		}
		if seen[name] {
			return fmt.Errorf("%w: duplicate state_surface %q", ErrInvalidDurabilitySpec, name)
		}
		seen[name] = true
		if !s.Class.Valid() {
			return fmt.Errorf("%w: state_surface %q has invalid class %q", ErrInvalidDurabilitySpec, name, s.Class)
		}
		if s.Class.Rank() > parentRank {
			return fmt.Errorf("%w: state_surface %q (%s) exceeds component ceiling (%s)", ErrInvalidDurabilitySpec, name, s.Class, d.Class)
		}
	}
	return nil
}
