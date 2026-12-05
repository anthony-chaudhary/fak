package enginekit

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
)

// LockSchema is the schema identifier for generated engine.lock.json files.
const LockSchema = "fak.engine.lock/v1"

// ComponentLock records the resolved version and pin state for one engine component.
type ComponentLock struct {
	ID              string      `json:"id"`
	Plane           EnginePlane `json:"plane"`
	Version         string      `json:"version,omitempty"`
	PinMode         PinMode     `json:"pin_mode,omitempty"`
	Pin             string      `json:"pin,omitempty"`
	Override        string      `json:"override,omitempty"`
	ResolvedVersion string      `json:"resolved_version,omitempty"`
}

// Lockfile records the provenance, ownership contract, and lifecycle commands
// for a generated custom engine repository.
type Lockfile struct {
	Schema          string            `json:"schema"`
	Generator       string            `json:"generator"`
	FAKModule       string            `json:"fak_module"`
	FAKVersion      string            `json:"fak_version"`
	ContractVersion string            `json:"contract_version"`
	SpecDigest      string            `json:"spec_digest"`
	Preset          string            `json:"preset,omitempty"`
	Components      []ComponentLock   `json:"components,omitempty"`
	Ownership       map[string]string `json:"ownership"`
	Build           []string          `json:"build,omitempty"`
	Run             []string          `json:"run,omitempty"`
	Upgrade         []string          `json:"upgrade,omitempty"`
}

func resolveComponentToLock(c Component, rootVersion string) ComponentLock {
	cl := ComponentLock{
		ID:       c.ID,
		Plane:    c.Plane,
		Version:  c.Version,
		PinMode:  c.PinMode,
		Pin:      c.Pin,
		Override: c.Override,
	}
	if cl.Version == "" {
		cl.Version = c.Provenance.Version
	}
	resolveComponentLock(&cl, rootVersion)
	return cl
}

func resolveComponentLock(c *ComponentLock, rootVersion string) {
	if c.PinMode == "" {
		c.PinMode = PinFollowRoot
	}
	switch {
	case c.Override != "":
		c.ResolvedVersion = c.Override
	case c.PinMode == PinFollowRoot:
		c.Version = rootVersion
		c.ResolvedVersion = rootVersion
	default:
		if c.Pin != "" {
			c.ResolvedVersion = c.Pin
		} else if c.Version != "" {
			c.ResolvedVersion = c.Version
		} else {
			c.ResolvedVersion = rootVersion
		}
	}
}

// ResolveComponents resolves all component lock entries against rootVersion.
func (l *Lockfile) ResolveComponents(rootVersion string) {
	if l == nil {
		return
	}
	if rootVersion == "" {
		rootVersion = l.FAKVersion
	} else {
		l.FAKVersion = rootVersion
	}
	for i := range l.Components {
		resolveComponentLock(&l.Components[i], rootVersion)
	}
}

// PinComponent pins a component by ID to the given mode and value.
func (l *Lockfile) PinComponent(id string, mode PinMode, value string) error {
	if l == nil {
		return errors.New("nil lockfile")
	}
	if id == "" {
		return errors.New("component id is required")
	}
	if !isSupportedPinMode(mode) || mode == "" {
		return fmt.Errorf("unsupported pin mode %q", mode)
	}
	if mode != PinFollowRoot && value == "" {
		return fmt.Errorf("pin value is required for mode %q", mode)
	}
	for i := range l.Components {
		if l.Components[i].ID != id {
			continue
		}
		c := &l.Components[i]
		switch mode {
		case PinFollowRoot:
			c.PinMode = PinFollowRoot
			c.Pin = ""
			c.Override = ""
		case PinLocal:
			c.PinMode = PinLocal
			c.Override = value
			c.Pin = ""
		default:
			c.PinMode = mode
			c.Pin = value
			c.Override = ""
		}
		resolveComponentLock(c, l.FAKVersion)
		return nil
	}
	return fmt.Errorf("component %q not found", id)
}

// UnpinComponent resets a component by ID to follow-root versioning.
func (l *Lockfile) UnpinComponent(id string) error {
	return l.PinComponent(id, PinFollowRoot, "")
}

// ComputeDigest returns a deterministic SHA-256 digest of the lockfile state.
func (l *Lockfile) ComputeDigest() (string, error) {
	if l == nil {
		return "", errors.New("nil lockfile")
	}
	clone := *l
	clone.SpecDigest = ""
	raw, err := json.Marshal(clone)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(raw)
	return "sha256:" + hex.EncodeToString(sum[:]), nil
}
