package harnesskit

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
)

// RollupSchema is the version tag of the additive agent-rollup descriptor.
const RollupSchema = "fak.agent-rollup/v1"

// RollupExecMode says where a rollup role executes.
type RollupExecMode string

const (
	RollupExecInProcess RollupExecMode = "in_process"
	RollupExecChild     RollupExecMode = "child"
	RollupExecEndpoint  RollupExecMode = "endpoint"
)

// IsValid reports whether the execution mode is recognized.
func (m RollupExecMode) IsValid() bool {
	return m == RollupExecInProcess || m == RollupExecChild || m == RollupExecEndpoint
}

// RollupLimits are finite, positive concurrency bounds.
type RollupLimits struct {
	MaxActive  int `json:"max_active"`
	MaxPending int `json:"max_pending"`
}

// RollupRole binds one coordination worker role to a locked component.
type RollupRole struct {
	RoleID      string         `json:"role_id"`
	ComponentID string         `json:"component_id"`
	Mode        RollupExecMode `json:"mode"`
	TrustDomain string         `json:"trust_domain"`
	AccessMode  AccessMode     `json:"access_mode"`
}

// RollupLoop references a locked job-definition asset and the state namespace.
type RollupLoop struct {
	ID             string `json:"id"`
	JobAssetID     string `json:"job_asset_id"`
	StateNamespace string `json:"state_namespace"`
}

// RollupTemplate references instruction and tool assets owned by the lock.
type RollupTemplate struct {
	ID                 string   `json:"id"`
	InstructionAssetID string   `json:"instruction_asset_id"`
	ToolAssetIDs       []string `json:"tool_asset_ids,omitempty"`
}

// RollupDescriptor binds a product lock and a coordination manifest into one
// deployment intent. It is data only: no executor, no I/O.
type RollupDescriptor struct {
	Schema             string           `json:"schema"`
	Release            string           `json:"release"`
	Profile            string           `json:"profile"`
	ProductLockDigest  string           `json:"product_lock_digest"`
	CoordinationDigest string           `json:"coordination_digest"`
	TrustDomain        string           `json:"trust_domain"`
	StateNamespace     string           `json:"state_namespace"`
	Limits             RollupLimits     `json:"limits"`
	Roles              []RollupRole     `json:"roles"`
	Loops              []RollupLoop     `json:"loops,omitempty"`
	Templates          []RollupTemplate `json:"templates,omitempty"`
}

// ParseRollupDescriptor strictly decodes a descriptor: unknown fields, an
// unknown schema version and trailing content are rejected.
func ParseRollupDescriptor(raw []byte) (RollupDescriptor, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	var d RollupDescriptor
	if err := dec.Decode(&d); err != nil {
		return RollupDescriptor{}, &Error{Code: CodeInvalid, Op: "rollup.parse", Err: err}
	}
	if dec.More() {
		return RollupDescriptor{}, &Error{Code: CodeInvalid, Op: "rollup.parse", Err: errors.New("unexpected trailing content")}
	}
	if d.Schema != RollupSchema {
		return RollupDescriptor{}, &Error{Code: CodeInvalid, Op: "rollup.parse", Err: fmt.Errorf("unsupported schema %q", d.Schema)}
	}
	return d, nil
}

// CoordinationDigest returns the stable sha256 identity of a manifest.
func CoordinationDigest(m CoordinationManifest) (string, error) {
	b, err := json.Marshal(m) // map keys are sorted: canonical
	if err != nil {
		return "", &Error{Code: CodeInvalid, Op: "rollup.digest", Err: err}
	}
	sum := sha256.Sum256(b)
	return "sha256:" + hex.EncodeToString(sum[:]), nil
}

// ID returns the stable identity of the descriptor (order-insensitive over
// roles, loops and templates).
func (d RollupDescriptor) ID() (string, error) {
	c := d
	c.Roles = append([]RollupRole(nil), d.Roles...)
	sort.Slice(c.Roles, func(i, j int) bool { return c.Roles[i].RoleID < c.Roles[j].RoleID })
	c.Loops = append([]RollupLoop(nil), d.Loops...)
	sort.Slice(c.Loops, func(i, j int) bool { return c.Loops[i].ID < c.Loops[j].ID })
	c.Templates = append([]RollupTemplate(nil), d.Templates...)
	sort.Slice(c.Templates, func(i, j int) bool { return c.Templates[i].ID < c.Templates[j].ID })
	for i := range c.Templates {
		c.Templates[i].ToolAssetIDs = append([]string(nil), c.Templates[i].ToolAssetIDs...)
		sort.Strings(c.Templates[i].ToolAssetIDs)
	}
	b, err := json.Marshal(c)
	if err != nil {
		return "", &Error{Code: CodeInvalid, Op: "rollup.id", Err: err}
	}
	sum := sha256.Sum256(b)
	return "sha256:" + hex.EncodeToString(sum[:]), nil
}

// Validate checks the descriptor against the supplied lock and manifest.
// Failures are deterministic: the first problem in a fixed order is reported.
func (d RollupDescriptor) Validate(lock ProductLock, manifest CoordinationManifest) error {
	fail := func(format string, a ...any) error {
		return &Error{Code: CodeInvalid, Op: "rollup.validate", Err: fmt.Errorf(format, a...)}
	}
	if d.Schema != RollupSchema {
		return fail("unsupported schema %q", d.Schema)
	}
	if d.Release == "" || d.Profile == "" || d.TrustDomain == "" || d.StateNamespace == "" {
		return fail("release, profile, trust_domain and state_namespace are required")
	}
	if d.Limits.MaxActive <= 0 || d.Limits.MaxPending <= 0 {
		return fail("limits must be positive: max_active=%d max_pending=%d", d.Limits.MaxActive, d.Limits.MaxPending)
	}
	lockID, err := lock.CanonicalID()
	if err != nil {
		return fail("product lock: %v", err)
	}
	if d.ProductLockDigest != lockID {
		return fail("product_lock_digest %q does not match supplied lock %q", d.ProductLockDigest, lockID)
	}
	if err := manifest.Validate(); err != nil {
		return fail("coordination manifest: %v", err)
	}
	coordID, err := CoordinationDigest(manifest)
	if err != nil {
		return err
	}
	if d.CoordinationDigest != coordID {
		return fail("coordination_digest %q does not match supplied manifest %q", d.CoordinationDigest, coordID)
	}
	if len(d.Roles) == 0 {
		return fail("at least one role is required")
	}

	components := make(map[string]bool, len(lock.Components))
	for _, c := range lock.Components {
		components[c.ID] = true
	}
	assets := make(map[string]string, len(lock.Assets))
	for _, a := range lock.Assets {
		assets[a.ID] = a.Kind
	}

	seen := map[string]bool{}
	for _, r := range d.Roles {
		if r.RoleID == "" {
			return fail("role_id is required")
		}
		if seen[r.RoleID] {
			return fail("duplicate role %q", r.RoleID)
		}
		seen[r.RoleID] = true
		worker, ok := manifest.Workers[r.RoleID]
		if !ok {
			return fail("role %q is not a worker in the coordination manifest", r.RoleID)
		}
		if !components[r.ComponentID] {
			return fail("role %q binds unknown component %q", r.RoleID, r.ComponentID)
		}
		if !r.Mode.IsValid() {
			return fail("role %q has invalid mode %q", r.RoleID, r.Mode)
		}
		if r.TrustDomain == "" {
			return fail("role %q trust_domain is required", r.RoleID)
		}
		if !r.AccessMode.IsValid() {
			return fail("role %q has invalid access_mode %q", r.RoleID, r.AccessMode)
		}
		if r.AccessMode.AllowsMutations() && !worker.AccessMode.AllowsMutations() {
			return fail("role %q widens privilege: %q exceeds worker access_mode %q", r.RoleID, r.AccessMode, worker.AccessMode)
		}
		if r.Mode == RollupExecInProcess && r.TrustDomain != d.TrustDomain {
			return fail("role %q runs in_process across trust domains %q and %q", r.RoleID, r.TrustDomain, d.TrustDomain)
		}
	}

	loopSeen := map[string]bool{}
	for _, l := range d.Loops {
		if l.ID == "" || loopSeen[l.ID] {
			return fail("loop id %q is empty or duplicated", l.ID)
		}
		loopSeen[l.ID] = true
		if _, ok := assets[l.JobAssetID]; !ok {
			return fail("loop %q references unknown job asset %q", l.ID, l.JobAssetID)
		}
		if l.StateNamespace != d.StateNamespace {
			return fail("loop %q state_namespace %q differs from descriptor %q", l.ID, l.StateNamespace, d.StateNamespace)
		}
	}
	tmplSeen := map[string]bool{}
	for _, t := range d.Templates {
		if t.ID == "" || tmplSeen[t.ID] {
			return fail("template id %q is empty or duplicated", t.ID)
		}
		tmplSeen[t.ID] = true
		if _, ok := assets[t.InstructionAssetID]; !ok {
			return fail("template %q references unknown instruction asset %q", t.ID, t.InstructionAssetID)
		}
		for _, id := range t.ToolAssetIDs {
			if _, ok := assets[id]; !ok {
				return fail("template %q references unknown tool asset %q", t.ID, id)
			}
		}
	}
	return nil
}
