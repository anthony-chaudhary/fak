package gateway

import (
	"crypto/sha256"
	"encoding/hex"
	"sort"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

const l3ShareBy = "gateway-l3-cross-tenant-gate"

const (
	L3ReasonScopeDenied           = "L3_CROSS_TENANT_SCOPE_DENIED"
	L3ReasonDigestMismatch        = "L3_PAGE_DIGEST_MISMATCH"
	L3ReasonUnwitnessedFleetStamp = "L3_UNWITNESSED_FLEET_STAMP"
)

type L3SharedGet struct {
	Page      abi.Ref
	OwnerTag  string
	ReaderTag string
	Fetched   []byte
}

type L3ShareVerdict struct {
	Admitted bool
	Reason   string
	Detail   string
	By       string
}

func AdmitL3SharedPage(req L3SharedGet) L3ShareVerdict {
	if req.Page.Digest == "" || l3Digest(req.Fetched) != req.Page.Digest {
		return L3ShareVerdict{
			Reason: L3ReasonDigestMismatch,
			Detail: "fetched L3 page does not hash to its claimed digest (collision or mis-tag)",
			By:     l3ShareBy,
		}
	}

	// G4 — scope gate. Same tenant shares freely (the efficiency win is untouched).
	if req.ReaderTag == req.OwnerTag {
		return L3ShareVerdict{Admitted: true, By: l3ShareBy}
	}
	// Cross a tenant boundary only for a fleet/public page.
	if !crossTenantPermits(req.Page.Scope) {
		return L3ShareVerdict{
			Reason: L3ReasonScopeDenied,
			Detail: "cross-tenant read of a " + l3ScopeLabel(req.Page.Scope) +
				"-scoped page (reader " + tagLabel(req.ReaderTag) + " ≠ owner " + tagLabel(req.OwnerTag) + ")",
			By: l3ShareBy,
		}
	}
	return L3ShareVerdict{Admitted: true, By: l3ShareBy}
}

func crossTenantPermits(s abi.ShareScope) bool {
	return s == abi.ScopeFleet
}

const l3StampBy = "gateway-l3-fleet-stamp-gate"

type FleetShareRegistry struct {
	mu       sync.RWMutex
	declared map[string]bool
	stamped  map[string]int // prefix -> count of admitted ScopeFleet stamps (provenance)
}

// NewFleetShareRegistry constructs an empty registry (no prefix pre-declared).
func NewFleetShareRegistry() *FleetShareRegistry {
	return &FleetShareRegistry{declared: map[string]bool{}, stamped: map[string]int{}}
}

func (r *FleetShareRegistry) DeclareFleetShareable(prefix string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.declared[prefix] = true
}

// IsFleetShareable reports whether prefix has been declared fleet-shareable.
func (r *FleetShareRegistry) IsFleetShareable(prefix string) bool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.declared[prefix]
}

type L3StampVerdict struct {
	Admitted bool
	Scope    abi.ShareScope
	Reason   string
	Detail   string
	By       string
}

func (r *FleetShareRegistry) StampL3Scope(prefix string, desired abi.ShareScope) L3StampVerdict {
	if desired != abi.ScopeFleet {
		return L3StampVerdict{Admitted: true, Scope: desired, By: l3StampBy}
	}
	if !r.IsFleetShareable(prefix) {
		return L3StampVerdict{
			Reason: L3ReasonUnwitnessedFleetStamp,
			Detail: "prefix " + tagLabel(prefix) + " requested a fleet/public stamp but was never declared fleet-shareable",
			By:     l3StampBy,
		}
	}
	r.mu.Lock()
	r.stamped[prefix]++
	r.mu.Unlock()
	return L3StampVerdict{Admitted: true, Scope: abi.ScopeFleet, By: l3StampBy}
}

type L3StampRecord struct {
	Prefix    string
	Scope     string
	Count     int
	Witnessed bool // always true for a recorded stamp — StampL3Scope never records an unwitnessed one
}

func (r *FleetShareRegistry) Audit() []L3StampRecord {
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make([]L3StampRecord, 0, len(r.stamped))
	for prefix, count := range r.stamped {
		out = append(out, L3StampRecord{Prefix: prefix, Scope: l3ScopeLabel(abi.ScopeFleet), Count: count, Witnessed: true})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Prefix < out[j].Prefix })
	return out
}

func l3Digest(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

// l3ScopeLabel renders a ShareScope as its lowercase token for the bounded witness.
func l3ScopeLabel(s abi.ShareScope) string {
	switch s {
	case abi.ScopeFleet:
		return "fleet"
	case abi.ScopeTenant:
		return "tenant"
	default:
		return "agent"
	}
}

func tagLabel(tag string) string {
	if tag == "" {
		return "<unscoped>"
	}
	return tag
}
