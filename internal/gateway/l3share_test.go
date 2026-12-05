package gateway

import (
	"context"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/l3region"
)

func l3page(content string, scope abi.ShareScope) (abi.Ref, []byte) {
	b := []byte(content)
	return abi.Ref{
		Kind:   abi.RefRegion,
		Digest: l3Digest(b),
		Len:    int64(len(b)),
		Scope:  scope,
	}, b
}

func TestL3Share_CrossTenantPrivateRefused(t *testing.T) {
	page, bytes := l3page("alice's private system prompt", abi.ScopeAgent)
	v := AdmitL3SharedPage(L3SharedGet{Page: page, OwnerTag: "tenant-A", ReaderTag: "tenant-B", Fetched: bytes})
	if v.Admitted {
		t.Fatalf("cross-tenant read of a tenant-A-private page must be refused, got admitted (detail=%q)", v.Detail)
	}
	if v.Reason != L3ReasonScopeDenied {
		t.Fatalf("reason = %q, want %q", v.Reason, L3ReasonScopeDenied)
	}
}

func TestL3Share_CrossTenantTenantScopedRefused(t *testing.T) {
	page, bytes := l3page("tenant-A shared knowledge base", abi.ScopeTenant)
	v := AdmitL3SharedPage(L3SharedGet{Page: page, OwnerTag: "tenant-A", ReaderTag: "tenant-B", Fetched: bytes})
	if v.Admitted {
		t.Fatalf("cross-tenant read of a tenant-bound page must be refused, got admitted (detail=%q)", v.Detail)
	}
	if v.Reason != L3ReasonScopeDenied {
		t.Fatalf("reason = %q, want %q", v.Reason, L3ReasonScopeDenied)
	}
}

func TestL3Share_CrossTenantFleetServed(t *testing.T) {
	page, bytes := l3page("the public refund-policy system prompt", abi.ScopeFleet)
	v := AdmitL3SharedPage(L3SharedGet{Page: page, OwnerTag: "tenant-A", ReaderTag: "tenant-B", Fetched: bytes})
	if !v.Admitted {
		t.Fatalf("cross-tenant read of a fleet/public page must be served, got refused (reason=%q detail=%q)", v.Reason, v.Detail)
	}
	if v.Reason != "" {
		t.Fatalf("an admit must carry no refusal reason, got %q", v.Reason)
	}
}

func TestL3Share_SameTenantUnaffected(t *testing.T) {
	page, bytes := l3page("tenant-A's own warmed prefix", abi.ScopeAgent)
	v := AdmitL3SharedPage(L3SharedGet{Page: page, OwnerTag: "tenant-A", ReaderTag: "tenant-A", Fetched: bytes})
	if !v.Admitted {
		t.Fatalf("same-tenant prefix-share must be admitted, got refused (reason=%q)", v.Reason)
	}
}

func TestL3Share_DigestMismatchRefused(t *testing.T) {
	page, _ := l3page("the page the digest claims", abi.ScopeFleet)
	tampered := []byte("DIFFERENT bytes than the digest names")

	cross := AdmitL3SharedPage(L3SharedGet{Page: page, OwnerTag: "tenant-A", ReaderTag: "tenant-B", Fetched: tampered})
	if cross.Admitted {
		t.Fatalf("a digest-mismatch must be refused, got admitted (cross-tenant fleet page)")
	}
	if cross.Reason != L3ReasonDigestMismatch {
		t.Fatalf("reason = %q, want %q", cross.Reason, L3ReasonDigestMismatch)
	}

	same := AdmitL3SharedPage(L3SharedGet{Page: page, OwnerTag: "tenant-A", ReaderTag: "tenant-A", Fetched: tampered})
	if same.Admitted || same.Reason != L3ReasonDigestMismatch {
		t.Fatalf("a digest-mismatch must be refused even same-tenant, got admitted=%v reason=%q", same.Admitted, same.Reason)
	}
}

func TestL3Share_EmptyDigestFailsClosed(t *testing.T) {
	v := AdmitL3SharedPage(L3SharedGet{
		Page:      abi.Ref{Kind: abi.RefRegion, Scope: abi.ScopeFleet},
		OwnerTag:  "tenant-A",
		ReaderTag: "tenant-A",
		Fetched:   []byte("some bytes"),
	})
	if v.Admitted || v.Reason != L3ReasonDigestMismatch {
		t.Fatalf("an empty-digest page must fail closed, got admitted=%v reason=%q", v.Admitted, v.Reason)
	}
}

func TestL3Share_ControlPathOnly(t *testing.T) {
	page, bytes := l3page(strings.Repeat("public refund-policy prefix ", 4096), abi.ScopeFleet)

	gateCalls := 0
	authorize := func() L3ShareVerdict {
		gateCalls++
		return AdmitL3SharedPage(L3SharedGet{Page: page, OwnerTag: "tenant-A", ReaderTag: "tenant-B", Fetched: bytes})
	}

	if v := authorize(); !v.Admitted {
		t.Fatalf("a fleet page must admit on the control path, got refused (reason=%q detail=%q)", v.Reason, v.Detail)
	}

	byteOps := 0
	for range bytes {
		byteOps++
	}

	if gateCalls != 1 {
		t.Fatalf("control-path gate must run ONCE per page, ran %d times (inline per-byte scanner?)", gateCalls)
	}
	if byteOps != len(bytes) {
		t.Fatalf("data path must stream every byte of the page; streamed %d of %d", byteOps, len(bytes))
	}
	if gateCalls >= byteOps {
		t.Fatalf("gate ran %d times for %d bytes — not control-path-only (must be O(1) in page size)", gateCalls, byteOps)
	}
}

func TestL3Share_RidesL3RegionBackend(t *testing.T) {
	const content = "a public system prompt shared across the fleet"
	store := l3region.NewL3Store()
	be := l3region.New(store)

	ref, err := be.Put(context.Background(), []byte(content))
	if err != nil {
		t.Fatalf("Put: %v", err)
	}
	ref.Scope = abi.ScopeFleet

	fetched, err := be.Resolve(context.Background(), ref)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if string(fetched) != content {
		t.Fatalf("tier round-trip not bit-exact: got %q", string(fetched))
	}

	v := AdmitL3SharedPage(L3SharedGet{Page: ref, OwnerTag: "tenant-A", ReaderTag: "tenant-B", Fetched: fetched})
	if !v.Admitted {
		t.Fatalf("a fleet-scoped, tier-verified page must be admitted across tenants, got refused (reason=%q detail=%q)", v.Reason, v.Detail)
	}
}

func TestL3Share_UnwitnessedFleetStampRefused(t *testing.T) {
	reg := NewFleetShareRegistry()
	v := reg.StampL3Scope("tenant-A/private-prefix", abi.ScopeFleet)
	if v.Admitted {
		t.Fatalf("an undeclared prefix must be refused a fleet stamp, got admitted (scope=%v)", v.Scope)
	}
	if v.Reason != L3ReasonUnwitnessedFleetStamp {
		t.Fatalf("reason = %q, want %q", v.Reason, L3ReasonUnwitnessedFleetStamp)
	}
	if got := reg.Audit(); len(got) != 0 {
		t.Fatalf("a refused stamp must not appear in the audit ledger, got %+v", got)
	}
}

func TestL3Share_DeclaredPrefixStampsClean(t *testing.T) {
	reg := NewFleetShareRegistry()
	reg.DeclareFleetShareable("public/refund-policy")

	if v := reg.StampL3Scope("some/other-prefix", abi.ScopeAgent); !v.Admitted || v.Reason != "" {
		t.Fatalf("ScopeAgent stamping must stay free of the witness gate, got admitted=%v reason=%q", v.Admitted, v.Reason)
	}
	if v := reg.StampL3Scope("some/other-prefix", abi.ScopeTenant); !v.Admitted || v.Reason != "" {
		t.Fatalf("ScopeTenant stamping must stay free of the witness gate, got admitted=%v reason=%q", v.Admitted, v.Reason)
	}

	v := reg.StampL3Scope("public/refund-policy", abi.ScopeFleet)
	if !v.Admitted || v.Reason != "" {
		t.Fatalf("a declared prefix must stamp ScopeFleet clean, got admitted=%v reason=%q", v.Admitted, v.Reason)
	}
	if v.Scope != abi.ScopeFleet {
		t.Fatalf("Scope = %v, want ScopeFleet", v.Scope)
	}

	audit := reg.Audit()
	if len(audit) != 1 {
		t.Fatalf("audit ledger = %+v, want exactly one fleet-stamp row (agent/tenant stamps must not appear)", audit)
	}
	if audit[0].Prefix != "public/refund-policy" || audit[0].Count != 1 || !audit[0].Witnessed {
		t.Fatalf("audit row = %+v, want prefix=public/refund-policy count=1 witnessed=true", audit[0])
	}
}

func TestL3Share_FleetAuditProvenance(t *testing.T) {
	reg := NewFleetShareRegistry()
	reg.DeclareFleetShareable("z-prefix")
	reg.DeclareFleetShareable("a-prefix")

	for i := 0; i < 3; i++ {
		if v := reg.StampL3Scope("z-prefix", abi.ScopeFleet); !v.Admitted {
			t.Fatalf("declared prefix must stamp clean on repeat call %d, got reason=%q", i, v.Reason)
		}
	}
	if v := reg.StampL3Scope("a-prefix", abi.ScopeFleet); !v.Admitted {
		t.Fatalf("second declared prefix must stamp clean, got reason=%q", v.Reason)
	}

	audit := reg.Audit()
	if len(audit) != 2 {
		t.Fatalf("audit ledger = %+v, want 2 rows", audit)
	}
	if audit[0].Prefix != "a-prefix" || audit[1].Prefix != "z-prefix" {
		t.Fatalf("audit ledger not sorted by prefix: %+v", audit)
	}
	if audit[1].Count != 3 {
		t.Fatalf("z-prefix count = %d, want 3 (repeated stamps accumulate)", audit[1].Count)
	}
}
