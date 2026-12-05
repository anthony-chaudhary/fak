package gateway

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

func TestRefereeSidecar_CleanRoundTripByteExact(t *testing.T) {
	page, content := l3page("the public refund-policy system prompt", abi.ScopeFleet)
	side := NewRefereeSidecar(NewMockL3Backend(), nil)

	side.Set(page, "tenant-A", content)

	got, _, found, v := side.Get(page.Digest, "tenant-B")
	if !found {
		t.Fatalf("a page just set must be found on get")
	}
	if !v.Admitted {
		t.Fatalf("a fleet page must admit across tenants, got refused (reason=%q detail=%q)", v.Reason, v.Detail)
	}
	if string(got) != string(content) {
		t.Fatalf("round-trip not byte-exact: got %q want %q", string(got), string(content))
	}
}

func TestRefereeSidecar_DigestMismatchRefused(t *testing.T) {
	claim, _ := l3page("the page the digest claims", abi.ScopeFleet)
	tampered := []byte("DIFFERENT bytes than the digest names")
	side := NewRefereeSidecar(NewMockL3Backend(), nil)

	side.Set(claim, "tenant-A", tampered)

	got, _, found, v := side.Get(claim.Digest, "tenant-B")
	if !found {
		t.Fatalf("the mis-tagged page is resident, so the get must find it (then refuse it)")
	}
	if v.Admitted {
		t.Fatalf("a digest-mismatched page must be refused, got admitted")
	}
	if v.Reason != L3ReasonDigestMismatch {
		t.Fatalf("reason = %q, want %q", v.Reason, L3ReasonDigestMismatch)
	}
	if got != nil {
		t.Fatalf("a refused page must return no bytes, got %d bytes", len(got))
	}
}

func TestRefereeSidecar_CrossTenantScopeRefused(t *testing.T) {
	page, content := l3page("alice's private system prompt", abi.ScopeAgent)
	side := NewRefereeSidecar(NewMockL3Backend(), nil)

	side.Set(page, "tenant-A", content)

	got, _, found, v := side.Get(page.Digest, "tenant-B")
	if !found {
		t.Fatalf("the page is resident, so the get must find it (then refuse on scope)")
	}
	if v.Admitted {
		t.Fatalf("a cross-tenant read of a private page must be refused, got admitted")
	}
	if v.Reason != L3ReasonScopeDenied {
		t.Fatalf("reason = %q, want %q", v.Reason, L3ReasonScopeDenied)
	}
	if got != nil {
		t.Fatalf("a scope-refused page must return no bytes before adjudication, got %d bytes", len(got))
	}
}

func TestRefereeSidecar_SameTenantUnaffected(t *testing.T) {
	page, content := l3page("tenant-A's own warmed prefix", abi.ScopeAgent)
	side := NewRefereeSidecar(NewMockL3Backend(), nil)

	side.Set(page, "tenant-A", content)

	got, _, _, v := side.Get(page.Digest, "tenant-A")
	if !v.Admitted {
		t.Fatalf("a same-tenant read must be admitted, got refused (reason=%q)", v.Reason)
	}
	if string(got) != string(content) {
		t.Fatalf("same-tenant round-trip not byte-exact: got %q", string(got))
	}
}

func TestRefereeSidecar_ProvenanceLabelSurvives(t *testing.T) {
	side := NewRefereeSidecar(NewMockL3Backend(), nil)

	page, content := l3page("a vetted public prompt", abi.ScopeFleet)
	page.Taint = abi.TaintTrusted
	setMeta := side.Set(page, "tenant-A", content)
	if setMeta.Taint != abi.TaintTrusted {
		t.Fatalf("set must stamp the producer's taint label, recorded %v", setMeta.Taint)
	}
	_, getMeta, _, v := side.Get(page.Digest, "tenant-B")
	if !v.Admitted {
		t.Fatalf("the fleet page must admit; reason=%q", v.Reason)
	}
	if getMeta.Taint != abi.TaintTrusted {
		t.Fatalf("the G5 provenance label did not survive the round-trip: got %v want %v", getMeta.Taint, abi.TaintTrusted)
	}

	plain, body := l3page("an unvetted prefix", abi.ScopeFleet)
	side.Set(plain, "tenant-A", body)
	_, plainMeta, _, _ := side.Get(plain.Digest, "tenant-A")
	if plainMeta.Taint != abi.TaintTainted {
		t.Fatalf("an unstamped page must round-trip the fail-closed TaintTainted floor, got %v", plainMeta.Taint)
	}
}

func TestRefereeSidecar_EveryRefusalCarriesKnownReason(t *testing.T) {
	known := map[string]bool{
		L3ReasonDigestMismatch: true,
		L3ReasonScopeDenied:    true,
	}
	side := NewRefereeSidecar(NewMockL3Backend(), nil)

	priv, privBytes := l3page("private", abi.ScopeAgent)
	side.Set(priv, "tenant-A", privBytes)
	_, _, _, scopeV := side.Get(priv.Digest, "tenant-B")

	claim, _ := l3page("claimed", abi.ScopeFleet)
	side.Set(claim, "tenant-A", []byte("not the claimed bytes"))
	_, _, _, digV := side.Get(claim.Digest, "tenant-A")

	for _, v := range []L3ShareVerdict{scopeV, digV} {
		if v.Admitted {
			t.Fatalf("expected a refusal, got an admit")
		}
		if v.Reason == "" {
			t.Fatalf("a refusal must carry a typed reason, got empty (UNCLASSIFIED)")
		}
		if !known[v.Reason] {
			t.Fatalf("refusal reason %q is not in the closed gateway L3 vocabulary", v.Reason)
		}
		if v.By != l3ShareBy {
			t.Fatalf("a refusal must name the deciding gate, got By=%q", v.By)
		}
	}
}

func TestRefereeSidecar_ControlPathOnlyIdentityEqual(t *testing.T) {
	big := make([]byte, 0, 112*1024)
	for i := 0; i < 4096; i++ {
		big = append(big, []byte("public refund-policy prefix ")...)
	}
	page := abi.Ref{Kind: abi.RefRegion, Digest: l3Digest(big), Len: int64(len(big)), Scope: abi.ScopeFleet}

	be := NewMockL3Backend()
	side := NewRefereeSidecar(be, nil)
	side.Set(page, "tenant-A", big)

	a, _, _, va := side.Get(page.Digest, "tenant-B")
	b, _, _, vb := side.Get(page.Digest, "tenant-B")
	if !va.Admitted || !vb.Admitted {
		t.Fatalf("the fleet page must admit on the control path; reasons=%q,%q", va.Reason, vb.Reason)
	}
	if len(a) != len(big) || len(b) != len(big) {
		t.Fatalf("the data path must forward the whole page; got %d and %d of %d", len(a), len(b), len(big))
	}
	if &a[0] != &b[0] {
		t.Fatalf("forwarded byte slice is not identity-equal across reads — the sidecar copied/re-scanned the data path (not control-path-only)")
	}
}

func TestRefereeSidecar_DurabilityDefersToVerdict(t *testing.T) {
	page, content := l3page("a system prompt", abi.ScopeFleet)

	deferred := NewRefereeSidecar(NewMockL3Backend(), nil)
	if got := deferred.Set(page, "tenant-A", content).Durability; got != L3DurabilityDeferred {
		t.Fatalf("default set must defer durability, recorded %q want %q", got, L3DurabilityDeferred)
	}

	calls := 0
	verdict := func(p abi.Ref, payload []byte) string {
		calls++
		if p.Digest != page.Digest || len(payload) != len(content) {
			t.Fatalf("the verdict must receive the real page and bytes")
		}
		return "durable"
	}
	wired := NewRefereeSidecar(NewMockL3Backend(), verdict)
	meta := wired.Set(page, "tenant-A", content)
	if calls != 1 {
		t.Fatalf("set must CALL the injected #496 verdict exactly once, called %d", calls)
	}
	if meta.Durability != "durable" {
		t.Fatalf("set must record the verdict's class, recorded %q want %q", meta.Durability, "durable")
	}
}

func TestRefereeSidecar_MissIsNotARefusal(t *testing.T) {
	side := NewRefereeSidecar(NewMockL3Backend(), nil)
	got, _, found, v := side.Get("a digest never set", "tenant-A")
	if found {
		t.Fatalf("a key never set must miss, got found")
	}
	if got != nil {
		t.Fatalf("a miss returns no bytes, got %d", len(got))
	}
	if v.Reason != "" || v.Admitted {
		t.Fatalf("a miss is not a refusal and not an admit, got reason=%q admitted=%v", v.Reason, v.Admitted)
	}
}
