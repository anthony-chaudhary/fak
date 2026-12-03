package ctxmmu

import (
	"bytes"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

// fak-test:runtime fast est=5ms
func TestTenantKVIdentityDerivation(t *testing.T) {
	t.Parallel()

	tokens := []int{101, 202, 303, 404}
	keyA, err := DeriveTenantKVIdentity("tenant-alpha", tokens)
	if err != nil {
		t.Fatalf("DeriveTenantKVIdentity(alpha): %v", err)
	}
	keyB, err := DeriveTenantKVIdentity("tenant-beta", tokens)
	if err != nil {
		t.Fatalf("DeriveTenantKVIdentity(beta): %v", err)
	}
	if keyA == "" || keyB == "" || keyA == keyB {
		t.Fatalf("identical tokens across tenants produced colliding keys: %q vs %q", keyA, keyB)
	}

	// Length-prefix framing prevents boundary-shift collisions.
	rawPrefix := []byte("system: shared instructions")
	bKeyA, err := DeriveTenantPrefixBytesIdentity("tenant-alpha", rawPrefix)
	if err != nil {
		t.Fatalf("DeriveTenantPrefixBytesIdentity(alpha): %v", err)
	}
	bKeyB, err := DeriveTenantPrefixBytesIdentity("tenant-beta", rawPrefix)
	if err != nil {
		t.Fatalf("DeriveTenantPrefixBytesIdentity(beta): %v", err)
	}
	if bKeyA == bKeyB {
		t.Fatalf("identical prefix bytes across tenants collided: %q", bKeyA)
	}

	shift1, err := DeriveTenantPrefixBytesIdentity("ab", []byte("cd"))
	if err != nil {
		t.Fatal(err)
	}
	shift2, err := DeriveTenantPrefixBytesIdentity("a", []byte("bcd"))
	if err != nil {
		t.Fatal(err)
	}
	if shift1 == shift2 {
		t.Fatalf("boundary shift collision: %q", shift1)
	}

	if _, err := DeriveTenantKVIdentity("   ", tokens); !errors.Is(err, ErrTenantRequired) {
		t.Fatalf("empty tenant tokens err = %v, want ErrTenantRequired", err)
	}
	if _, err := DeriveTenantPrefixBytesIdentity("", rawPrefix); !errors.Is(err, ErrTenantRequired) {
		t.Fatalf("empty tenant bytes err = %v, want ErrTenantRequired", err)
	}
}

// fak-test:runtime fast est=5ms
func TestTenantKVCrossTenantIsolationRefusesIdenticalPrefix(t *testing.T) {
	t.Parallel()

	cache := NewTieredPromptCache(TieredCacheConfig{BytesPerTok: 4})
	sharedTokens := []int{11, 22, 33, 44, 55, 66}
	sharedBytes := []byte("system: identical agent constitution v1")

	entryA, recA, err := cache.PutForTenant("tenant-a", RoleSystem, sharedTokens, nil)
	if err != nil {
		t.Fatalf("PutForTenant(tenant-a): %v", err)
	}
	if recA.Outcome != KVOutcomeCharged || recA.ChargedBytes != 24 || recA.ReusedBytes != 0 {
		t.Fatalf("unexpected charge receipt for tenant-a: %+v", recA)
	}

	// Same tenant reuses exact, longest-prefix, trimmable, and ID lookups.
	gotA, hitRec, ok := cache.GetForTenant("tenant-a", sharedTokens)
	if !ok || gotA != entryA || hitRec.Outcome != KVOutcomeReused || hitRec.ReusedBytes != 24 {
		t.Fatalf("same-tenant exact reuse failed: entry=%v ok=%v rec=%+v", gotA, ok, hitRec)
	}
	_, matchedLen, lpRec, ok := cache.GetLongestPrefixForTenant("tenant-a", append(append([]int{}, sharedTokens...), 77, 88))
	if !ok || matchedLen != len(sharedTokens) || lpRec.Outcome != KVOutcomeReused || lpRec.ReusedBytes != 24 {
		t.Fatalf("same-tenant longest-prefix reuse failed: matched=%d ok=%v rec=%+v", matchedLen, ok, lpRec)
	}
	_, trimMatched, trimLen, trimRec, ok := cache.LookupTrimmableForTenant("tenant-a", sharedTokens[:4])
	if !ok || trimMatched != 4 || trimLen != 2 || trimRec.Outcome != KVOutcomeReused || trimRec.ReusedBytes != 16 {
		t.Fatalf("same-tenant trimmable reuse failed: matched=%d trim=%d ok=%v rec=%+v", trimMatched, trimLen, ok, trimRec)
	}

	// Different tenant with identical tokens is strictly refused on every lookup path.
	if gotB, refRec, ok := cache.GetForTenant("tenant-b", sharedTokens); ok || gotB != nil || refRec.Outcome != KVOutcomeRefusedCrossTenant {
		t.Fatalf("cross-tenant GetForTenant = (%v, %+v, %v), want refused_cross_tenant", gotB, refRec, ok)
	}
	if gotB, n, refRec, ok := cache.GetLongestPrefixForTenant("tenant-b", append(append([]int{}, sharedTokens...), 99)); ok || gotB != nil || n != 0 || refRec.Outcome != KVOutcomeRefusedCrossTenant {
		t.Fatalf("cross-tenant GetLongestPrefixForTenant = (%v, %d, %+v, %v), want refused_cross_tenant", gotB, n, refRec, ok)
	}
	if gotB, m, tr, refRec, ok := cache.LookupTrimmableForTenant("tenant-b", sharedTokens[:4]); ok || gotB != nil || m != 0 || tr != 0 || refRec.Outcome != KVOutcomeRefusedCrossTenant {
		t.Fatalf("cross-tenant LookupTrimmableForTenant = (%v, %d, %d, %+v, %v), want refused_cross_tenant", gotB, m, tr, refRec, ok)
	}
	if gotB, refRec, ok := cache.GetByIDForTenant("tenant-b", entryA.ID); ok || gotB != nil || refRec.Outcome != KVOutcomeRefusedCrossTenant {
		t.Fatalf("cross-tenant GetByIDForTenant = (%v, %+v, %v), want refused_cross_tenant", gotB, refRec, ok)
	}
	if _, _, err := cache.PutWithIDForTenant("tenant-b", entryA.ID, RoleUser, []int{1, 2}, nil); !errors.Is(err, ErrCrossTenantReuseRefused) {
		t.Fatalf("cross-tenant PutWithIDForTenant err = %v, want ErrCrossTenantReuseRefused", err)
	}

	// Unscoped callers cannot read or delete tenant-scoped entries either.
	if _, ok := cache.Get(sharedTokens); ok {
		t.Fatal("unscoped Get matched tenant-scoped tokens")
	}
	if _, ok := cache.GetByID(entryA.ID); ok {
		t.Fatal("unscoped GetByID returned tenant-scoped entry")
	}
	if cache.DeleteByID(entryA.ID) {
		t.Fatal("unscoped DeleteByID deleted tenant-scoped entry")
	}

	// Identical raw prefix bytes admitted by two tenants never reuse across tenants.
	bEntryA, bRecA, err := cache.AdmitTenantPrefixBytes("tenant-a", RoleSystem, sharedBytes)
	if err != nil {
		t.Fatalf("AdmitTenantPrefixBytes(tenant-a): %v", err)
	}
	if bRecA.Outcome != KVOutcomeCharged || bRecA.ChargedBytes != int64(len(sharedBytes)) || bRecA.ReusedBytes != 0 {
		t.Fatalf("tenant-a raw prefix first admit = %+v", bRecA)
	}
	_, bRecA2, err := cache.AdmitTenantPrefixBytes("tenant-a", RoleSystem, sharedBytes)
	if err != nil {
		t.Fatalf("AdmitTenantPrefixBytes(tenant-a repeat): %v", err)
	}
	if bRecA2.Outcome != KVOutcomeReused || bRecA2.ReusedBytes != int64(len(sharedBytes)) || bRecA2.ChargedBytes != 0 {
		t.Fatalf("tenant-a raw prefix repeat should reuse: %+v", bRecA2)
	}

	bEntryB, bRecB, err := cache.AdmitTenantPrefixBytes("tenant-b", RoleSystem, sharedBytes)
	if err != nil {
		t.Fatalf("AdmitTenantPrefixBytes(tenant-b): %v", err)
	}
	if bEntryB == bEntryA || bEntryB.IdentityKey == bEntryA.IdentityKey {
		t.Fatalf("tenant-b aliased tenant-a entry or identity: %+v vs %+v", bEntryB, bEntryA)
	}
	if bRecB.Outcome != KVOutcomeCharged || bRecB.ReusedBytes != 0 || bRecB.ChargedBytes != int64(len(sharedBytes)) {
		t.Fatalf("tenant-b identical prefix must charge cold without cross-tenant reuse: %+v", bRecB)
	}

	tm := cache.TenantMetrics()
	if tm.RefusedReuseTotal < 5 {
		t.Fatalf("RefusedReuseTotal = %d, want >= 5", tm.RefusedReuseTotal)
	}
}

// fak-test:runtime fast est=5ms
func TestTenantKVByteQuotasEvictionAndRefusal(t *testing.T) {
	t.Parallel()

	t.Run("evict_policy_bounds_each_tenant_independently", func(t *testing.T) {
		cache := NewTieredPromptCache(TieredCacheConfig{
			BytesPerTok:             4,
			DefaultTenantQuotaBytes: 32, // at most 8 tokens (32 bytes) per tenant
			TenantQuotaPolicy:       TenantQuotaEvict,
		})
		if err := cache.SetTenantQuotaBytes("tenant-b", 64); err != nil {
			t.Fatalf("SetTenantQuotaBytes: %v", err)
		}

		// Seed tenant-b with 48 bytes; tenant-a churn must never evict tenant-b.
		if _, _, err := cache.PutForTenant("tenant-b", RoleUser, seq(12), nil); err != nil {
			t.Fatalf("seed tenant-b: %v", err)
		}

		// Tenant-a inserts three 16-byte (4-token) entries under a 32-byte quota -> 1 quota eviction.
		if _, _, err := cache.PutForTenant("tenant-a", RoleAssistant, []int{1, 2, 3, 4}, nil); err != nil {
			t.Fatal(err)
		}
		if _, _, err := cache.PutForTenant("tenant-a", RoleUser, []int{5, 6, 7, 8}, nil); err != nil {
			t.Fatal(err)
		}
		if _, _, err := cache.PutForTenant("tenant-a", RoleSystem, []int{9, 10, 11, 12}, nil); err != nil {
			t.Fatal(err)
		}

		if got := cache.TenantBytes("tenant-a"); got != 32 {
			t.Fatalf("tenant-a bytes = %d, want 32", got)
		}
		if got := cache.TenantBytes("tenant-b"); got != 48 {
			t.Fatalf("tenant-b bytes = %d, want 48 (must remain untouched)", got)
		}
		// Assistant tier was evicted first within tenant-a.
		if _, _, ok := cache.GetForTenant("tenant-a", []int{1, 2, 3, 4}); ok {
			t.Fatal("expected assistant entry in tenant-a to be evicted under quota")
		}
		if _, _, ok := cache.GetForTenant("tenant-a", []int{9, 10, 11, 12}); !ok {
			t.Fatal("expected system entry in tenant-a to remain resident")
		}

		// Single entry exceeding tenant-a's entire 32-byte quota is refused without disturbing residents.
		if _, rec, err := cache.PutForTenant("tenant-a", RoleUser, seq(10), nil); !errors.Is(err, ErrTenantQuotaExceeded) || rec.Outcome != KVOutcomeRefusedQuota {
			t.Fatalf("oversized entry = (%+v, %v), want ErrTenantQuotaExceeded + refused_quota", rec, err)
		}
		if got := cache.TenantBytes("tenant-a"); got != 32 {
			t.Fatalf("oversized refusal disturbed tenant-a residents: bytes=%d, want 32", got)
		}

		tm := cache.TenantMetrics()
		if tm.QuotaEvictionsTotal != 1 || tm.QuotaRefusalsTotal != 1 || tm.QuotaPressureTotal != 2 {
			t.Fatalf("unexpected quota metrics: %+v", tm)
		}
	})

	t.Run("refuse_policy_rejects_without_eviction", func(t *testing.T) {
		cache := NewTieredPromptCache(TieredCacheConfig{
			BytesPerTok:             4,
			DefaultTenantQuotaBytes: 32,
			TenantQuotaPolicy:       TenantQuotaRefuse,
		})
		if _, _, err := cache.PutForTenant("tenant-r", RoleAssistant, []int{1, 2, 3, 4}, nil); err != nil {
			t.Fatal(err)
		}
		if _, _, err := cache.PutForTenant("tenant-r", RoleAssistant, []int{5, 6, 7, 8}, nil); err != nil {
			t.Fatal(err)
		}
		if _, rec, err := cache.PutForTenant("tenant-r", RoleSystem, []int{9, 10, 11, 12}, nil); !errors.Is(err, ErrTenantQuotaExceeded) || rec.Outcome != KVOutcomeRefusedQuota {
			t.Fatalf("expected quota refusal under TenantQuotaRefuse, got rec=%+v err=%v", rec, err)
		}
		if got := cache.TenantBytes("tenant-r"); got != 32 {
			t.Fatalf("tenant-r bytes = %d, want 32", got)
		}
		tm := cache.TenantMetrics()
		if tm.QuotaEvictionsTotal != 0 || tm.QuotaRefusalsTotal != 1 || tm.QuotaPressureTotal != 1 {
			t.Fatalf("unexpected refuse-policy metrics: %+v", tm)
		}
	})
}

// fak-test:runtime fast est=5ms
func TestTenantKVNeutralReceiptsScrubSecretsAndExportMetrics(t *testing.T) {
	m := NewWithLimit(16)
	defer m.Close()

	cache := m.TenantPromptCache()
	cache.config.BytesPerTok = 4
	cache.config.MaxReceipts = 8

	secretTenantA := "org-acme|Authorization: Bearer sk-live9876543210secretkeyabcdef"
	secretTenantB := "org-rival|token=ghp_SecretTokenValue1234567890ABCD"

	if err := cache.SetTenantQuotaBytes(secretTenantA, 64); err != nil {
		t.Fatal(err)
	}
	if err := cache.SetTenantQuotaBytes(secretTenantB, 32); err != nil {
		t.Fatal(err)
	}

	// 1) Cold admit on tenant A (4 tokens = 16 bytes charged).
	if _, rec, err := cache.AdmitTenantKV(secretTenantA, RoleSystem, []int{10, 20, 30, 40}, nil); err != nil {
		t.Fatal(err)
	} else if rec.Outcome != KVOutcomeCharged || rec.ChargedBytes != 16 || rec.ReusedBytes != 0 {
		t.Fatalf("step 1 receipt = %+v", rec)
	}

	// 2) Partial prefix reuse on tenant A (extends 4 -> 7 tokens: 16B reused, 12B suffix charged).
	if _, rec, err := cache.AdmitTenantKV(secretTenantA, RoleUser, []int{10, 20, 30, 40, 50, 60, 70}, nil); err != nil {
		t.Fatal(err)
	} else if rec.Outcome != KVOutcomeCharged || rec.ReusedBytes != 16 || rec.ChargedBytes != 12 || rec.ReusedTokens != 4 || rec.ChargedTokens != 3 {
		t.Fatalf("step 2 partial-reuse receipt = %+v", rec)
	}

	// 3) Cross-tenant lookup by tenant B on tenant A's prefix -> refused_cross_tenant.
	if _, rec, ok := cache.GetForTenant(secretTenantB, []int{10, 20, 30, 40}); ok || rec.Outcome != KVOutcomeRefusedCrossTenant {
		t.Fatalf("step 3 expected cross-tenant refusal, got ok=%v rec=%+v", ok, rec)
	}

	// 4) Quota refusal on tenant B (10 tokens = 40B > 32B quota).
	if _, rec, err := cache.AdmitTenantKV(secretTenantB, RoleUser, seq(10), nil); !errors.Is(err, ErrTenantQuotaExceeded) || rec.Outcome != KVOutcomeRefusedQuota {
		t.Fatalf("step 4 expected quota refusal, got err=%v rec=%+v", err, rec)
	}

	receipts := cache.Receipts()
	if len(receipts) != 4 {
		t.Fatalf("len(receipts) = %d, want 4", len(receipts))
	}
	rawJSON, err := json.Marshal(receipts)
	if err != nil {
		t.Fatalf("json.Marshal(receipts): %v", err)
	}

	var promBuf bytes.Buffer
	m.WritePrometheus(&promBuf)
	promText := promBuf.String()

	for _, forbidden := range []string{
		"org-acme", "org-rival", "Bearer", "sk-", "ghp_", "$",
	} {
		if strings.Contains(string(rawJSON), forbidden) {
			t.Fatalf("receipt JSON leaked forbidden token %q: %s", forbidden, string(rawJSON))
		}
		if strings.Contains(promText, forbidden) {
			t.Fatalf("Prometheus output leaked forbidden token %q: %s", forbidden, promText)
		}
	}
	if reason, held := ScreenBytes(rawJSON); held {
		t.Fatalf("ScreenBytes quarantined neutral receipts (%v): %s", reason, string(rawJSON))
	}
	if reason := abi.ReasonNone; reason != abi.ReasonNone {
		t.Fatal("unreachable")
	}

	for _, wantMetric := range []string{
		`fak_ctxmmu_tenant_kv_receipts_total{outcome="charged"} 2`,
		`fak_ctxmmu_tenant_kv_receipts_total{outcome="refused_cross_tenant"} 1`,
		`fak_ctxmmu_tenant_kv_receipts_total{outcome="refused_quota"} 1`,
		`fak_ctxmmu_tenant_kv_reused_bytes_total 16`,
		`fak_ctxmmu_tenant_kv_charged_bytes_total 28`,
		`fak_ctxmmu_tenant_kv_quota_pressure_total 1`,
		`fak_ctxmmu_tenant_kv_quota_refusals_total 1`,
		`fak_ctxmmu_tenant_kv_refused_reuse_total 1`,
		`fak_ctxmmu_tenant_kv_resident_bytes{tenant_ref="` + TenantScopeRef(secretTenantA) + `"} 44`,
		`fak_ctxmmu_tenant_kv_quota_bytes{tenant_ref="` + TenantScopeRef(secretTenantA) + `"} 64`,
	} {
		if !strings.Contains(promText, wantMetric) {
			t.Fatalf("Prometheus surface missing %q in:\n%s", wantMetric, promText)
		}
	}
}
