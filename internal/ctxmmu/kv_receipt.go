package ctxmmu

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"sort"
	"strings"
	"sync"
	"time"
)

// DefaultMaxKVReceipts bounds the in-memory neutral KV receipt ring buffer so
// long-lived multi-tenant serving cannot grow unboundedly.
const DefaultMaxKVReceipts = 4096

// KVReceiptOutcome classifies a neutral KV reuse, charge, eviction, or refusal event.
type KVReceiptOutcome string

const (
	// KVOutcomeCharged records KV prefix bytes admitted and charged to a tenant's budget.
	KVOutcomeCharged KVReceiptOutcome = "charged"
	// KVOutcomeReused records resident KV prefix bytes matched and reused within the same tenant scope.
	KVOutcomeReused KVReceiptOutcome = "reused"
	// KVOutcomeEvictedQuota records a tenant's resident entry evicted to enforce its KV byte quota.
	KVOutcomeEvictedQuota KVReceiptOutcome = "evicted_quota"
	// KVOutcomeRefusedQuota records an admission refused because the tenant's KV byte quota was exceeded.
	KVOutcomeRefusedQuota KVReceiptOutcome = "refused_quota"
	// KVOutcomeRefusedCrossTenant records a reuse attempt refused across a tenant boundary even when prefix content matched.
	KVOutcomeRefusedCrossTenant KVReceiptOutcome = "refused_cross_tenant"
)

var allKVReceiptOutcomes = []KVReceiptOutcome{
	KVOutcomeCharged,
	KVOutcomeEvictedQuota,
	KVOutcomeRefusedCrossTenant,
	KVOutcomeRefusedQuota,
	KVOutcomeReused,
}

// TenantScopeRef derives a deterministic, domain-separated SHA-256 pseudonym
// ("t_<24hex>") for a tenant identifier so raw tenant credentials, bearer tokens,
// or secrets are never embedded in receipts or exported metrics labels.
func TenantScopeRef(tenant string) string {
	if strings.TrimSpace(tenant) == "" {
		return ""
	}
	h := sha256.New()
	h.Write([]byte("fak.ctxmmu.tenant.v1\x00"))
	h.Write([]byte(tenant))
	sum := h.Sum(nil)
	return "t_" + hex.EncodeToString(sum[:12])
}

// KVReceipt is a neutral, secret-free record of a KV/prefix reuse, charge,
// quota eviction, or contention refusal event. Neither raw tenant credentials
// nor prompt payloads are stored.
type KVReceipt struct {
	Seq           uint64           `json:"seq"`
	TenantRef     string           `json:"tenant_ref"`
	IdentityKey   string           `json:"identity_key,omitempty"`
	Outcome       KVReceiptOutcome `json:"outcome"`
	ReusedBytes   int64            `json:"reused_bytes"`
	ChargedBytes  int64            `json:"charged_bytes"`
	EvictedBytes  int64            `json:"evicted_bytes,omitempty"`
	ReusedTokens  int              `json:"reused_tokens"`
	ChargedTokens int              `json:"charged_tokens"`
	TenantBytes   int64            `json:"tenant_bytes"`
	QuotaBytes    int64            `json:"quota_bytes"`
	RecordedAt    time.Time        `json:"recorded_at"`
}

// TenantKVOccupancy captures point-in-time per-tenant byte occupancy and quota facts.
type TenantKVOccupancy struct {
	TenantRef        string  `json:"tenant_ref"`
	ResidentBytes    int64   `json:"resident_bytes"`
	QuotaBytes       int64   `json:"quota_bytes"`
	UtilizationRatio float64 `json:"utilization_ratio"`
}

// TenantKVMetrics aggregates neutral KV reuse/charge totals, contention counters,
// and per-tenant occupancy for the Prometheus metrics surface.
type TenantKVMetrics struct {
	ReceiptsByOutcome   map[KVReceiptOutcome]int64 `json:"receipts_by_outcome"`
	ReusedBytesTotal    int64                      `json:"reused_bytes_total"`
	ChargedBytesTotal   int64                      `json:"charged_bytes_total"`
	QuotaPressureTotal  int64                      `json:"quota_pressure_total"`
	QuotaEvictionsTotal int64                      `json:"quota_evictions_total"`
	QuotaRefusalsTotal  int64                      `json:"quota_refusals_total"`
	RefusedReuseTotal   int64                      `json:"refused_reuse_total"`
	Tenants             []TenantKVOccupancy        `json:"tenants,omitempty"`
}

// WritePrometheus writes canonical Prometheus text-format metrics for neutral KV
// receipts, per-tenant occupancy, and quota/isolation contention counters.
func (m TenantKVMetrics) WritePrometheus(w io.Writer) {
	if w == nil {
		return
	}
	var b strings.Builder

	b.WriteString("# HELP fak_ctxmmu_tenant_kv_receipts_total Neutral KV cache receipts emitted by outcome. WITNESSED: recorded in-process by ctxmmu tenant KV gate.\n")
	b.WriteString("# TYPE fak_ctxmmu_tenant_kv_receipts_total counter\n")
	for _, outcome := range allKVReceiptOutcomes {
		var count int64
		if m.ReceiptsByOutcome != nil {
			count = m.ReceiptsByOutcome[outcome]
		}
		fmt.Fprintf(&b, "fak_ctxmmu_tenant_kv_receipts_total{outcome=%q} %d\n", string(outcome), count)
	}

	b.WriteString("# HELP fak_ctxmmu_tenant_kv_reused_bytes_total Resident KV prefix bytes reused within the owning tenant scope. WITNESSED: matched in-process by ctxmmu tenant prefix trie.\n")
	b.WriteString("# TYPE fak_ctxmmu_tenant_kv_reused_bytes_total counter\n")
	fmt.Fprintf(&b, "fak_ctxmmu_tenant_kv_reused_bytes_total %d\n", m.ReusedBytesTotal)

	b.WriteString("# HELP fak_ctxmmu_tenant_kv_charged_bytes_total KV prefix bytes admitted and charged to per-tenant budgets. WITNESSED: accounted in-process by ctxmmu tenant KV pool.\n")
	b.WriteString("# TYPE fak_ctxmmu_tenant_kv_charged_bytes_total counter\n")
	fmt.Fprintf(&b, "fak_ctxmmu_tenant_kv_charged_bytes_total %d\n", m.ChargedBytesTotal)

	b.WriteString("# HELP fak_ctxmmu_tenant_kv_quota_pressure_total Per-tenant KV byte quota pressure events triggering eviction or refusal. WITNESSED: counted in-process by ctxmmu quota enforcer.\n")
	b.WriteString("# TYPE fak_ctxmmu_tenant_kv_quota_pressure_total counter\n")
	fmt.Fprintf(&b, "fak_ctxmmu_tenant_kv_quota_pressure_total %d\n", m.QuotaPressureTotal)

	b.WriteString("# HELP fak_ctxmmu_tenant_kv_quota_evictions_total Tenant KV entries evicted to enforce per-tenant byte quotas. WITNESSED: evicted in-process by ctxmmu quota enforcer.\n")
	b.WriteString("# TYPE fak_ctxmmu_tenant_kv_quota_evictions_total counter\n")
	fmt.Fprintf(&b, "fak_ctxmmu_tenant_kv_quota_evictions_total %d\n", m.QuotaEvictionsTotal)

	b.WriteString("# HELP fak_ctxmmu_tenant_kv_quota_refusals_total Tenant KV admissions refused when exceeding per-tenant byte quotas. WITNESSED: refused in-process by ctxmmu quota enforcer.\n")
	b.WriteString("# TYPE fak_ctxmmu_tenant_kv_quota_refusals_total counter\n")
	fmt.Fprintf(&b, "fak_ctxmmu_tenant_kv_quota_refusals_total %d\n", m.QuotaRefusalsTotal)

	b.WriteString("# HELP fak_ctxmmu_tenant_kv_refused_reuse_total Cross-tenant KV prefix reuse attempts refused at a tenant boundary. WITNESSED: refused in-process by ctxmmu tenant isolation gate.\n")
	b.WriteString("# TYPE fak_ctxmmu_tenant_kv_refused_reuse_total counter\n")
	fmt.Fprintf(&b, "fak_ctxmmu_tenant_kv_refused_reuse_total %d\n", m.RefusedReuseTotal)

	tenants := append([]TenantKVOccupancy(nil), m.Tenants...)
	sort.Slice(tenants, func(i, j int) bool {
		return tenants[i].TenantRef < tenants[j].TenantRef
	})

	b.WriteString("# HELP fak_ctxmmu_tenant_kv_resident_bytes Current resident KV bytes held per hashed tenant scope. WITNESSED: tracked in-process by ctxmmu tenant KV pool.\n")
	b.WriteString("# TYPE fak_ctxmmu_tenant_kv_resident_bytes gauge\n")
	for _, t := range tenants {
		fmt.Fprintf(&b, "fak_ctxmmu_tenant_kv_resident_bytes{tenant_ref=%q} %d\n", t.TenantRef, t.ResidentBytes)
	}

	b.WriteString("# HELP fak_ctxmmu_tenant_kv_quota_bytes Configured KV byte quota per hashed tenant scope. WITNESSED: configured in-process on ctxmmu tenant KV pool.\n")
	b.WriteString("# TYPE fak_ctxmmu_tenant_kv_quota_bytes gauge\n")
	for _, t := range tenants {
		if t.QuotaBytes > 0 {
			fmt.Fprintf(&b, "fak_ctxmmu_tenant_kv_quota_bytes{tenant_ref=%q} %d\n", t.TenantRef, t.QuotaBytes)
		}
	}

	b.WriteString("# HELP fak_ctxmmu_tenant_kv_quota_utilization_ratio Current fraction of per-tenant KV byte quota occupied. WITNESSED: derived in-process from resident_bytes / quota_bytes.\n")
	b.WriteString("# TYPE fak_ctxmmu_tenant_kv_quota_utilization_ratio gauge\n")
	for _, t := range tenants {
		if t.QuotaBytes > 0 {
			fmt.Fprintf(&b, "fak_ctxmmu_tenant_kv_quota_utilization_ratio{tenant_ref=%q} %.6f\n", t.TenantRef, t.UtilizationRatio)
		}
	}

	_, _ = io.WriteString(w, b.String())
}

// PrometheusMetrics returns the Prometheus text exposition for these tenant KV metrics.
func (m TenantKVMetrics) PrometheusMetrics() string {
	var b strings.Builder
	m.WritePrometheus(&b)
	return b.String()
}

// KVReceiptLedger is a bounded, concurrency-safe ring buffer of neutral KVReceipts
// paired with monotonic cumulative receipt and contention counters.
type KVReceiptLedger struct {
	mu                  sync.RWMutex
	maxReceipts         int
	seq                 uint64
	ring                []KVReceipt
	head                int
	count               int
	outcomes            map[KVReceiptOutcome]int64
	reusedBytesTotal    int64
	chargedBytesTotal   int64
	quotaPressureTotal  int64
	quotaEvictionsTotal int64
	quotaRefusalsTotal  int64
	refusedReuseTotal   int64
}

// NewKVReceiptLedger constructs a bounded neutral KV receipt ledger.
func NewKVReceiptLedger(maxReceipts int) *KVReceiptLedger {
	if maxReceipts <= 0 {
		maxReceipts = DefaultMaxKVReceipts
	}
	return &KVReceiptLedger{
		maxReceipts: maxReceipts,
		ring:        make([]KVReceipt, maxReceipts),
		outcomes:    make(map[KVReceiptOutcome]int64, len(allKVReceiptOutcomes)),
	}
}

// Record appends a neutral KV receipt to the bounded ring and updates cumulative counters.
func (l *KVReceiptLedger) Record(r KVReceipt) KVReceipt {
	if l == nil {
		return r
	}
	l.mu.Lock()
	defer l.mu.Unlock()

	l.seq++
	r.Seq = l.seq
	if r.RecordedAt.IsZero() {
		r.RecordedAt = time.Now().UTC()
	}

	idx := (l.head + l.count) % l.maxReceipts
	if l.count == l.maxReceipts {
		l.ring[l.head] = r
		l.head = (l.head + 1) % l.maxReceipts
	} else {
		l.ring[idx] = r
		l.count++
	}

	l.outcomes[r.Outcome]++
	l.reusedBytesTotal += r.ReusedBytes
	l.chargedBytesTotal += r.ChargedBytes

	switch r.Outcome {
	case KVOutcomeCharged, KVOutcomeReused:
		// Normal charge/reuse counters updated above.
	case KVOutcomeEvictedQuota:
		l.quotaEvictionsTotal++
	case KVOutcomeRefusedQuota:
		l.quotaRefusalsTotal++
	case KVOutcomeRefusedCrossTenant:
		l.refusedReuseTotal++
	default:
	}

	return r
}

// RecordQuotaPressure increments the quota-pressure contention counter when an
// admission encounters a tenant's byte ceiling (whether resolved via eviction or refusal).
func (l *KVReceiptLedger) RecordQuotaPressure() {
	if l == nil {
		return
	}
	l.mu.Lock()
	l.quotaPressureTotal++
	l.mu.Unlock()
}

// Snapshot returns a chronological copy of retained neutral KV receipts.
func (l *KVReceiptLedger) Snapshot() []KVReceipt {
	if l == nil {
		return nil
	}
	l.mu.RLock()
	defer l.mu.RUnlock()

	if l.count == 0 {
		return nil
	}
	out := make([]KVReceipt, l.count)
	for i := 0; i < l.count; i++ {
		out[i] = l.ring[(l.head+i)%l.maxReceipts]
	}
	return out
}

// SnapshotForTenant returns retained neutral KV receipts matching the given tenant's scope ref.
func (l *KVReceiptLedger) SnapshotForTenant(tenant string) []KVReceipt {
	ref := TenantScopeRef(tenant)
	if l == nil || ref == "" {
		return nil
	}
	all := l.Snapshot()
	var out []KVReceipt
	for _, r := range all {
		if r.TenantRef == ref {
			out = append(out, r)
		}
	}
	return out
}

// Len returns the number of receipts currently retained in the bounded ring.
func (l *KVReceiptLedger) Len() int {
	if l == nil {
		return 0
	}
	l.mu.RLock()
	defer l.mu.RUnlock()
	return l.count
}

// Metrics folds the ledger's cumulative counters with live per-tenant occupancy facts.
func (l *KVReceiptLedger) Metrics(tenants []TenantKVOccupancy) TenantKVMetrics {
	outcomes := make(map[KVReceiptOutcome]int64, len(allKVReceiptOutcomes))
	for _, k := range allKVReceiptOutcomes {
		outcomes[k] = 0
	}
	if l == nil {
		return TenantKVMetrics{
			ReceiptsByOutcome: outcomes,
			Tenants:           tenants,
		}
	}
	l.mu.RLock()
	defer l.mu.RUnlock()

	for k, v := range l.outcomes {
		outcomes[k] = v
	}
	return TenantKVMetrics{
		ReceiptsByOutcome:   outcomes,
		ReusedBytesTotal:    l.reusedBytesTotal,
		ChargedBytesTotal:   l.chargedBytesTotal,
		QuotaPressureTotal:  l.quotaPressureTotal,
		QuotaEvictionsTotal: l.quotaEvictionsTotal,
		QuotaRefusalsTotal:  l.quotaRefusalsTotal,
		RefusedReuseTotal:   l.refusedReuseTotal,
		Tenants:             tenants,
	}
}
