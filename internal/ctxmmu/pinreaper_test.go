package ctxmmu_test

import (
	"bytes"
	"context"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
)

const (
	reapTTL = int64(60_000)    // the TTL under test, millis
	reapT0  = int64(1_000_000) // synthetic epoch the injected clock starts from
)

func quarantinePin(t *testing.T, m *ctxmmu.MMU, i int, stamp int64) string {
	t.Helper()
	c := call("read_file")
	r := result(c, poison(i))
	if v := m.Admit(context.Background(), c, r); v.Kind != abi.VerdictQuarantine {
		t.Fatalf("admit %d: want VerdictQuarantine, got %v", i, v.Kind)
	}
	id := r.Meta["quarantine_id"]
	if id == "" {
		t.Fatalf("admit %d: no quarantine_id stamped", i)
	}
	if !m.TouchPin(id, stamp) {
		t.Fatalf("TouchPin(%q) reported unheld immediately after quarantine", id)
	}
	return id
}

func TestReapExpiredPinIsForceUnpinned(t *testing.T) {
	ctx := context.Background()
	m := ctxmmu.NewWithLimit(64)
	id := quarantinePin(t, m, 100, reapT0)

	if got := m.ReapExpiredPins(reapT0+reapTTL+1, reapTTL); got != 1 {
		t.Fatalf("ReapExpiredPins = %d, want 1 (pin idle past TTL)", got)
	}
	if got := m.ForcedUnpins(); got != 1 {
		t.Fatalf("ForcedUnpins = %d, want 1", got)
	}
	if got := m.Evicted(); got != 0 {
		t.Fatalf("Evicted = %d, want 0 — the TTL reap must not count as a cap eviction", got)
	}
	if hl := m.HeldLen(); hl != 0 {
		t.Fatalf("HeldLen = %d after reap, want 0", hl)
	}
	m.Clear(id)
	if _, err := m.PageIn(ctx, id); err == nil {
		t.Fatalf("reaped id %q must refuse PageIn, but it returned bytes", id)
	}
	if m.TouchPin(id, reapT0+reapTTL+2) {
		t.Fatalf("TouchPin on reaped id %q must report unheld", id)
	}
}

func TestRepinResetsKeepalive(t *testing.T) {
	m := ctxmmu.NewWithLimit(64)
	id := quarantinePin(t, m, 200, reapT0)

	t1 := reapT0 + reapTTL/2 // repin well within the original TTL
	if !m.TouchPin(id, t1) {
		t.Fatalf("repin TouchPin(%q) reported unheld", id)
	}
	now := reapT0 + reapTTL + reapTTL/4
	if got := m.ReapExpiredPins(now, reapTTL); got != 0 {
		t.Fatalf("ReapExpiredPins = %d, want 0 — repin at %d must reset the keepalive", got, t1)
	}
	if got := m.ForcedUnpins(); got != 0 {
		t.Fatalf("ForcedUnpins = %d, want 0 after a keepalive save", got)
	}
	if hl := m.HeldLen(); hl != 1 {
		t.Fatalf("HeldLen = %d, want 1 (repinned entry survives)", hl)
	}
	if got := m.ReapExpiredPins(t1+reapTTL+1, reapTTL); got != 1 {
		t.Fatalf("ReapExpiredPins = %d, want 1 once the repin's own TTL lapses", got)
	}
	if got := m.ForcedUnpins(); got != 1 {
		t.Fatalf("ForcedUnpins = %d, want 1 after the repin's TTL lapsed", got)
	}
}

func TestPinWithinTTLSurvivesReap(t *testing.T) {
	ctx := context.Background()
	m := ctxmmu.NewWithLimit(64)
	id := quarantinePin(t, m, 300, reapT0)

	if got := m.ReapExpiredPins(reapT0+reapTTL, reapTTL); got != 0 {
		t.Fatalf("ReapExpiredPins = %d, want 0 — idle exactly TTL is not expired (strict >)", got)
	}
	if got := m.ForcedUnpins(); got != 0 {
		t.Fatalf("ForcedUnpins = %d, want 0", got)
	}
	if hl := m.HeldLen(); hl != 1 {
		t.Fatalf("HeldLen = %d, want 1", hl)
	}
	m.Clear(id)
	got, err := m.PageIn(ctx, id)
	if err != nil {
		t.Fatalf("surviving pin should page in after a witness clear: %v", err)
	}
	if !bytes.Equal(got, poison(300)) {
		t.Fatalf("page-in returned wrong bytes")
	}
}

func TestReapIsIdempotentAtSameNow(t *testing.T) {
	m := ctxmmu.NewWithLimit(64)
	quarantinePin(t, m, 400, reapT0)
	quarantinePin(t, m, 401, reapT0)

	now := reapT0 + reapTTL + 1
	if got := m.ReapExpiredPins(now, reapTTL); got != 2 {
		t.Fatalf("first ReapExpiredPins = %d, want 2", got)
	}
	if got := m.ReapExpiredPins(now, reapTTL); got != 0 {
		t.Fatalf("second ReapExpiredPins at same now = %d, want 0 (idempotent)", got)
	}
	if got := m.ForcedUnpins(); got != 2 {
		t.Fatalf("ForcedUnpins = %d, want 2 (second sweep must not double-count)", got)
	}
	if hl := m.HeldLen(); hl != 0 {
		t.Fatalf("HeldLen = %d, want 0", hl)
	}
}

func TestHoldStampsKeepaliveOnQuarantine(t *testing.T) {
	m := ctxmmu.NewWithLimit(64)
	c := call("read_file")
	r := result(c, poison(500))
	if v := m.Admit(context.Background(), c, r); v.Kind != abi.VerdictQuarantine {
		t.Fatalf("want VerdictQuarantine, got %v", v.Kind)
	}
	after := time.Now().UnixMilli()
	if got := m.ReapExpiredPins(after+reapTTL+1, reapTTL); got != 1 {
		t.Fatalf("ReapExpiredPins = %d, want 1 — the hold path must stamp the keepalive", got)
	}
}

func TestReapReleasesCASPin(t *testing.T) {
	ctx := context.Background()
	if abi.ActiveResolver() != testCAS {
		t.Fatal("CAS pin witness must use the suite's registered resolver")
	}
	secret := []byte("sk-reaperpin" + strings.Repeat("q", 400))
	old := testCAS.MaxBytes()
	budget := testCAS.Bytes() + int64(len(secret)) + 4096
	testCAS.SetMaxBytes(budget)
	defer testCAS.SetMaxBytes(old)

	m := ctxmmu.NewWithLimit(64)
	c := call("read_secret")
	r := result(c, secret)
	if v := m.Admit(ctx, c, r); v.Kind != abi.VerdictQuarantine {
		t.Fatalf("want Quarantine, got %v", v.Kind)
	}
	id := r.Meta["quarantine_id"]
	handle := m.Held()[id]
	if handle.Digest == "" {
		t.Fatalf("quarantine handle carries no CAS digest — body did not page out")
	}

	churn := func(phase string) {
		t.Helper()
		for i, n := 0, int(budget/1024)+8; i < n; i++ {
			body := bytes.Repeat([]byte{0xCC}, 1024) // >256B: lands in the CAS
			copy(body, fmt.Sprintf("churn-%s-%d", phase, i))
			if _, err := testCAS.Put(ctx, body); err != nil {
				t.Fatalf("churn put: %v", err)
			}
		}
	}

	churn("held")
	if _, err := testCAS.Resolve(ctx, handle); err != nil {
		t.Fatalf("pinned quarantine bytes evicted while still held: %v", err)
	}

	if !m.TouchPin(id, reapT0) {
		t.Fatalf("TouchPin(%q) reported unheld", id)
	}
	if got := m.ReapExpiredPins(reapT0+reapTTL+1, reapTTL); got != 1 {
		t.Fatalf("ReapExpiredPins = %d, want 1", got)
	}

	churn("reaped")
	if _, err := testCAS.Resolve(ctx, handle); err == nil {
		t.Fatalf("reaped pin still protects its CAS bytes — UnpinResolved was not called")
	}
}

func TestReapComposesWithCountCapEviction(t *testing.T) {
	const cap = 4
	m := ctxmmu.NewWithLimit(cap)
	for i := 0; i < cap*2; i++ {
		quarantinePin(t, m, 600+i, reapT0)
	}
	if got := m.Evicted(); got != int64(cap) {
		t.Fatalf("Evicted = %d, want %d after overflowing the cap", got, cap)
	}
	if got := m.ForcedUnpins(); got != 0 {
		t.Fatalf("ForcedUnpins = %d, want 0 before any reap", got)
	}
	if got := m.ReapExpiredPins(reapT0+reapTTL+1, reapTTL); got != cap {
		t.Fatalf("ReapExpiredPins = %d, want %d (every survivor idle past TTL)", got, cap)
	}
	if got, want := m.ForcedUnpins(), int64(cap); got != want {
		t.Fatalf("ForcedUnpins = %d, want %d", got, want)
	}
	if got := m.Evicted(); got != int64(cap) {
		t.Fatalf("Evicted = %d, want %d — the reap must not move the cap counter", got, cap)
	}
	if hl := m.HeldLen(); hl != 0 {
		t.Fatalf("HeldLen = %d, want 0 after the reap", hl)
	}
	for i := 0; i < cap*2; i++ {
		quarantinePin(t, m, 700+i, reapT0)
	}
	if hl := m.HeldLen(); hl != cap {
		t.Fatalf("HeldLen = %d, want %d after the second wave", hl, cap)
	}
	if got, want := m.Evicted(), int64(2*cap); got != want {
		t.Fatalf("Evicted = %d, want %d — stale reaped slots must not be counted as evictions", got, want)
	}
	if got, want := m.ForcedUnpins(), int64(cap); got != want {
		t.Fatalf("ForcedUnpins = %d, want %d (unchanged by cap evictions)", got, want)
	}
}
