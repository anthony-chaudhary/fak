package leaseref

import (
	"context"
	"os/exec"
	"testing"
	"time"
)

func TestNoTTLAgeStaleReclaimAndLiveRefusal(t *testing.T) {
	now := time.Unix(2000000, 0).UTC()
	staleAcquired := now.Unix() - NoTTLStaleAgeS - 60
	youngAcquired := now.Unix() - 60

	t.Run("no_ttl_no_descriptor_age_stale_admits_reclaim", func(t *testing.T) {
		rec := Record{
			ID:         "lease-stale-nottl",
			SessionID:  "sess-missing",
			Holder:     "node-a:worker-1",
			TreeGlobs:  []string{"internal/leaseref/**"},
			AcquiredAt: staleAcquired,
			TTLSeconds: 0,
		}
		class, kind, _ := ClassifyLiveness(rec, map[string]SessionDescriptor{}, "sess-other", now)
		if class != LivenessPeerDead || kind != EvidenceNoTTLAgeExceeded {
			t.Fatalf("ClassifyLiveness = (%q, %q), want (%q, %q)", class, kind, LivenessPeerDead, EvidenceNoTTLAgeExceeded)
		}
		if !EvidenceIsPositive(kind) {
			t.Fatalf("EvidenceIsPositive(%q) = false, want true", kind)
		}
		ev, drop := CascadeDrop(rec, map[string]SessionDescriptor{}, now)
		if !drop || ev.Reason != RemovalNoTTLAgeExceeded {
			t.Fatalf("CascadeDrop = (%+v, %v), want drop with reason %q", ev, drop, RemovalNoTTLAgeExceeded)
		}
	})

	t.Run("no_ttl_unbound_age_stale_admits_reclaim", func(t *testing.T) {
		rec := Record{
			ID:         "lease-unbound-stale",
			Holder:     "node-a:worker-2",
			TreeGlobs:  []string{"internal/leaseref/**"},
			AcquiredAt: staleAcquired,
			TTLSeconds: 0,
		}
		class, kind, _ := ClassifyLiveness(rec, nil, "", now)
		if class != LivenessPeerDead || kind != EvidenceNoTTLAgeExceeded {
			t.Fatalf("ClassifyLiveness = (%q, %q), want (%q, %q)", class, kind, LivenessPeerDead, EvidenceNoTTLAgeExceeded)
		}
		ev, drop := CascadeDrop(rec, nil, now)
		if !drop || ev.Reason != RemovalNoTTLAgeExceeded {
			t.Fatalf("CascadeDrop = (%+v, %v), want drop with reason %q", ev, drop, RemovalNoTTLAgeExceeded)
		}
	})

	t.Run("no_ttl_heartbeating_peer_refused", func(t *testing.T) {
		rec := Record{
			ID:         "lease-live-nottl",
			SessionID:  "sess-live",
			Holder:     "node-b:worker-3",
			TreeGlobs:  []string{"internal/leaseref/**"},
			AcquiredAt: staleAcquired,
			TTLSeconds: 0,
		}
		sessions := map[string]SessionDescriptor{
			"sess-live": {
				PCBState:  "RUNNING",
				UpdatedAt: now.Unix() - 5,
				TTLSecs:   120,
			},
		}
		class, kind, _ := ClassifyLiveness(rec, sessions, "sess-other", now)
		if class != LivenessPeerLive || kind != EvidenceHeartbeating {
			t.Fatalf("ClassifyLiveness = (%q, %q), want (%q, %q)", class, kind, LivenessPeerLive, EvidenceHeartbeating)
		}
		if _, drop := CascadeDrop(rec, sessions, now); drop {
			t.Fatalf("CascadeDrop must refuse live heartbeating peer")
		}
	})

	t.Run("no_ttl_no_descriptor_young_stays_peer_unknown", func(t *testing.T) {
		rec := Record{
			ID:         "lease-young-nottl",
			SessionID:  "sess-missing",
			Holder:     "node-a:worker-4",
			TreeGlobs:  []string{"internal/leaseref/**"},
			AcquiredAt: youngAcquired,
			TTLSeconds: 0,
		}
		class, kind, _ := ClassifyLiveness(rec, map[string]SessionDescriptor{}, "sess-other", now)
		if class != LivenessPeerUnknown || kind != EvidenceNoDescriptor {
			t.Fatalf("ClassifyLiveness = (%q, %q), want (%q, %q)", class, kind, LivenessPeerUnknown, EvidenceNoDescriptor)
		}
		if _, drop := CascadeDrop(rec, map[string]SessionDescriptor{}, now); drop {
			t.Fatalf("CascadeDrop must refuse young no-descriptor lease")
		}
	})

	t.Run("store_acquire_fenced_and_reap_no_ttl_age_stale_vs_live", func(t *testing.T) {
		dir := t.TempDir()
		if out, err := exec.Command("git", "init", dir).CombinedOutput(); err != nil {
			t.Fatalf("git init: %v: %s", err, out)
		}
		st := NewInDir(dir)
		ctx := context.Background()
		t0 := time.Unix(1_000_000, 0).UTC()
		tStale := t0.Add(time.Duration(NoTTLStaleAgeS+60) * time.Second)

		staleRec := Record{
			ID:         "lane-stale",
			SessionID:  "sess-absent",
			Holder:     "node-a:worker-1",
			TreeGlobs:  []string{"internal/leaseref/**"},
			AcquiredAt: t0.Unix(),
			Generation: 1,
			TTLSeconds: 0,
		}
		if _, err := st.putBlobRef(ctx, staleRec.Ref(), staleRec); err != nil {
			t.Fatalf("seed legacy staleRec: %v", err)
		}

		reclaimRec := Record{
			ID:         "lane-stale",
			SessionID:  "sess-reclaimer",
			Holder:     "node-b:worker-2",
			TreeGlobs:  []string{"internal/leaseref/**"},
			TTLSeconds: 600,
		}
		got2, v2, err := st.AcquireFenced(ctx, reclaimRec, tStale)
		if err != nil || !v2.OK || got2.Generation != 2 || got2.Holder != "node-b:worker-2" {
			t.Fatalf("expected non-force reclaim admitted with gen=2: got=%+v v=%+v err=%v", got2, v2, err)
		}

		liveRec := Record{
			ID:         "lane-live",
			SessionID:  "sess-live-peer",
			Holder:     "node-a:worker-3",
			TreeGlobs:  []string{"internal/leaseref/**"},
			AcquiredAt: t0.Unix(),
			Generation: 1,
			TTLSeconds: 0,
		}
		if _, err := st.putBlobRef(ctx, liveRec.Ref(), liveRec); err != nil {
			t.Fatalf("seed legacy liveRec: %v", err)
		}
		if _, err := st.PublishSession(ctx, SessionDescriptor{
			ID:        "sess-live-peer",
			PCBState:  "RUNNING",
			UpdatedAt: tStale.Unix() - 5,
			TTLSecs:   120,
		}); err != nil {
			t.Fatalf("PublishSession: %v", err)
		}

		stealRec := Record{
			ID:         "lane-live",
			SessionID:  "sess-thief",
			Holder:     "node-b:worker-4",
			TreeGlobs:  []string{"internal/leaseref/**"},
			TTLSeconds: 600,
		}
		if _, v, err := st.AcquireFenced(ctx, stealRec, tStale); err != nil || v.OK || v.Reason != ReasonLeaseHeld {
			t.Fatalf("heartbeating no-TTL peer must be refused with LEASE_HELD: v=%+v err=%v", v, err)
		}

		reapTarget := Record{
			ID:         "lane-reap-nottl",
			SessionID:  "sess-gone",
			Holder:     "node-a:worker-5",
			TreeGlobs:  []string{"internal/leaseref/**"},
			AcquiredAt: t0.Unix(),
			Generation: 1,
			TTLSeconds: 0,
		}
		if _, err := st.putBlobRef(ctx, reapTarget.Ref(), reapTarget); err != nil {
			t.Fatalf("seed legacy reapTarget: %v", err)
		}

		reaped, err := st.Reap(ctx, tStale)
		if err != nil {
			t.Fatalf("Reap: %v", err)
		}
		foundReaped := false
		for _, id := range reaped {
			if id == "lane-reap-nottl" {
				foundReaped = true
			}
			if id == "lane-live" {
				t.Fatalf("Reap must not collect live heartbeating peer lane-live")
			}
		}
		if !foundReaped {
			t.Fatalf("Reap did not collect age-stale no-TTL lane-reap-nottl; reaped=%v", reaped)
		}
	})
}
