package model

import (
	"bytes"
	"testing"
)

func expertWarmPlanProfile(count int) ExpertWarmProfile {
	id := expertWarmTestIdentity()
	entries := make([]ExpertWarmDemandEntry, 0, count)
	for e := 0; e < count; e++ {
		entries = append(entries, ExpertWarmDemandEntry{Layer: 0, Expert: e, Count: float64(count - e)})
	}
	return ExpertWarmProfile{Identity: id, Entries: entries}
}

func expertWarmV41Model(t *testing.T, hidden, experts, topK int, hostBytes int64) (*Model, *ExpertCheckpointTier, int64) {
	t.Helper()
	resident := expertPrefetchModel(t, hidden, experts, topK)

	var blob []byte
	fused := make([]FusedExpertTensor, 0, 3)
	for _, proj := range []string{"gate", "up", "down"} {
		suffix := proj + "_proj.weight"
		offset := int64(len(blob))
		for e := 0; e < experts; e++ {
			blob = append(blob, resident.q4kw[expertName(0, e, suffix)].raw...)
		}
		fused = append(fused, FusedExpertTensor{
			Name:    "blk.0.ffn_" + proj + "_exps.weight",
			Layer:   0,
			Proj:    proj + "_proj",
			Arch:    "deepseek41",
			Quant:   ExpertCheckpointQ4K,
			Offset:  offset,
			Experts: experts,
			Rows:    hidden,
			Cols:    hidden,
		})
	}
	stride := int64(len(resident.q4kw[expertName(0, 0, "gate_proj.weight")].raw))

	m := &Model{Cfg: resident.Cfg, q4kw: map[string]*q4kTensor{routerName(0): resident.q4kw[routerName(0)]}}
	tier := NewExpertCheckpointTier(hostBytes)
	if err := tier.AddShard(bytes.NewReader(blob), int64(len(blob)), fused); err != nil {
		t.Fatalf("AddShard over a well-formed %d-byte V4.1 checkpoint: %v", len(blob), err)
	}
	m.SetExpertCheckpoint(tier)
	return m, tier, stride
}

func TestV41ExpertCacheWarmPlan(t *testing.T) {
	const H, E, K = 256, 8, 4
	id := expertWarmTestIdentity()

	t.Run("warmed_projection_is_served_without_a_further_read", func(t *testing.T) {
		_, _, stride := expertWarmV41Model(t, H, E, K, 0)
		m, tier, _ := expertWarmV41Model(t, H, E, K, int64(3*E)*stride)

		profile := expertWarmPlanProfile(2)
		res := m.WarmExpertProfile(profile, id, int64(3*2)*stride)
		if res.Reason != ExpertWarmReasonPlanned {
			t.Fatalf("warm reason = %q; want planned", res.Reason)
		}
		if res.RetainedBytes <= 0 || res.Retained == 0 {
			t.Fatalf("warm retained nothing: %+v", res)
		}
		if res.ReadBytes != res.RetainedBytes {
			t.Fatalf("warm read %d bytes but retained %d; a warm read must be the residency it keeps",
				res.ReadBytes, res.RetainedBytes)
		}

		afterWarm := tier.Stats().Reads
		if afterWarm == 0 {
			t.Fatal("warm issued no reads; the later no-read claim would be vacuous")
		}

		cold, err := m.v41ExpertF32(0, "ffn.experts.0.w1.weight")
		if err != nil {
			t.Fatalf("demand for a warmed projection: %v", err)
		}
		if got := tier.Stats().Reads; got != afterWarm {
			t.Fatalf("a warmed projection cost %d further reads (Reads %d -> %d); it was not retained",
				got-afterWarm, afterWarm, got)
		}

		want := coldExpertProjection(t, H, E, K, 0, "ffn.experts.0.w1.weight")
		if len(cold) != len(want) {
			t.Fatalf("warmed projection length %d, want %d", len(cold), len(want))
		}
		for i := range want {
			if cold[i] != want[i] {
				t.Fatalf("warmed projection differs from a cold read at %d: %v vs %v", i, cold[i], want[i])
			}
		}
		if st := tier.Stats(); st.BudgetBytes != int64(3*E)*stride {
			t.Fatalf("tier budget changed to %d; the warm must respect the declared ceiling", st.BudgetBytes)
		}
	})

	t.Run("budget_zero_skips_and_never_warms", func(t *testing.T) {
		m, _, _ := expertWarmV41Model(t, H, E, K, 0)
		res := m.WarmExpertProfile(expertWarmPlanProfile(2), id, 0)
		if res.Warmed() {
			t.Fatalf("zero-budget warm retained bytes: %+v", res)
		}
		if res.Reason != ExpertWarmReasonBudgetZero {
			t.Fatalf("reason = %q; want %q", res.Reason, ExpertWarmReasonBudgetZero)
		}
		if res.RetainedBytes != 0 || res.ReadBytes != 0 {
			t.Fatalf("skipped warm still moved bytes: %+v", res)
		}
	})

	t.Run("insufficient_budget_retains_nothing_and_reports_skipped", func(t *testing.T) {
		_, _, stride := expertWarmV41Model(t, H, E, K, 0)
		m, tier, _ := expertWarmV41Model(t, H, E, K, stride/2)
		res := m.WarmExpertProfile(expertWarmPlanProfile(1), id, stride)
		if res.Warmed() {
			t.Fatalf("warm retained bytes under a sub-projection budget: %+v", res)
		}
		if res.Reason != ExpertWarmReasonNoFit && res.Reason != ExpertWarmReasonBudgetZero {
			t.Fatalf("reason = %q; want no_fit or budget_zero", res.Reason)
		}
		if got := tier.Stats().Reads; got != 0 {
			t.Fatalf("a warm that cannot retain anything issued %d reads; a warm must not stream-and-drop", got)
		}
	})

	t.Run("warm_does_not_evict_demand_hot_state", func(t *testing.T) {
		_, _, stride := expertWarmV41Model(t, H, E, K, 0)
		m, tier, _ := expertWarmV41Model(t, H, E, K, int64(6)*stride)
		if _, err := m.v41ExpertF32(0, "ffn.experts.4.w1.weight"); err != nil {
			t.Fatalf("establishing the demanded hot entry: %v", err)
		}
		demandReads := tier.Stats().Reads

		res := m.WarmExpertProfile(expertWarmPlanProfile(2), id, int64(3*2)*stride)
		if res.Reason != ExpertWarmReasonPlanned {
			t.Fatalf("reason = %q; want planned", res.Reason)
		}

		if _, err := m.v41ExpertF32(0, "ffn.experts.4.w1.weight"); err != nil {
			t.Fatalf("re-demand for the hot entry: %v", err)
		}
		if got := tier.Stats().Reads; got != demandReads+res.Reads {
			t.Fatalf("re-demanding the hot entry cost a further read (Reads %d -> %d, warm read %d); "+
				"the warm evicted demanded hot state", demandReads, got, res.Reads)
		}
	})

	t.Run("stale_identity_warms_nothing", func(t *testing.T) {
		_, _, stride := expertWarmV41Model(t, H, E, K, 0)
		m, tier, _ := expertWarmV41Model(t, H, E, K, int64(3*E)*stride)
		stale := ExpertWarmProfileIdentity{Checkpoint: "other", Quantization: "Q2_K", Layout: "ffn.experts"}
		res := m.WarmExpertProfile(expertWarmPlanProfile(2), stale, int64(3*2)*stride)
		if res.Warmed() || res.Reason != ExpertWarmReasonStaleIdentity {
			t.Fatalf("stale profile: warmed=%v reason=%q; want skipped/stale_identity", res.Warmed(), res.Reason)
		}
		if got := tier.Stats().Reads; got != 0 {
			t.Fatalf("a stale-identity warm issued %d reads", got)
		}
	})

	t.Run("nil_tier_skips_without_panicking", func(t *testing.T) {
		var m *Model
		res := m.WarmExpertProfile(expertWarmPlanProfile(1), id, 1<<20)
		if res.Warmed() {
			t.Fatalf("nil model warmed bytes: %+v", res)
		}
	})
}

func coldExpertProjection(t *testing.T, hidden, experts, topK int, layer int, leaf string) []float32 {
	t.Helper()
	m, _, _ := expertWarmV41Model(t, hidden, experts, topK, 0)
	w, err := m.v41ExpertF32(layer, leaf)
	if err != nil {
		t.Fatalf("cold read of %s: %v", leaf, err)
	}
	return w
}

func TestV41ExpertCacheWarmPlanReadsAreAttributedSeparately(t *testing.T) {
	const H, E, K = 256, 8, 4
	id := expertWarmTestIdentity()
	_, _, stride := expertWarmV41Model(t, H, E, K, 0)
	m, tier, _ := expertWarmV41Model(t, H, E, K, int64(3*E)*stride)

	profile := expertWarmPlanProfile(2)
	res := m.WarmExpertProfile(profile, id, int64(3*2)*stride)
	if res.Reason != ExpertWarmReasonPlanned {
		t.Fatalf("reason = %q; want planned", res.Reason)
	}

	if len(profile.Entries) != 2 {
		t.Fatalf("warm mutated the caller's profile: %d entries", len(profile.Entries))
	}
	st := tier.Stats()
	if st.Reads != res.Reads || st.BytesRead != res.ReadBytes {
		t.Fatalf("warm counters (%d reads/%d bytes) diverge from the tier ledger (%d/%d)",
			res.Reads, res.ReadBytes, st.Reads, st.BytesRead)
	}
	if st.ResidentBytes < res.RetainedBytes {
		t.Fatalf("tier resident bytes %d < warm retained %d", st.ResidentBytes, res.RetainedBytes)
	}
}
