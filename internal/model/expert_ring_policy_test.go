package model

import (
	"math"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func expertPolicySession(m *Model, ringBytes int64, policy ExpertRingEvictPolicy) *Session {
	be := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
	return &Session{
		M: m, Backend: be, Q4K: true, halW: map[string]compute.Tensor{},
		ExpertRingBytes: ringBytes,
		ExpertRingEvict: policy,
	}
}

func expertJitterWindow(hot, cold int) []int {
	var w []int
	touchHot := func() {
		for e := 0; e < hot; e++ {
			w = append(w, e)
		}
	}
	touchHot()
	touchHot()
	for c := 0; c < cold; c++ {
		w = append(w, hot+c)
		touchHot()
	}
	return w
}

func driveExpertWindow(s *Session, m *Model, window []int) ExpertRingStats {
	x := expertRingTestInput(m.Cfg.HiddenSize)
	for _, e := range window {
		expertSwiGLU(m, 0, e, x, sessionQ4KKernel{s: s})
	}
	return s.ExpertRing()
}

func TestExpertRingValueAwarePolicyBeatsLRUOnJitter(t *testing.T) {
	const H, E = 256, 8
	m := expertRingTestModel(t, H, E)
	perWeight := expertRingWeightBytes(t, m)
	budget := perWeight * 6 // two whole experts: exactly the hot set, with nothing spare for jitter
	window := expertJitterWindow(2, 6)

	lruSession := expertPolicySession(m, budget, ExpertRingEvictLRU)
	defer lruSession.Close()
	lru := driveExpertWindow(lruSession, m, window)

	vaSession := expertPolicySession(m, budget, ExpertRingEvictValueAware)
	defer vaSession.Close()
	va := driveExpertWindow(vaSession, m, window)

	t.Logf("lru: page-ins=%d hits=%d evictions=%d", lru.PageIns, lru.Hits, lru.Evictions)
	t.Logf("value-aware: page-ins=%d hits=%d evictions=%d", va.PageIns, va.Hits, va.Evictions)

	if va.PageIns >= lru.PageIns {
		t.Fatalf("value-aware paged in %d weights vs LRU's %d — the policy seam bought nothing", va.PageIns, lru.PageIns)
	}
	if va.Hits <= lru.Hits {
		t.Fatalf("value-aware scored %d hits vs LRU's %d — fewer page-ins must not come from doing less work", va.Hits, lru.Hits)
	}
	for name, st := range map[string]ExpertRingStats{"lru": lru, "value-aware": va} {
		if st.PeakBytes > st.BudgetBytes {
			t.Fatalf("%s peak resident %d exceeds budget %d", name, st.PeakBytes, st.BudgetBytes)
		}
	}
	if va.Hits+va.PageIns != lru.Hits+lru.PageIns {
		t.Fatalf("accesses differ (%d vs %d); the two runs did not see the same workload",
			va.Hits+va.PageIns, lru.Hits+lru.PageIns)
	}
}

func TestExpertRingDefaultPolicyIsLRUUnchanged(t *testing.T) {
	const H, E = 256, 8
	m := expertRingTestModel(t, H, E)
	perWeight := expertRingWeightBytes(t, m)
	window := expertJitterWindow(2, 6)

	declared := expertPolicySession(m, perWeight*6, ExpertRingEvictLRU)
	defer declared.Close()
	withLRU := driveExpertWindow(declared, m, window)

	silent := expertRingSession(m, perWeight*6)
	defer silent.Close()
	byDefault := driveExpertWindow(silent, m, window)

	if withLRU != byDefault {
		t.Fatalf("declaring ExpertRingEvictLRU changed the ledger: %+v vs default %+v", withLRU, byDefault)
	}
	if silent.expertRing.heat != nil {
		t.Fatal("the default policy allocated a heat map; LRU must cost nothing it did not cost before")
	}
	if silent.expertRing.policy != ExpertRingEvictLRU {
		t.Fatalf("default ring policy = %v, want LRU", silent.expertRing.policy)
	}
}

func TestSelectExpertRingEvictPolicyPromotesOnlyOnEvidence(t *testing.T) {
	jitter := GenerateHotSetJitterTrace(2, 6, 1024, 2048)
	policy, decision, err := SelectExpertRingEvictPolicy(jitter, ExpertResidencyLFUOptions{})
	if err != nil {
		t.Fatalf("SelectExpertRingEvictPolicy(jitter): %v", err)
	}
	if policy != ExpertRingEvictValueAware || !decision.Promoted {
		t.Fatalf("jitter trace did not promote: %+v", decision)
	}
	if decision.EvictionDelta <= 0 || decision.HitDelta < 0 {
		t.Fatalf("promoted on the wrong evidence: eviction delta %d, hit delta %d", decision.EvictionDelta, decision.HitDelta)
	}
	if decision.CandidateGoodDecisionRatio < decision.LRUGoodDecisionRatio {
		t.Fatalf("promoted a policy further from the oracle than LRU: %.3f vs %.3f",
			decision.CandidateGoodDecisionRatio, decision.LRUGoodDecisionRatio)
	}

	var sweep []ExpertAccessTraceEvent
	for i := 0; i < 16; i++ {
		sweep = append(sweep, ExpertAccessTraceEvent{Layer: 0, Expert: i % 4, WeightBytes: 1024})
	}
	flat := ExpertAccessTrace{
		Schema: ExpertReplayTraceSchema, Name: "round-robin-sweep", Source: "synthetic",
		BudgetBytes: 2048, Events: sweep,
	}
	policy, decision, err = SelectExpertRingEvictPolicy(flat, ExpertResidencyLFUOptions{})
	if err != nil {
		t.Fatalf("SelectExpertRingEvictPolicy(sweep): %v", err)
	}
	if policy != ExpertRingEvictLRU || decision.Promoted {
		t.Fatalf("a tie promoted the candidate: %+v", decision)
	}
	if decision.Reason == "" {
		t.Fatal("the gate kept LRU without saying why; an unexplained demotion is indistinguishable from a default")
	}

	policy, decision, err = SelectExpertRingEvictPolicy(ExpertAccessTrace{}, ExpertResidencyLFUOptions{})
	if err == nil {
		t.Fatal("an empty trace was scored rather than refused")
	}
	if policy != ExpertRingEvictLRU || decision.Promoted {
		t.Fatalf("an unmeasurable trace changed the policy: %+v", decision)
	}
}

func TestExpertRingTraceFeedsTheGate(t *testing.T) {
	const H, E = 256, 8
	m := expertRingTestModel(t, H, E)
	perWeight := expertRingWeightBytes(t, m)
	budget := perWeight * 6
	window := expertJitterWindow(2, 6)

	s := expertPolicySession(m, budget, ExpertRingEvictLRU) // measure while running the incumbent
	defer s.Close()
	driveExpertWindow(s, m, window)

	trace := s.ExpertRingTrace()
	if trace.BudgetBytes != budget {
		t.Fatalf("trace budget %d, want the ring's own %d", trace.BudgetBytes, budget)
	}
	if len(trace.Events) != len(window) {
		t.Fatalf("trace has %d accesses for a %d-activation window; the three projections of one activation must coalesce into one access",
			len(trace.Events), len(window))
	}
	for i, e := range trace.Events {
		if e.Expert != window[i] || e.Layer != 0 {
			t.Fatalf("trace event %d = (layer %d, expert %d), want expert %d in order", i, e.Layer, e.Expert, window[i])
		}
		if e.WeightBytes != perWeight*3 {
			t.Fatalf("trace event %d sized %d, want one whole expert (%d)", i, e.WeightBytes, perWeight*3)
		}
	}
	if trace.UnsizedTouches != 0 {
		t.Fatalf("%d accesses were dropped from a window far under the trace limit", trace.UnsizedTouches)
	}

	policy, decision, err := s.SelectExpertRingEvictPolicy(ExpertResidencyLFUOptions{})
	if err != nil {
		t.Fatalf("gate over the live trace: %v", err)
	}
	if policy != ExpertRingEvictValueAware || !decision.Promoted {
		t.Fatalf("the gate did not recommend the policy that wins live on this workload: %+v", decision)
	}
	t.Logf("verdict: %s", decision.Reason)
}

func TestExpertRingValueAwareRespectsPins(t *testing.T) {
	const H, E = 256, 8
	m := expertRingTestModel(t, H, E)
	perWeight := expertRingWeightBytes(t, m)
	usage := filepath.Join(t.TempDir(), "expert-usage.json")

	warm := expertPinSession(m, perWeight*6, 1, usage)
	driveExpertWindow(warm, m, []int{0, 0, 0, 1})
	if _, err := warm.ExpertRingEndTurn(0.9, 1); err != nil {
		t.Fatalf("ExpertRingEndTurn: %v", err)
	}
	warm.Close()

	s := expertPinSession(m, perWeight*6, 1, usage)
	s.ExpertRingEvict = ExpertRingEvictValueAware
	defer s.Close()
	window := []int{0}
	for i := 0; i < 4; i++ {
		window = append(window, 2, 3, 4, 5, 6)
	}
	driveExpertWindow(s, m, window)

	if got := s.ExpertRing().PinnedCount; got != 1 {
		t.Fatalf("PinnedCount=%d, want the warm-started pin", got)
	}
	if !s.expertRing.isExpertPinned(0, 0) {
		t.Fatal("the warm start did not pin expert 0; the rest of this witness proves nothing")
	}
	for _, proj := range []string{"gate_proj.weight", "up_proj.weight", "down_proj.weight"} {
		key := "q4k:" + expertName(0, 0, proj)
		if !s.expertRing.isResident(key) {
			t.Fatalf("pinned expert 0's %s was evicted by the value-aware ranking", proj)
		}
	}
	if s.ExpertRing().PeakBytes > s.ExpertRing().BudgetBytes {
		t.Fatal("pinning under the value-aware policy breached the byte bound")
	}
}

func TestExpertRingValueAwareLeavesRefusalUntouched(t *testing.T) {
	const H, E = 256, 8
	m := expertRingTestModel(t, H, E)
	perWeight := expertRingWeightBytes(t, m)

	s := expertPolicySession(m, perWeight*3, ExpertRingEvictValueAware) // one whole expert
	defer s.Close()
	driveExpertWindow(s, m, []int{0, 0})
	before := s.ExpertRing()
	if before.ResidentCount != 3 {
		t.Fatalf("resident count %d, want expert 0's three projections", before.ResidentCount)
	}

	r := s.expertRing
	_, ok := r.stage("q4k:oversized", func() compute.Tensor {
		return compute.NewF32(compute.Default(), []int{1, 1}, []float32{1})
	}, compute.F32, r.budget()*4, false)
	if ok {
		t.Fatal("a weight larger than the whole budget was admitted")
	}
	after := s.ExpertRing()
	if after.ResidentCount != before.ResidentCount || after.ResidentBytes != before.ResidentBytes {
		t.Fatalf("a refused stage moved the resident set: %d/%d -> %d/%d",
			before.ResidentCount, before.ResidentBytes, after.ResidentCount, after.ResidentBytes)
	}
	if after.Evictions != before.Evictions {
		t.Fatalf("a refused stage evicted %d weights", after.Evictions-before.Evictions)
	}
}

func TestExpertRingPolicySwapPreservesResidencyAndStartsTraceEpoch(t *testing.T) {
	const H, E = 256, 8
	m := expertRingTestModel(t, H, E)
	perWeight := expertRingWeightBytes(t, m)
	s := expertPolicySession(m, perWeight*6, ExpertRingEvictLRU)
	defer s.Close()
	driveExpertWindow(s, m, []int{0, 1, 0})

	before := s.ExpertRing()
	beforeTrace := s.ExpertRingTrace()
	if before.Policy != ExpertRingEvictLRU || before.PolicyGeneration != 1 || len(beforeTrace.Events) == 0 {
		t.Fatalf("initial epoch stats=%+v trace=%+v, want LRU generation 1 with evidence", before, beforeTrace)
	}
	resident := make(map[string]any, len(s.expertRing.resident))
	for id, tensor := range s.expertRing.resident {
		resident[string(id)] = tensor.Buf()
	}
	pins, budget := s.expertRing.pins, s.expertRing.budget()

	receipt, err := s.SwapExpertRingEvictPolicy(ExpertRingEvictValueAware)
	if err != nil {
		t.Fatalf("SwapExpertRingEvictPolicy: %v", err)
	}
	if !receipt.Changed || receipt.PreviousPolicy != ExpertRingEvictLRU || receipt.Policy != ExpertRingEvictValueAware ||
		receipt.PreviousGeneration != 1 || receipt.PolicyGeneration != 2 {
		t.Fatalf("receipt=%+v, want LRU/1 -> value-aware/2", receipt)
	}
	if receipt.PriorStats != before || len(receipt.PriorTrace.Events) != len(beforeTrace.Events) {
		t.Fatalf("receipt did not seal prior epoch: stats=%+v trace=%+v", receipt.PriorStats, receipt.PriorTrace)
	}
	after := s.ExpertRing()
	afterTrace := s.ExpertRingTrace()
	if after.Policy != ExpertRingEvictValueAware || after.PolicyGeneration != 2 || len(afterTrace.Events) != 0 ||
		afterTrace.Policy != ExpertRingEvictValueAware || afterTrace.PolicyGeneration != 2 {
		t.Fatalf("new epoch stats=%+v trace=%+v", after, afterTrace)
	}
	if after.ResidentCount != before.ResidentCount || after.ResidentBytes != before.ResidentBytes ||
		after.PageIns != before.PageIns || after.Hits != before.Hits || after.Evictions != before.Evictions ||
		s.expertRing.pins != pins || s.expertRing.budget() != budget {
		t.Fatalf("swap changed durable/cumulative ring state: before=%+v after=%+v", before, after)
	}
	for id, tensor := range s.expertRing.resident {
		if resident[string(id)] != tensor.Buf() {
			t.Fatalf("resident %s handle changed across swap", id)
		}
	}
	if s.expertRing.heat != nil || s.expertRing.lastUse != nil || s.expertRing.clock != 0 || s.expertRing.accesses != 0 {
		t.Fatalf("policy-local state survived swap: heat=%v lastUse=%v clock=%d accesses=%d",
			s.expertRing.heat, s.expertRing.lastUse, s.expertRing.clock, s.expertRing.accesses)
	}

	driveExpertWindow(s, m, []int{0})
	if got := s.ExpertRingTrace(); got.Policy != ExpertRingEvictValueAware || got.PolicyGeneration != 2 || len(got.Events) == 0 {
		t.Fatalf("post-swap access was not recorded in new epoch: %+v", got)
	}
}

func TestExpertRingPolicySwapRejectsInvalidAndNoopsSamePolicy(t *testing.T) {
	m := expertRingTestModel(t, 256, 4)
	s := expertPolicySession(m, expertRingWeightBytes(t, m)*3, ExpertRingEvictLRU)
	defer s.Close()
	driveExpertWindow(s, m, []int{0, 0})

	beforeStats, beforeTrace := s.ExpertRing(), s.ExpertRingTrace()
	heatLen, lastUseLen, clock, accesses := len(s.expertRing.heat), len(s.expertRing.lastUse), s.expertRing.clock, s.expertRing.accesses
	if _, err := s.SwapExpertRingEvictPolicy(ExpertRingEvictPolicy(99)); err == nil {
		t.Fatal("invalid policy was accepted")
	}
	if got := s.ExpertRing(); got != beforeStats {
		t.Fatalf("invalid policy changed stats: before=%+v after=%+v", beforeStats, got)
	}
	receipt, err := s.SwapExpertRingEvictPolicy(ExpertRingEvictLRU)
	if err != nil || receipt.Changed {
		t.Fatalf("same-policy swap receipt=%+v err=%v", receipt, err)
	}
	if got := s.ExpertRing(); got != beforeStats || len(s.ExpertRingTrace().Events) != len(beforeTrace.Events) ||
		len(s.expertRing.heat) != heatLen || len(s.expertRing.lastUse) != lastUseLen || s.expertRing.clock != clock || s.expertRing.accesses != accesses {
		t.Fatalf("same-policy request changed epoch or policy-local state")
	}
}

func expertBatchAwareSession(m *Model, ringBytes int64, policy BatchAwareExpertCachePolicy, batch int) *Session {
	s := expertPolicySession(m, ringBytes, ExpertRingEvictLRU)
	s.ExpertRingBatchAware = policy
	s.ExpertAdmittedBatch = batch
	return s
}

func TestBatchAwareHotSetBudgetScalesWithAdmittedBatch(t *testing.T) {
	const base = int64(1 << 20)
	off := BatchAwareExpertCachePolicy{}
	for _, batch := range []int{-1, 0, 1, 16} {
		if got := BatchAwareHotSetBytes(base, batch, off); got != base {
			t.Fatalf("disabled policy at batch %d returned %d, want base %d", batch, got, base)
		}
	}
	on := BatchAwareExpertCachePolicy{Enabled: true, PerStreamGain: 0.25, MaxScale: 3}
	for _, batch := range []int{-1, 0, 1} {
		if got := BatchAwareHotSetBytes(base, batch, on); got != base {
			t.Fatalf("enabled policy at batch %d returned %d, want base %d", batch, got, base)
		}
	}
	if got := on.BatchScale(1); got != 1.0 {
		t.Fatalf("BatchScale(1)=%v, want exactly 1.0", got)
	}

	prev := base
	for _, batch := range []int{1, 2, 4, 8, 16} {
		got := BatchAwareHotSetBytes(base, batch, on)
		if batch == 1 {
			if got != base {
				t.Fatalf("batch 1 with an enabled policy returned %d, want base %d", got, base)
			}
		} else if got <= prev {
			t.Fatalf("budget did not grow: batch %d returned %d, not more than %d", batch, got, prev)
		}
		prev = got
	}
	if got := BatchAwareHotSetBytes(base, 100, on); got != base*3 {
		t.Fatalf("MaxScale cap not enforced: batch 100 returned %d, want base*3 = %d", got, base*3)
	}
	if got := on.BatchScale(100); got != 3.0 {
		t.Fatalf("BatchScale(100)=%v, want the MaxScale ceiling 3.0", got)
	}

	huge := BatchAwareExpertCachePolicy{Enabled: true, PerStreamGain: 1e9, MaxScale: 1e18}
	got := BatchAwareHotSetBytes(math.MaxInt64, 16, huge)
	if got <= 0 {
		t.Fatalf("overflow guard returned %d; a scaled budget must saturate high rather than wrap negative", got)
	}
	if got != math.MaxInt64 {
		t.Fatalf("overflow guard returned %d, want saturation at MaxInt64", got)
	}
}

func TestBatchAwarePolicyDefaultOffIsStaticBudget(t *testing.T) {
	const base = int64(1 << 20)
	zero := BatchAwareExpertCachePolicy{}
	for _, batch := range []int{0, 1, 2, 8, 64} {
		if got := BatchAwareHotSetBytes(base, batch, zero); got != base {
			t.Fatalf("zero-value policy at batch %d returned %d, want base %d", batch, got, base)
		}
	}

	const H, E = 256, 8
	m := expertRingTestModel(t, H, E)
	perWeight := expertRingWeightBytes(t, m)
	budget := perWeight * 6
	window := expertJitterWindow(2, 6)

	atOne := expertBatchAwareSession(m, budget, BatchAwareExpertCachePolicy{}, 1)
	defer atOne.Close()
	low := driveExpertWindow(atOne, m, window)

	atEight := expertBatchAwareSession(m, budget, BatchAwareExpertCachePolicy{}, 8)
	defer atEight.Close()
	high := driveExpertWindow(atEight, m, window)

	if low != high {
		t.Fatalf("a DISABLED policy changed the ledger at batch 8 vs batch 1: %+v vs %+v", high, low)
	}
	if low.BudgetBytes != budget {
		t.Fatalf("ring budget moved under a disabled policy: %d, want %d", low.BudgetBytes, budget)
	}
	if atOne.expertRing.budget() != atEight.expertRing.budget() {
		t.Fatalf("ring budget differs across runs: %d vs %d", atOne.expertRing.budget(), atEight.expertRing.budget())
	}
}

func TestBatchAwarePrefetchCoversMoreExpertsAtLargerBatch(t *testing.T) {
	const H, E, K = 256, 8, 4
	m := expertPrefetchModel(t, H, E, K)
	perWeight := expertRingWeightBytes(t, m)
	budget := perWeight * 3 * 2 // room for two of the four activated experts at scale 1

	policy := BatchAwareExpertCachePolicy{Enabled: true, PerStreamGain: DefaultBatchAwarePerStreamGain, MaxScale: 3}

	atOne, _ := expertPrefetchSession(m, budget)
	defer atOne.Close()
	atOne.ExpertRingBatchAware = policy
	atOne.ExpertAdmittedBatch = 1
	moeFFN{}.apply(m, 0, expertRingTestInput(H), sessionQ4KKernel{s: atOne})

	atSixteen, _ := expertPrefetchSession(m, budget)
	defer atSixteen.Close()
	atSixteen.ExpertRingBatchAware = policy
	atSixteen.ExpertAdmittedBatch = 16
	moeFFN{}.apply(m, 0, expertRingTestInput(H), sessionQ4KKernel{s: atSixteen})

	one, sixteen := atOne.ExpertRing(), atSixteen.ExpertRing()
	t.Logf("covered: batch1=%d batch16=%d (budget=%d)", one.ActivatedCovered, sixteen.ActivatedCovered, budget)

	if one.ActivatedCovered >= sixteen.ActivatedCovered {
		t.Fatalf("batch 16 covered %d experts, not more than batch 1's %d; the batch-aware ceiling bought no prefix",
			sixteen.ActivatedCovered, one.ActivatedCovered)
	}
	if one.ActivatedExperts != K || sixteen.ActivatedExperts != K {
		t.Fatalf("coverage meter counted %d/%d experts, want the whole top-%d in both runs", one.ActivatedExperts, sixteen.ActivatedExperts, K)
	}
	if one.BudgetBytes != budget || sixteen.BudgetBytes != budget {
		t.Fatalf("the policy resized the ring: budget %d/%d, want %d", one.BudgetBytes, sixteen.BudgetBytes, budget)
	}
	if sixteen.ActivatedCovered > K {
		t.Fatalf("batch 16 covered %d experts, more than the %d the router activated", sixteen.ActivatedCovered, K)
	}
}

func TestBatchAwareReceiptRecordsHitRateChange(t *testing.T) {
	const H, E = 256, 8
	m := expertRingTestModel(t, H, E)
	perWeight := expertRingWeightBytes(t, m)
	budget := perWeight * 6
	window := expertJitterWindow(2, 6)

	off := expertBatchAwareSession(m, budget, BatchAwareExpertCachePolicy{}, 8)
	defer off.Close()
	driveExpertWindow(off, m, window)
	if got := off.BatchAwareReceipt(); got != (BatchAwarePolicyReceipt{}) {
		t.Fatalf("receipt for a disabled policy = %+v, want the zero value", got)
	}

	const batch = 8
	policy := BatchAwareExpertCachePolicy{Enabled: true, PerStreamGain: DefaultBatchAwarePerStreamGain, MaxScale: 4}
	on := expertBatchAwareSession(m, budget, policy, batch)
	defer on.Close()
	driveExpertWindow(on, m, window)

	st := on.ExpertRing()
	r := on.BatchAwareReceipt()
	t.Logf("receipt: scale=%.3f base=%d effective=%d hits=%d pageIns=%d", r.Scale, r.BaseBudgetBytes, r.EffectiveBudgetBytes, st.Hits, st.PageIns)

	if !r.Enabled {
		t.Fatal("receipt from an enabled policy reports Enabled=false")
	}
	if r.Batch != batch {
		t.Fatalf("receipt Batch=%d, want the admitted %d", r.Batch, batch)
	}
	if r.Scale <= 1 {
		t.Fatalf("receipt Scale=%v, want > 1 at batch %d", r.Scale, batch)
	}
	if r.EffectiveBudgetBytes <= r.BaseBudgetBytes {
		t.Fatalf("receipt effective %d not above base %d; the rule recorded no projection", r.EffectiveBudgetBytes, r.BaseBudgetBytes)
	}
	if r.BaseBudgetBytes != st.BudgetBytes {
		t.Fatalf("receipt base %d, want the ring budget %d", r.BaseBudgetBytes, st.BudgetBytes)
	}
	wantEffective := BatchAwareHotSetBytes(st.BudgetBytes, batch, policy)
	if r.EffectiveBudgetBytes != wantEffective {
		t.Fatalf("receipt effective %d, want BatchAwareHotSetBytes(budget, %d, policy) = %d", r.EffectiveBudgetBytes, batch, wantEffective)
	}

	var wantRate float64
	if den := st.Hits + st.PageIns; den > 0 {
		wantRate = float64(st.Hits) / float64(den)
	}
	if r.HitRateBase != wantRate {
		t.Fatalf("HitRateBase=%v, want the ring's own Hits/(Hits+PageIns)=%v (%d/%d)", r.HitRateBase, wantRate, st.Hits, st.Hits+st.PageIns)
	}
	if r.HitRateBatch != wantRate {
		t.Fatalf("HitRateBatch=%v, want the ring's own measured rate %v", r.HitRateBatch, wantRate)
	}
	if r.HitRateDelta != r.HitRateBatch-r.HitRateBase {
		t.Fatalf("HitRateDelta=%v, want HitRateBatch-HitRateBase=%v", r.HitRateDelta, r.HitRateBatch-r.HitRateBase)
	}
	for name, v := range map[string]float64{"scale": r.Scale, "base": r.HitRateBase, "batch": r.HitRateBatch, "delta": r.HitRateDelta} {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("%s is not finite: %v", name, v)
		}
	}
}
