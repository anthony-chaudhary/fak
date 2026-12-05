package gateway

import (
	"math"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func compactCell(t *testing.T, fires int, bails map[string]int) *gatewayMetrics {
	t.Helper()
	m := newGatewayMetrics(time.Now())
	for i := 0; i < fires; i++ {
		m.observeCompaction(agent.CompactOutcome{Reason: agent.CompactReasonNone, Dropped: 3, ShedTokens: 400}, false)
	}
	for reason, n := range bails {
		for i := 0; i < n; i++ {
			m.observeCompaction(agent.CompactOutcome{Reason: reason}, false)
		}
	}
	return m
}

func rawBailRate(m *gatewayMetrics) float64 {
	snap := m.compactionSnapshotData()
	fired, bailed := snap.attempts["fired"], snap.attempts["bailed"]
	if fired+bailed == 0 {
		return 0
	}
	return float64(bailed) / float64(fired+bailed)
}

func candidateBailRateOf(m *gatewayMetrics) float64 {
	snap := m.compactionSnapshotData()
	_, candidateBails := compactBailPartition(snap.bailReasons)
	return compactCandidateBailRate(snap.attempts["fired"], candidateBails)
}

func round4(v float64) float64 { return math.Round(v*1e4) / 1e4 }

func TestCandidateBailRateSeparatesHealthyFromBrokenWhereRawRateCannot(t *testing.T) {
	nonCandidateFlood := map[string]int{
		agent.CompactReasonTooFewMsgs:   600,
		agent.CompactReasonNonJSON:      150,
		agent.CompactReasonNoMsgsKey:    100,
		agent.CompactReasonDecodeFailed: 50,
	}
	floodTotal := 0
	for _, n := range nonCandidateFlood {
		floodTotal += n
	}
	if floodTotal != 900 {
		t.Fatalf("flood = %d, want 900 — the fixture's arithmetic must be exact", floodTotal)
	}

	healthyBails := map[string]int{}
	for r, n := range nonCandidateFlood {
		healthyBails[r] = n
	}
	healthy := compactCell(t, 50, healthyBails)

	brokenBails := map[string]int{
		agent.CompactReasonPrefixMismatch: 30,
		agent.CompactReasonSpliceFailed:   12,
		agent.CompactReasonRedecodeFail:   7,
	}
	for r, n := range nonCandidateFlood {
		brokenBails[r] = n
	}
	broken := compactCell(t, 1, brokenBails)

	rawHealthy, rawBroken := round4(rawBailRate(healthy)), round4(rawBailRate(broken))
	if rawHealthy != 0.9474 || rawBroken != 0.9989 {
		t.Fatalf("raw bail rate = healthy %.4f / broken %.4f, want 0.9474 / 0.9989 — the fixture no longer reproduces the reported defect", rawHealthy, rawBroken)
	}
	for _, threshold := range []float64{0.5, 0.75, 0.9, 0.9474} {
		if !(rawHealthy >= threshold && rawBroken >= threshold) {
			t.Fatalf("raw rate at threshold %.4f: healthy %.4f / broken %.4f — the defect claim requires BOTH to alert", threshold, rawHealthy, rawBroken)
		}
	}
	if gap := rawBroken - rawHealthy; gap >= 0.06 {
		t.Fatalf("raw-rate gap = %.4f, want < 0.06 — a healthy and a broken compactor must be indistinguishable for this fixture to reproduce #5443", gap)
	}

	newHealthy, newBroken := round4(candidateBailRateOf(healthy)), round4(candidateBailRateOf(broken))
	if newHealthy != 0.0000 || newBroken != 0.9800 {
		t.Fatalf("candidate bail rate = healthy %.4f / broken %.4f, want 0.0000 / 0.9800", newHealthy, newBroken)
	}
	const alertAt = 0.9
	if newHealthy >= alertAt || newBroken < alertAt {
		t.Fatalf("candidate rate does not separate at the %.2f threshold: healthy %.4f / broken %.4f", alertAt, newHealthy, newBroken)
	}

	for _, c := range []struct {
		name       string
		m          *gatewayMetrics
		wantFired  uint64
		wantBailed uint64
		wantNonCan uint64
	}{
		{"healthy", healthy, 50, 900, 900},
		{"broken", broken, 1, 949, 900},
	} {
		snap := c.m.compactionSnapshotData()
		if snap.attempts["fired"] != c.wantFired || snap.attempts["bailed"] != c.wantBailed {
			t.Errorf("%s attempts = fired %d / bailed %d, want %d / %d — attempts{} keeps its existing meaning for gauge continuity",
				c.name, snap.attempts["fired"], snap.attempts["bailed"], c.wantFired, c.wantBailed)
		}
		nonCandidate, candidate := compactBailPartition(snap.bailReasons)
		if nonCandidate != c.wantNonCan {
			t.Errorf("%s non-candidate bails = %d, want %d", c.name, nonCandidate, c.wantNonCan)
		}
		if nonCandidate+candidate != snap.attempts["bailed"] {
			t.Errorf("%s partition = %d + %d, want it to sum to bailed %d — no bail may be dropped by the split",
				c.name, nonCandidate, candidate, snap.attempts["bailed"])
		}
	}
}

func TestCandidateBailRateFailsOpenOnUnregisteredReason(t *testing.T) {
	m := compactCell(t, 1, map[string]int{
		agent.CompactReasonTooFewMsgs: 98, // never a candidate
		"reason_from_the_future":      1,  // unregistered
	})
	nonCandidate, candidate := compactBailPartition(m.compactionSnapshotData().bailReasons)
	if nonCandidate != 98 || candidate != 1 {
		t.Fatalf("partition = %d non-candidate / %d candidate, want 98 / 1 (the unregistered reason must land on the candidate side)", nonCandidate, candidate)
	}
	if got := round4(candidateBailRateOf(m)); got != 0.5 {
		t.Fatalf("candidate bail rate = %.4f, want 0.5000 — the unknown reason must raise the rate, never lower it", got)
	}
}

func TestCompactionBailRateSeriesRendered(t *testing.T) {
	m := compactCell(t, 1, map[string]int{
		agent.CompactReasonTooFewMsgs:     900,
		agent.CompactReasonPrefixMismatch: 49,
	})

	var b strings.Builder
	m.writeCompactionMetrics(&b)
	out := b.String()

	for _, want := range []string{
		`fak_gateway_compaction_attempts_total{outcome="fired"} 1`,
		`fak_gateway_compaction_attempts_total{outcome="bailed"} 949`,
		`fak_gateway_compaction_bail_reason_total{reason="too_few_msgs"} 900`,
		`fak_gateway_compaction_bail_reason_total{reason="prefix_mismatch"} 49`,
		"fak_gateway_compaction_non_candidate_bails_total 900",
		"fak_gateway_compaction_candidate_bail_rate 0.98",
		"# TYPE fak_gateway_compaction_candidate_bail_rate gauge",
		"# TYPE fak_gateway_compaction_non_candidate_bails_total counter",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("/metrics missing %q\n--- got ---\n%s", want, out)
		}
	}
}

func TestCompactionBailHelpEnumeratesEveryEmittedReason(t *testing.T) {
	m := newGatewayMetrics(time.Now())
	var b strings.Builder
	m.writeCompactionMetrics(&b)

	help := ""
	for _, line := range strings.Split(b.String(), "\n") {
		if strings.HasPrefix(line, "# HELP fak_gateway_compaction_bail_reason_total ") {
			help = line
			break
		}
	}
	if help == "" {
		t.Fatalf("no HELP line for fak_gateway_compaction_bail_reason_total\n--- got ---\n%s", b.String())
	}

	reasons := agent.CompactBailReasons()
	if len(reasons) < 13 {
		t.Fatalf("agent.CompactBailReasons() = %v (%d) — the compaction path emitted 13 bail reasons at the time of #5441; a shrunk vocabulary needs re-checking, not a relaxed test", reasons, len(reasons))
	}
	for _, r := range reasons {
		if !strings.Contains(help, r) {
			t.Errorf("HELP omits emitted bail reason %q — a closed-set claim that drops a label is what #5441 reports\n--- HELP ---\n%s", r, help)
		}
	}
	for _, r := range []string{
		agent.CompactReasonDecodeFailed,
		agent.CompactReasonCachedSpan,
		agent.CompactReasonMalformedBody,
		agent.CompactReasonBurstUnprofitable,
	} {
		if !strings.Contains(help, r) {
			t.Errorf("HELP omits %q — one of the four members the hand-typed closed set dropped", r)
		}
	}
	if strings.Contains(help[len("# HELP "):], "\n") {
		t.Errorf("HELP line contains a newline")
	}
	if !strings.Contains(help, strings.Join(reasons, "|")) {
		t.Errorf("HELP does not carry the vocabulary as a pipe-joined list; it must be derived from agent.CompactBailReasons(), not re-typed\n--- HELP ---\n%s", help)
	}
}
