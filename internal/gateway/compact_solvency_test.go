package gateway

import (
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestTurnLineSplitsPastBudgetNonFire(t *testing.T) {
	const budget = 96000
	for _, tc := range []struct {
		name                 string
		prompt, read, create int
		compacted            bool
		wantField            string
		wantAbsent           string
	}{
		{"under the line, did not fire — benign", 20000, 30000, 0, false, "compact=none ", "none-past-budget"},
		{"past the line, did not fire — the alarm", 20000, 120000, 0, false, "compact=none-past-budget ", ""},
		{"past the line and fired — still just fired", 20000, 120000, 0, true, "compact=fired ", "none-past-budget"},
		{"exactly at the line counts as past", 96000, 0, 0, false, "compact=none-past-budget ", ""},
	} {
		line := formatTurnDebugStatsWithBudget("t1", "wire", false, "end_turn",
			tc.prompt, 100, tc.read, tc.create, tc.compacted, budget, ResetDecision{}, false)
		if !strings.Contains(line, tc.wantField) {
			t.Fatalf("%s: line missing %q\n  got: %s", tc.name, tc.wantField, line)
		}
		if tc.wantAbsent != "" && strings.Contains(line, tc.wantAbsent) {
			t.Fatalf("%s: line must not contain %q\n  got: %s", tc.name, tc.wantAbsent, line)
		}
	}

	off := formatTurnDebugStatsWithBudget("t1", "wire", false, "end_turn", 200000, 100, 0, 0, false, 0, ResetDecision{}, false)
	if strings.Contains(off, "none-past-budget") {
		t.Fatalf("budget 0 (lever off) must render a plain compact=none, got: %s", off)
	}
}

func TestSolvencyForcedFiresCountedApart(t *testing.T) {
	m := newGatewayMetrics(time.Now())
	m.observeCompaction(agent.CompactOutcome{Reason: agent.CompactReasonNone, Dropped: 3, ShedTokens: 700}, false)
	m.observeCompaction(agent.CompactOutcome{Reason: agent.CompactReasonNone, Dropped: 5, ShedTokens: 1100, SolvencyForced: true}, false)
	m.observeCompaction(agent.CompactOutcome{Reason: agent.CompactReasonBurstUnprofitable}, false)

	s := m.adjudicationSummary()
	if s.CompactionFired != 2 {
		t.Fatalf("a forced fire is still a fire: CompactionFired = %d, want 2", s.CompactionFired)
	}
	if s.CompactionSolvencyForced != 1 {
		t.Fatalf("CompactionSolvencyForced = %d, want 1", s.CompactionSolvencyForced)
	}
	if s.CompactionShedTokens != 1800 || s.CompactionDroppedTurns != 8 {
		t.Fatalf("forced fires must contribute their real work: shed=%d dropped=%d, want 1800/8",
			s.CompactionShedTokens, s.CompactionDroppedTurns)
	}
	if s.CompactionBailed != 1 {
		t.Fatalf("CompactionBailed = %d, want 1", s.CompactionBailed)
	}
}

func TestSolvencyFloorReachesTheCompactor(t *testing.T) {
	s := newTestServerWithConfig(t, Config{
		EngineID: "test", Model: "test-model",
		CompactHistoryBudget:       10000,
		CompactAnchorHead:          true,
		CompactSolvencyFloorTokens: 143000,
	})
	if s.compactSolvencyFloorTokens != 143000 {
		t.Fatalf("Config.CompactSolvencyFloorTokens did not reach the server: got %d, want 143000",
			s.compactSolvencyFloorTokens)
	}
	plain := newTestServerWithConfig(t, Config{EngineID: "test", Model: "test-model", CompactHistoryBudget: 10000})
	if plain.compactSolvencyFloorTokens != 0 {
		t.Fatalf("the solvency floor must default to disarmed, got %d", plain.compactSolvencyFloorTokens)
	}
}
