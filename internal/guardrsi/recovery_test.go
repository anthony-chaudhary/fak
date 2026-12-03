package guardrsi

import (
	"strings"
	"testing"
)

// row builds one journal row for the recovery fold: a DECIDE row with an
// explicit verdict, an identity (tool + digest), and a refusal reason.
func row(tool, digest, verdict, reason string) map[string]any {
	return map[string]any{"kind": "DECIDE", "tool": tool, "args_digest": digest, "verdict": verdict, "reason": reason}
}

func TestRecoveryClearedAfterExactRetry(t *testing.T) {
	p := writeJournal(t, []map[string]any{
		row("Bash", "d1", "DENY", "LANE_DRAINED"),
		row("Bash", "d1", "DENY", "LANE_DRAINED"),
		row("Bash", "d1", "ALLOW", "NONE"),
	})
	rep := FoldRecovery([]string{p})
	if rep.RefusedCalls != 1 || len(rep.ByReason) != 1 {
		t.Fatalf("report = %+v", rep)
	}
	r := rep.ByReason[0]
	if r.Reason != "LANE_DRAINED" || r.Cleared != 1 || r.Looped != 0 || r.NoRetry != 0 || r.WastedRows != 1 {
		t.Fatalf("reason = %+v, want cleared=1 with 1 wasted re-deny", r)
	}
	if got := r.ClearRate(); got != 1 {
		t.Fatalf("clear rate = %v, want 1", got)
	}
}

func TestRecoveryLoopedNeverClears(t *testing.T) {
	p := writeJournal(t, []map[string]any{
		row("Bash", "d1", "DENY", "POLICY_BLOCK"),
		row("Bash", "d1", "DENY", "POLICY_BLOCK"),
		row("Bash", "d1", "DENY", "POLICY_BLOCK"),
	})
	r := FoldRecovery([]string{p}).ByReason[0]
	if r.Looped != 1 || r.Cleared != 0 || r.WastedRows != 2 {
		t.Fatalf("reason = %+v, want looped=1 wasted=2", r)
	}
}

func TestRecoveryNoExactRetryStaysUndecided(t *testing.T) {
	p := writeJournal(t, []map[string]any{
		row("Edit", "d1", "DENY", "OUT_OF_TREE_WRITE"),
		// A different digest on the same tool is a repaired call — a NEW identity,
		// never a clear of the refused one.
		row("Edit", "d2", "ALLOW", "NONE"),
	})
	r := FoldRecovery([]string{p}).ByReason[0]
	if r.NoRetry != 1 || r.Cleared != 0 || r.Looped != 0 || r.WastedRows != 0 {
		t.Fatalf("reason = %+v, want no_retry=1 (changed args never correlates)", r)
	}
}

func TestRecoveryDenyAfterClearOpensNewEpisode(t *testing.T) {
	p := writeJournal(t, []map[string]any{
		row("Bash", "d1", "DENY", "LEASE_HELD"),
		row("Bash", "d1", "ALLOW", "NONE"),
		row("Bash", "d1", "DENY", "LEASE_HELD"),
	})
	r := FoldRecovery([]string{p}).ByReason[0]
	if r.RefusedCalls != 2 || r.Cleared != 1 || r.NoRetry != 1 {
		t.Fatalf("reason = %+v, want one cleared episode and one fresh unretried refusal", r)
	}
}

func TestRecoveryNeverCorrelatesAcrossJournals(t *testing.T) {
	deny := writeJournal(t, []map[string]any{row("Bash", "d1", "DENY", "POLICY_BLOCK")})
	allow := writeJournal(t, []map[string]any{row("Bash", "d1", "ALLOW", "NONE")})
	r := FoldRecovery([]string{deny, allow}).ByReason[0]
	if r.Cleared != 0 || r.NoRetry != 1 {
		t.Fatalf("reason = %+v, want no cross-journal clear (journals are per-session)", r)
	}
}

func TestRecoveryWorstFirstByWastedRows(t *testing.T) {
	p := writeJournal(t, []map[string]any{
		row("Bash", "a", "DENY", "SMALL"),
		row("Bash", "b", "DENY", "BIG"),
		row("Bash", "b", "DENY", "BIG"),
		row("Bash", "b", "DENY", "BIG"),
	})
	rep := FoldRecovery([]string{p})
	if rep.ByReason[0].Reason != "BIG" || rep.ByReason[1].Reason != "SMALL" {
		t.Fatalf("order = %+v, want BIG (2 wasted rows) first", rep.ByReason)
	}
}

func TestRecoveryKindFallbackAndTransformClears(t *testing.T) {
	p := writeJournal(t, []map[string]any{
		// Older rows carry no verdict — the kind fallback decides, exactly as FoldRows.
		{"kind": "RESULT_DENY", "tool": "Bash", "args_digest": "d1", "reason": "POLICY_BLOCK"},
		{"kind": "DECIDE", "tool": "Bash", "args_digest": "d1", "verdict": "TRANSFORM", "reason": "NONE"},
	})
	r := FoldRecovery([]string{p}).ByReason[0]
	if r.Cleared != 1 {
		t.Fatalf("reason = %+v, want a TRANSFORM to close the episode as cleared", r)
	}
}

func TestRecoveryUnkeyedRefusalIsCountedNotCorrelated(t *testing.T) {
	p := writeJournal(t, []map[string]any{
		{"kind": "DENY", "tool": "Bash", "verdict": "DENY", "reason": "POLICY_BLOCK"},
	})
	rep := FoldRecovery([]string{p})
	if rep.Unkeyed != 1 || rep.RefusedCalls != 0 || len(rep.ByReason) != 0 {
		t.Fatalf("report = %+v, want 1 unkeyed refusal and no fabricated episode", rep)
	}
	if out := RenderRecovery(rep); !strings.Contains(out, "no args-digest") {
		t.Fatalf("render = %q, want the unkeyed limit surfaced", out)
	}
}

func TestRecoveryBlankReasonIsVisibleBucket(t *testing.T) {
	p := writeJournal(t, []map[string]any{row("Bash", "d1", "DENY", "")})
	r := FoldRecovery([]string{p}).ByReason[0]
	if r.Reason != "(blank)" {
		t.Fatalf("reason = %+v, want the blank token surfaced, not dropped", r)
	}
}

func TestRecoveryRenderStatesTheIdentityLimit(t *testing.T) {
	p := writeJournal(t, []map[string]any{
		row("Bash", "d1", "DENY", "POLICY_BLOCK"),
		row("Bash", "d1", "DENY", "POLICY_BLOCK"),
	})
	out := RenderRecovery(FoldRecovery([]string{p}))
	for _, want := range []string{"POLICY_BLOCK", "worst:", "limit:", "wasted-rows 1"} {
		if !strings.Contains(out, want) {
			t.Fatalf("render = %q, missing %q", out, want)
		}
	}
}

func TestRecoveryEmptyJournalGradesNothing(t *testing.T) {
	rep := FoldRecovery([]string{writeJournal(t, nil)})
	if rep.RefusedCalls != 0 || rep.Rows != 0 {
		t.Fatalf("report = %+v, want zero fold", rep)
	}
	if out := RenderRecovery(rep); !strings.Contains(out, "nothing to grade") {
		t.Fatalf("render = %q, want an honest empty verdict", out)
	}
}

func TestRecoverySurfacesWorstClearRateBelow80(t *testing.T) {
	// Episode 1 clears; Episode 2 loops once (never clears) -> 1/2 = 50% < 80%.
	p := writeJournal(t, []map[string]any{
		row("Bash", "d1", "DENY", "LOW_CLEAR_TOKEN"),
		row("Bash", "d1", "ALLOW", "NONE"),
		row("Bash", "d2", "DENY", "LOW_CLEAR_TOKEN"),
		row("Bash", "d2", "DENY", "LOW_CLEAR_TOKEN"),
	})
	rep := FoldRecovery([]string{p})
	worst, ok := WorstFailingReason(rep)
	if !ok || worst.Reason != "LOW_CLEAR_TOKEN" {
		t.Fatalf("WorstFailingReason = (%+v, %v), want LOW_CLEAR_TOKEN", worst, ok)
	}
	if worst.ClearRate() >= 0.80 {
		t.Fatalf("ClearRate = %v, want < 0.80", worst.ClearRate())
	}
	out := RenderRecovery(rep)
	if !strings.Contains(out, "worst: LOW_CLEAR_TOKEN") {
		t.Fatalf("RenderRecovery missing worst line:\n%s", out)
	}

	// Clean token (5/5 cleared = 100%, 0 wasted rows) must not be flagged failing.
	clean := ReasonRecovery{Reason: "CLEAN_TOKEN", RefusedCalls: 5, Cleared: 5, WastedRows: 0}
	if clean.IsFailing() {
		t.Fatalf("clean token %+v should not be failing", clean)
	}
	if _, ok := WorstFailingReason(RecoveryReport{ByReason: []ReasonRecovery{clean}}); ok {
		t.Fatal("WorstFailingReason should return false when all tokens have ClearRate >= 0.80 and WastedRows == 0")
	}
}

func TestRecoveryRanksTopPriorityRepairTargetsFirst(t *testing.T) {
	var rows []map[string]any
	// HIGH_WASTE_HIGH_CLEAR: 12 wasted rows, but 3/4 = 75% ClearRate (>= 0.25) -> NOT top-priority
	for i := 0; i < 3; i++ {
		d := string(rune('a' + i))
		rows = append(rows, row("Bash", d, "DENY", "HIGH_WASTE_HIGH_CLEAR"), row("Bash", d, "ALLOW", "NONE"))
	}
	rows = append(rows, row("Bash", "loop-hi", "DENY", "HIGH_WASTE_HIGH_CLEAR"))
	for i := 0; i < 12; i++ {
		rows = append(rows, row("Bash", "loop-hi", "DENY", "HIGH_WASTE_HIGH_CLEAR"))
	}

	// TOP_PRIORITY_TOKEN: 10 wasted rows, 0/1 = 0% ClearRate (< 0.25) -> top-priority
	rows = append(rows, row("Bash", "loop-top", "DENY", "TOP_PRIORITY_TOKEN"))
	for i := 0; i < 10; i++ {
		rows = append(rows, row("Bash", "loop-top", "DENY", "TOP_PRIORITY_TOKEN"))
	}

	p := writeJournal(t, rows)
	rep := FoldRecovery([]string{p})
	if len(rep.ByReason) != 2 {
		t.Fatalf("got %d reasons, want 2", len(rep.ByReason))
	}
	if rep.ByReason[0].Reason != "TOP_PRIORITY_TOKEN" {
		t.Fatalf("ByReason[0] = %+v, want TOP_PRIORITY_TOKEN ranked first", rep.ByReason[0])
	}
	if !rep.ByReason[0].IsTopPriorityRepairTarget() {
		t.Fatalf("expected TOP_PRIORITY_TOKEN to satisfy IsTopPriorityRepairTarget")
	}
	if rep.ByReason[1].IsTopPriorityRepairTarget() {
		t.Fatalf("expected HIGH_WASTE_HIGH_CLEAR not to satisfy IsTopPriorityRepairTarget")
	}
	targets := TopPriorityRepairTargets(rep)
	if len(targets) != 1 || targets[0].Reason != "TOP_PRIORITY_TOKEN" {
		t.Fatalf("TopPriorityRepairTargets = %+v, want [TOP_PRIORITY_TOKEN]", targets)
	}
}
