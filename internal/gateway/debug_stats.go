package gateway

import (
	"errors"
	"fmt"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/guardrsi"
	"github.com/anthony-chaudhary/fak/internal/vcachegov"
)

type turnSafetyDelta struct {
	blocked           int
	repaired          int
	quarantined       int
	topReason         string
	livelock          guardrsi.LivelockEnvelope
	placementUnlocked bool
}

func (d turnSafetyDelta) any() bool {
	return d.blocked > 0 || d.repaired > 0 || d.quarantined > 0 || d.livelock.Event != ""
}

func foldTurnSafety(adjs []ToolAdjudication, results []ResultAdmission) turnSafetyDelta {
	var d turnSafetyDelta
	for _, a := range adjs {
		if a.Livelock != nil && d.livelock.Event == "" {
			d.livelock = *a.Livelock
		}
		switch {
		case !a.Admitted:
			d.blocked++
			if d.topReason == "" && a.Verdict.Reason != "" {
				d.topReason = a.Verdict.Reason
			}
		case a.Verdict.Kind == "TRANSFORM":
			d.repaired++
		}
	}
	for _, r := range results {
		if r.Verdict.Kind == "QUARANTINE" {
			d.quarantined++
			if d.topReason == "" && r.Verdict.Reason != "" {
				d.topReason = r.Verdict.Reason
			}
			if r.Livelock != nil && d.livelock.Event == "" {
				d.livelock = *r.Livelock
			}
		}
	}
	return d
}

func (s *Server) recordTurnSafety(trace string, adjs []ToolAdjudication, results []ResultAdmission) {
	if s == nil || trace == "" {
		return
	}
	d := foldTurnSafety(adjs, results)
	if !d.any() {
		return
	}
	s.turnSafetyMu.Lock()
	if s.turnSafety == nil {
		s.turnSafety = map[string]turnSafetyDelta{}
	}
	if len(s.turnSafety) >= maxResetHealthSessions {
		for k := range s.turnSafety {
			delete(s.turnSafety, k)
			break
		}
	}
	s.turnSafety[trace] = d
	s.turnSafetyMu.Unlock()
}

func (s *Server) takeTurnSafety(trace string) turnSafetyDelta {
	if s == nil || trace == "" {
		return turnSafetyDelta{}
	}
	s.turnSafetyMu.Lock()
	d := s.turnSafety[trace]
	delete(s.turnSafety, trace)
	s.turnSafetyMu.Unlock()
	return d
}

func (s *Server) recordPlacement(trace string) {
	if s == nil || trace == "" {
		return
	}
	s.placementMu.Lock()
	if s.placementFired == nil {
		s.placementFired = map[string]bool{}
	}
	if len(s.placementFired) >= maxResetHealthSessions {
		for k := range s.placementFired {
			delete(s.placementFired, k)
			break
		}
	}
	s.placementFired[trace] = true
	s.placementMu.Unlock()
}

func (s *Server) takePlacement(trace string) bool {
	if s == nil || trace == "" {
		return false
	}
	s.placementMu.Lock()
	fired := s.placementFired[trace]
	delete(s.placementFired, trace)
	s.placementMu.Unlock()
	return fired
}

func (s *Server) peekResetHealth(trace string) (ResetDecision, bool) {
	if s == nil || trace == "" {
		return ResetDecision{}, false
	}
	s.resetHealthMu.Lock()
	h := s.resetHealth[trace] // direct read: peeking must NOT create a record
	if h == nil {
		s.resetHealthMu.Unlock()
		return ResetDecision{}, false
	}
	st := h.state()
	s.resetHealthMu.Unlock()
	return DefaultResetPolicy().ResetScore(st), true
}

func (s *Server) renderTurnDebugStats(trace, wire string, stream bool, finish string, prompt, completion, cacheRead, cacheCreate int, compacted bool) {
	if s == nil || s.debugStatsf == nil {
		return
	}
	d, have := s.peekResetHealth(trace)
	safety := s.takeTurnSafety(trace)
	safety.placementUnlocked = s.takePlacement(trace)
	sum := s.metrics.harnessCoherenceSummary()
	expense, haveExpense := s.peekCtxExpense(trace)
	proof := vcacheProofFromCounters(uint64(maxNonNeg(prompt)), uint64(maxNonNeg(cacheRead)), uint64(maxNonNeg(cacheCreate)))
	cacheStats := s.observeTurnCache(proof.SavedPct, proof.SavedTokenEquiv)
	line := formatTurnDebugStatsWithBudgetAndCache(trace, wire, stream, finish, prompt, completion, cacheRead, cacheCreate, compacted, s.compactHistoryBudget, d, have, cacheStats, safety)
	past := compactionBudgetPast(prompt, completion, cacheRead, cacheCreate, s.compactHistoryBudget)
	escalation := s.observePastCompact(trace, past, compacted)
	s.debugStatsf("%s", line+formatPastCompactEscalation(escalation)+formatHarnessCoherenceField(sum.HarnessRewrites, sum.QuarantineAtRisk)+formatExpenseField(expense, haveExpense))
}

// fak-sealed (quarantined) span coincided with the rewrite, so the poisoned span may have survived
func formatHarnessCoherenceField(rewrites, atRisk uint64) string {
	if rewrites == 0 && atRisk == 0 {
		return ""
	}
	return fmt.Sprintf(" harness_rewrite=%d quarantine_at_risk=%d", rewrites, atRisk)
}

func (s *Server) renderTurnDebugError(trace, wire string, err error, elapsed time.Duration) {
	if s == nil || s.debugStatsf == nil {
		return
	}
	s.debugStatsf("%s", formatTurnDebugError(trace, wire, debugErrorReason(err), elapsed)+debugErrorDetail(err))
}

func debugErrorDetail(err error) string {
	if err == nil {
		return ""
	}
	var b strings.Builder
	var se *agent.UpstreamStatusError
	if errors.As(err, &se) && se.LimitReason != "" {
		fmt.Fprintf(&b, " kind=%s", debugField(se.LimitReason))
	}
	var ri *agent.RetryInterruptedError
	if errors.As(err, &ri) {
		fmt.Fprintf(&b, " announced_wait=%s client_gone=%t", ri.AnnouncedWait.Round(time.Second), ri.ClientGone())
	}
	var rc *agent.RetryCeilingError
	if errors.As(err, &rc) {
		fmt.Fprintf(&b, " announced_wait=%s ceiling=%s relayed=true", rc.Wait.Round(time.Second), rc.Ceiling.Round(time.Second))
	}
	return b.String()
}

func debugErrorReason(err error) string {
	switch upstreamErrorKind(err) {
	case "stalled":
		return "stalled"
	case "unreachable":
		return "unreachable"
	case "idle_reset":
		return "idle_reset"
	case "rate_limited":
		return "rate_limited"
	case "auth":
		return "auth"
	case "forbidden":
		return "forbidden"
	case "status_4xx", "status_5xx":
		return "status"
	case "oom":
		return "oom"
	default:
		return "error"
	}
}

func formatTurnDebugError(trace, wire, reason string, elapsed time.Duration) string {
	if reason == "" {
		reason = "error"
	}
	return fmt.Sprintf("fak-turn trace=%s FAILED reason=%s wire=%s after=%ds",
		debugField(trace), debugField(reason), debugField(wire), int(elapsed.Round(time.Second).Seconds()))
}

type turnCacheSample struct{ pct, tok float64 }
type turnCacheHistory struct{ samples []turnCacheSample }
type turnCacheSummary struct {
	Count                                            int
	CurrentPct, CurrentTok, PreviousPct, PreviousTok float64
	AveragePct, AverageTok, MedianPct, MedianTok     float64
	HighestPct, HighestTok, LowestPct, LowestTok     float64
}

func (s *Server) observeTurnCache(pct, tok float64) turnCacheSummary {
	s.turnCacheStatsMu.Lock()
	defer s.turnCacheStatsMu.Unlock()
	s.turnCacheStats.samples = append(s.turnCacheStats.samples, turnCacheSample{pct: pct, tok: tok})
	return summarizeTurnCache(s.turnCacheStats.samples)
}

func summarizeTurnCache(samples []turnCacheSample) turnCacheSummary {
	if len(samples) == 0 {
		return turnCacheSummary{}
	}
	out := turnCacheSummary{Count: len(samples), CurrentPct: samples[len(samples)-1].pct, CurrentTok: samples[len(samples)-1].tok}
	if len(samples) > 1 {
		out.PreviousPct, out.PreviousTok = samples[len(samples)-2].pct, samples[len(samples)-2].tok
	}
	pcts, toks := make([]float64, len(samples)), make([]float64, len(samples))
	out.HighestPct, out.LowestPct, out.HighestTok, out.LowestTok = samples[0].pct, samples[0].pct, samples[0].tok, samples[0].tok
	for i, sample := range samples {
		pcts[i], toks[i] = sample.pct, sample.tok
		out.AveragePct += sample.pct
		out.AverageTok += sample.tok
		out.HighestPct, out.LowestPct = max(out.HighestPct, sample.pct), min(out.LowestPct, sample.pct)
		out.HighestTok, out.LowestTok = max(out.HighestTok, sample.tok), min(out.LowestTok, sample.tok)
	}
	out.AveragePct /= float64(len(samples))
	out.AverageTok /= float64(len(samples))
	sort.Float64s(pcts)
	sort.Float64s(toks)
	out.MedianPct, out.MedianTok = medianFloat64(pcts), medianFloat64(toks)
	return out
}

func medianFloat64(sorted []float64) float64 {
	mid := len(sorted) / 2
	if len(sorted)%2 != 0 {
		return sorted[mid]
	}
	return (sorted[mid-1] + sorted[mid]) / 2
}

func formatTurnCacheSummary(s turnCacheSummary) string {
	previous := "n/a"
	if s.Count > 1 {
		previous = formatTurnCachePair(s.PreviousPct, s.PreviousTok)
	}
	return fmt.Sprintf(" cache_stats=turn:%d,current:%s,previous:%s,avg:%s,median:%s,high:%s,low:%s", s.Count, formatTurnCachePair(s.CurrentPct, s.CurrentTok), previous, formatTurnCachePair(s.AveragePct, s.AverageTok), formatTurnCachePair(s.MedianPct, s.MedianTok), formatTurnCachePair(s.HighestPct, s.HighestTok), formatTurnCachePair(s.LowestPct, s.LowestTok))
}
func formatTurnCachePair(pct, tok float64) string {
	return HumanTokenEquiv(tok) + "tok/" + strconv.FormatFloat(pct, 'f', 0, 64) + "%"
}

func formatTurnDebugStats(trace, wire string, stream bool, finish string, prompt, completion, cacheRead, cacheCreate int, compacted bool, d ResetDecision, have bool, safetyOpt ...turnSafetyDelta) string {
	return formatTurnDebugStatsWithBudget(trace, wire, stream, finish, prompt, completion, cacheRead, cacheCreate, compacted, 0, d, have, safetyOpt...)
}

func formatTurnDebugStatsWithBudget(trace, wire string, stream bool, finish string, prompt, completion, cacheRead, cacheCreate int, compacted bool, compactBudget int, d ResetDecision, have bool, safetyOpt ...turnSafetyDelta) string {
	return formatTurnDebugStatsWithBudgetAndCache(trace, wire, stream, finish, prompt, completion, cacheRead, cacheCreate, compacted, compactBudget, d, have, turnCacheSummary{}, safetyOpt...)
}

func formatTurnDebugStatsWithBudgetAndCache(trace, wire string, stream bool, finish string, prompt, completion, cacheRead, cacheCreate int, compacted bool, compactBudget int, d ResetDecision, have bool, cacheStats turnCacheSummary, safetyOpt ...turnSafetyDelta) string {
	if finish == "" {
		finish = "unknown"
	}
	var safety turnSafetyDelta
	if len(safetyOpt) > 0 {
		safety = safetyOpt[0]
	}
	compact := "none"
	switch {
	case compacted:
		compact = "fired"
	case compactionBudgetPast(prompt, completion, cacheRead, cacheCreate, compactBudget):
		compact = "none-past-budget"
	}
	health := "n/a"
	if have {
		health = string(d.Reason)
	}
	proof := vcacheProofFromCounters(uint64(maxNonNeg(prompt)), uint64(maxNonNeg(cacheRead)), uint64(maxNonNeg(cacheCreate)))
	verdict := turnVerdict(proof, d, have, cacheRead, cacheCreate)

	var b strings.Builder
	fmt.Fprintf(&b, "fak-turn trace=%s %s", debugField(trace), verdict)
	if cacheRead > 0 || cacheCreate > 0 {
		fmt.Fprintf(&b, " prov=%s tok (%s%% of prompt)", HumanTokenEquiv(proof.SavedTokenEquiv), strconv.FormatFloat(proof.SavedPct, 'f', 0, 64))
		if safety.placementUnlocked && proof.SavedTokenEquiv > 0 {
			fmt.Fprintf(&b, " fak=%s tok (placement-unlocked)", HumanTokenEquiv(proof.SavedTokenEquiv))
		} else {
			b.WriteString(" fak=0 tok")
		}
	} else {
		b.WriteString(" prov=0 tok fak=0 tok")
	}
	if cacheStats.Count > 0 {
		b.WriteString(formatTurnCacheSummary(cacheStats))
	}
	fmt.Fprintf(&b, " cache=%s compact=%s finish=%s", health, compact, debugField(finish))
	if nudge := formatCompactionBudgetNudge(prompt, completion, cacheRead, cacheCreate, compactBudget); nudge != "" {
		b.WriteString(nudge)
	}
	if safety.any() {
		fmt.Fprintf(&b, " safety=blocked:%d repaired:%d quarantined:%d", safety.blocked, safety.repaired, safety.quarantined)
		if safety.topReason != "" {
			fmt.Fprintf(&b, " reason=%s", debugField(safety.topReason))
		}
		if safety.livelock.Event != "" {
			fmt.Fprintf(&b, " livelock=%s repeat=%d repeated_call=%s approach=%s",
				debugField(safety.livelock.Event),
				safety.livelock.RepeatCount,
				debugField(livelockCallLabel(safety.livelock)),
				debugField(safety.livelock.SuggestedChange))
		}
	}
	return b.String()
}

func livelockCallLabel(env guardrsi.LivelockEnvelope) string {
	if env.ArgsDigest == "" {
		return env.Tool
	}
	return env.Tool + "@" + env.ArgsDigest
}

const compactionNudgeNearPercent = 80

func compactionBudgetPast(prompt, completion, cacheRead, cacheCreate, compactBudget int) bool {
	if compactBudget <= 0 {
		return false
	}
	resident := maxNonNeg(prompt) + maxNonNeg(cacheRead) + maxNonNeg(cacheCreate)
	return resident >= compactBudget
}

func formatCompactionBudgetNudge(prompt, completion, cacheRead, cacheCreate, compactBudget int) string {
	if compactBudget <= 0 {
		return ""
	}
	resident := maxNonNeg(prompt) + maxNonNeg(cacheRead) + maxNonNeg(cacheCreate)
	if resident <= 0 {
		return ""
	}
	spent := resident + maxNonNeg(completion)
	remaining := compactBudget - resident

	var b strings.Builder
	fmt.Fprintf(&b, " budget=spent:%s ctx:%s/%s",
		HumanTokenEquiv(float64(spent)),
		HumanTokenEquiv(float64(resident)),
		HumanTokenEquiv(float64(compactBudget)))
	if remaining > 0 {
		fmt.Fprintf(&b, " dist:%s-to-compact", HumanTokenEquiv(float64(remaining)))
		if resident*100 >= compactBudget*compactionNudgeNearPercent {
			b.WriteString(" nudge=checkpoint-soon")
		}
		return b.String()
	}

	fmt.Fprintf(&b, " dist:%s-past-compact", HumanTokenEquiv(float64(-remaining)))
	if payback, ok := compactionCutBreakEvenTurns(resident, compactBudget); ok {
		fmt.Fprintf(&b, " payback=%st", debugTurns(payback))
	}
	b.WriteString(" nudge=past-inversion-checkpoint-now ledger=task_decision_log")
	return b.String()
}

func compactionCutBreakEvenTurns(prefixNow, batonPrefix int) (float64, bool) {
	gap := prefixNow - batonPrefix
	if gap <= 0 || batonPrefix <= 0 {
		return 0, false
	}
	return CacheWrite5mMultiplier * float64(batonPrefix) / (CacheReadMultiplier * float64(gap)), true
}

func debugTurns(v float64) string {
	if v >= 100 {
		return strconv.FormatFloat(v, 'f', 0, 64)
	}
	return strconv.FormatFloat(v, 'f', 1, 64)
}

func turnVerdict(proof vcachegov.TelemetrySavingsProof, d ResetDecision, have bool, cacheRead, cacheCreate int) string {
	if cacheRead <= 0 && cacheCreate <= 0 {
		return "cold"
	}
	if have && (d.ShouldReset || d.Reason == ResetReasonStalePrefix || d.Reason == ResetReasonDecay) {
		return "degraded"
	}
	if proof.Status == vcachegov.ProofProven && proof.SavedTokenEquiv > 0 {
		return "ok"
	}
	return "warming"
}

func HumanTokenEquiv(v float64) string {
	neg := v < 0
	a := v
	if neg {
		a = -a
	}
	var s string
	switch {
	case a >= 1_000_000:
		s = strconv.FormatFloat(a/1_000_000, 'f', 1, 64) + "M"
	case a >= 1_000:
		s = strconv.FormatFloat(a/1_000, 'f', 1, 64) + "k"
	default:
		s = strconv.FormatFloat(a, 'f', 0, 64)
	}
	if neg {
		return "-" + s
	}
	return s
}

func maxNonNeg(n int) int {
	if n < 0 {
		return 0
	}
	return n
}

func debugField(s string) string {
	s = strings.TrimSpace(s)
	if s == "" {
		return "-"
	}
	return strings.NewReplacer(" ", "_", "\t", "_", "\n", "_", "\r", "_").Replace(s)
}
