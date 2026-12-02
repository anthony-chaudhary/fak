package rsiloop

// metarsi.go closes the apex "meta-RSI" rung (#1195, part of #1173) the loops
// explainer (docs/explainers/engineering-is-building-loops.md) labels conceptual:
// RSI applied to the keep-GATE itself. shipgate.Gate already trips an ESCALATE
// breaker after K consecutive non-keeps; until now a human read that signal and
// hand-tuned the keep-policy. This fold consumes the breaker's escalation judgment
// (the rsiloop journal) and, when escalations CLUSTER, PROPOSES a bounded keep-
// policy adjustment — propose-only by default; applying one is an explicit, logged,
// human-gated act (Apply with allow=true).
//
// ANTI-GOODHART FENCE (load-bearing). The meta-objective is keep-rate GATED ON
// truth-clean (KeepRateTruthClean: truth-clean keeps / cycles), not raw keep-rate.
// A policy change whose only effect is to admit MORE keeps by dropping the truth
// requirement cannot win: the new keeps are truth-DIRTY, so they do not count in the
// numerator, the meta-metric does not rise, and EvaluateProposal — which reuses the
// SAME non-forgeable keep-bit (shipgate.Evaluate) it is tuning — REVERTS. Meta-RSI
// is RSI applied to the gate, so it reuses the gate's own keep-bit: turtles all the
// way down, every turtle witnessed. This is the FoldCalibrable / IntentionalFloor
// lesson from #1021 — a fence that cannot be won by checking less.
//
// LANDING IS EXPLICITLY GATED. Fold never mutates anything; Apply with allow=false
// (the default) is a logged no-op. ApplyProposalWithWitness closes the loop by
// deriving the proposed policy, re-measuring the downstream journal in a caller-
// supplied witness environment, and reusing EvaluateProposal's keep-bit. It lands
// only when the witness says KEEP and allow=true; otherwise the audit record shows
// a propose-only KEEP or a REVERT. Production callers should supply an isolated
// worktree witness (shipgate.ApplyInWorktree or equivalent).

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/gym"
	"github.com/anthony-chaudhary/fak/internal/shipgate"
)

// MetaMetricName labels the meta-objective in any journal/telemetry: the fraction of
// improve cycles that produced a TRUTH-CLEAN keep. Higher is better.
const MetaMetricName = "keep_rate_truth_clean"

// KeepPolicy is the tunable keep-gate state the meta-loop adjusts — the three knobs
// the issue names: the strict-gain bar a candidate must clear, the breaker K
// (consecutive non-keeps before ESCALATE), and a candidate-generation throttle.
type KeepPolicy struct {
	GainThreshold float64 // minimum strict gain a candidate must show to keep
	BreakerK      int     // consecutive non-keeps before ESCALATE (shipgate.Gate.K)
	Throttle      int     // max candidates generated per cycle
}

// Knob names the keep-policy dimension a Proposal adjusts.
type Knob uint8

const (
	KnobGainThreshold Knob = iota // raise the strict-gain bar
	KnobBreakerK                  // widen/narrow the escalation breaker
	KnobThrottle                  // throttle candidate generation
)

// String renders the knob as a stable token.
func (k Knob) String() string {
	switch k {
	case KnobGainThreshold:
		return "gain_threshold"
	case KnobBreakerK:
		return "breaker_k"
	case KnobThrottle:
		return "candidate_throttle"
	}
	return "?"
}

// Proposal is a BOUNDED keep-policy adjustment the fold emits. It is a hypothesis to
// be WITNESSED (EvaluateProposal), never an authority to land — Before/After name the
// one knob's old and new value, capped by MetaConfig so a single fold can never make
// an unbounded swing.
type Proposal struct {
	Knob        Knob
	Before      float64
	After       float64
	Escalations int    // the clustered-escalation count that triggered the proposal
	Window      int    // the number of improve cycles scanned
	Rationale   string // why this bounded move, in one line
}

// MetaConfig parameterizes the fold. The bounds are what make a proposal bounded: a
// single step (GainStep / BreakerStep) capped at a ceiling/floor, so clustered escalation
// can nudge the gate, never slam it.
type MetaConfig struct {
	Window         int     // # of most-recent improve cycles to scan
	MinEscalations int     // escalations within the window that trigger a proposal
	GainStep       float64 // bounded step for the gain threshold
	GainCeiling    float64 // the gain threshold is never proposed above this
	GainFloor      float64 // the gain threshold is never proposed below this
	BreakerStep    int     // bounded increment to widen BreakerK
	BreakerCeiling int     // BreakerK is never proposed above this
}

// DefaultMetaConfig is the conservative default: scan the last 20 cycles, trigger on
// 2+ escalations, nudge the gain bar by 0.05 (bounded in [0, 0.5]), or widen BreakerK
// by 1 (up to 10) when keep rate collapses.
func DefaultMetaConfig() MetaConfig {
	return MetaConfig{
		Window:         20,
		MinEscalations: 2,
		GainStep:       0.05,
		GainCeiling:    0.5,
		GainFloor:      0.0,
		BreakerStep:    1,
		BreakerCeiling: 10,
	}
}

// Fold is the PURE meta-RSI fold over the rsiloop journal. It scans the most-recent
// cfg.Window improve cycles; if ESCALATE decisions cluster (>= cfg.MinEscalations) it
// returns a BOUNDED proposal, else (Proposal{}, false). When candidates are improving
// (Improved && !Kept) or the keep rate is near zero (< 0.10), Fold avoids the
// gain-tightening death spiral by relaxing GainThreshold (down to cfg.GainFloor) or
// widening KnobBreakerK (up to cfg.BreakerCeiling); otherwise it tightens GainThreshold
// (up to cfg.GainCeiling). It NEVER mutates cur and NEVER applies anything — the proposal
// is a hypothesis the witness (EvaluateProposal) then judges.
func Fold(rows []Row, cur KeepPolicy, cfg MetaConfig) (Proposal, bool) {
	d := DefaultMetaConfig()
	if cfg.Window <= 0 {
		cfg.Window = d.Window
	}
	if cfg.MinEscalations <= 0 {
		cfg.MinEscalations = d.MinEscalations
	}
	if cfg.GainStep <= 0 {
		cfg.GainStep = d.GainStep
	}
	if cfg.GainCeiling <= 0 {
		cfg.GainCeiling = d.GainCeiling
	}
	if cfg.GainFloor < 0 {
		cfg.GainFloor = 0
	}
	if cfg.BreakerStep <= 0 {
		cfg.BreakerStep = d.BreakerStep
	}
	if cfg.BreakerCeiling <= 0 {
		cfg.BreakerCeiling = d.BreakerCeiling
	}

	esc, seen, kept, improvedNonKeep := 0, 0, 0, 0
	for i := len(rows) - 1; i >= 0 && seen < cfg.Window; i-- {
		if rows[i].Mode != "improve" || rows[i].Decision == "RETRY" {
			continue
		}
		seen++
		if rows[i].Decision == shipgate.ESCALATE.String() {
			esc++
		}
		if rows[i].Kept {
			kept++
		} else if rows[i].Improved {
			improvedNonKeep++
		}
	}
	if esc < cfg.MinEscalations {
		return Proposal{}, false
	}

	relaxGain := func(reason string) (Proposal, bool) {
		next := cur.GainThreshold - cfg.GainStep
		if next < cfg.GainFloor {
			next = cfg.GainFloor
		}
		if next >= cur.GainThreshold {
			return Proposal{}, false
		}
		return Proposal{
			Knob:        KnobGainThreshold,
			Before:      cur.GainThreshold,
			After:       next,
			Escalations: esc,
			Window:      seen,
			Rationale: fmt.Sprintf(
				"%d escalations clustered in the last %d cycles (%s); relax the strict-gain bar %.3g->%.3g (bounded by floor %.3g) and witness whether truth-clean keep-rate improves",
				esc, seen, reason, cur.GainThreshold, next, cfg.GainFloor),
		}, true
	}

	widenBreaker := func(reason string) (Proposal, bool) {
		if cur.BreakerK <= 0 {
			return Proposal{}, false
		}
		next := cur.BreakerK + cfg.BreakerStep
		if next > cfg.BreakerCeiling {
			next = cfg.BreakerCeiling
		}
		if next <= cur.BreakerK {
			return Proposal{}, false
		}
		return Proposal{
			Knob:        KnobBreakerK,
			Before:      float64(cur.BreakerK),
			After:       float64(next),
			Escalations: esc,
			Window:      seen,
			Rationale: fmt.Sprintf(
				"%d escalations clustered in the last %d cycles (%s); widen breaker_k %d->%d (bounded by ceiling %d) and witness whether truth-clean keep-rate improves",
				esc, seen, reason, cur.BreakerK, next, cfg.BreakerCeiling),
		}, true
	}

	keepRate := float64(kept) / float64(seen)

	// Death-spiral guard 1: candidates are improving yet failing to be kept.
	// Relax GainThreshold first so genuine gains are not starved; fall back to widening BreakerK.
	if improvedNonKeep > 0 {
		reason := fmt.Sprintf("%d improved non-keeps", improvedNonKeep)
		if p, ok := relaxGain(reason); ok {
			return p, true
		}
		return widenBreaker(reason)
	}

	// Death-spiral guard 2: near-zero keep rate (< 10%) under clustered escalations.
	// Widen BreakerK first to give candidates room before tripping ESCALATE; fall back to relaxing GainThreshold.
	if keepRate < 0.10 {
		reason := fmt.Sprintf("near-zero keep rate %.2f", keepRate)
		if p, ok := widenBreaker(reason); ok {
			return p, true
		}
		return relaxGain(reason)
	}

	next := cur.GainThreshold + cfg.GainStep
	if next > cfg.GainCeiling {
		next = cfg.GainCeiling
	}
	if next <= cur.GainThreshold {
		// Already at the bounded ceiling — a fold cannot propose past it.
		return Proposal{}, false
	}
	return Proposal{
		Knob:        KnobGainThreshold,
		Before:      cur.GainThreshold,
		After:       next,
		Escalations: esc,
		Window:      seen,
		Rationale: fmt.Sprintf(
			"%d escalations clustered in the last %d cycles; raise the strict-gain bar %.3g->%.3g (bounded by ceiling %.3g) and witness whether truth-clean keep-rate improves",
			esc, seen, cur.GainThreshold, next, cfg.GainCeiling),
	}, true
}

// FoldClusteredEscalations is an alias for Fold.
func FoldClusteredEscalations(rows []Row, cur KeepPolicy, cfg MetaConfig) (Proposal, bool) {
	return Fold(rows, cur, cfg)
}

// KeepRateTruthClean is the anti-goodhart meta-objective: of the improve cycles in
// rows, the fraction that produced a TRUTH-CLEAN keep (Kept AND TruthClean). A keep
// that is not truth-clean does NOT count — so admitting more keeps by dropping the
// truth requirement cannot raise this number. Returns 0 for an empty journal.
func KeepRateTruthClean(rows []Row) float64 {
	cycles, clean := 0, 0
	for _, r := range rows {
		if r.Mode != "improve" || r.Decision == "RETRY" {
			continue
		}
		cycles++
		if r.Kept && r.TruthClean {
			clean++
		}
	}
	if cycles == 0 {
		return 0
	}
	return float64(clean) / float64(cycles)
}

// noTruthDirtyKeep reports whether the journal admitted NO truth-dirty keep — a keep
// with TruthClean=false is a slop-keep only a loosened gate could produce.
func noTruthDirtyKeep(rows []Row) bool {
	for _, r := range rows {
		if r.Mode == "improve" && r.Kept && !r.TruthClean {
			return false
		}
	}
	return true
}

// noSuiteRedKeep reports whether the journal admitted NO keep on a red suite — a keep
// with SuiteGreen=false is the other slop-keep a loosened gate could produce.
func noSuiteRedKeep(rows []Row) bool {
	for _, r := range rows {
		if r.Mode == "improve" && r.Kept && !r.SuiteGreen {
			return false
		}
	}
	return true
}

// EvaluateProposal witnesses a proposed policy change through shipgate's NON-FORGEABLE
// keep-bit. before/after are the journals OBSERVED under the current and the proposed
// policy (in the real loop, after is measured in an isolated worktree). The proposal
// is KEPT only if the truth-clean keep-rate STRICTLY rises AND the after-journal is
// itself clean (no truth-dirty keep, no suite-red keep). Because the metric counts
// only truth-clean keeps, a proposal that raises raw keeps by LOOSENING truth-clean
// mechanically REVERTS — the load-bearing anti-goodhart fence.
func EvaluateProposal(before, after []Row) (shipgate.Decision, shipgate.Witness) {
	w := shipgate.Witness{
		Metric:      MetaMetricName,
		Before:      KeepRateTruthClean(before),
		After:       KeepRateTruthClean(after),
		LowerBetter: false, // a higher truth-clean keep-rate is better
		SuiteGreen:  noSuiteRedKeep(after),
		TruthClean:  noTruthDirtyKeep(after),
	}
	return shipgate.Evaluate(w)
}

// EvaluateProposalWithGymProof witnesses a proposed policy change through shipgate and enforces
// a passing Gym multi-turn execution receipt (#11655).
func EvaluateProposalWithGymProof(before, after []Row, gymReceipt *gym.GymReceipt) (shipgate.Decision, shipgate.Witness) {
	if gymReceipt == nil || !gymReceipt.MultiTurnPass {
		w := shipgate.Witness{
			Metric:      MetaMetricName,
			Before:      KeepRateTruthClean(before),
			After:       KeepRateTruthClean(after),
			LowerBetter: false,
			SuiteGreen:  false, // Gym multi-turn proof missing or refuted
			TruthClean:  noTruthDirtyKeep(after),
		}
		return shipgate.REVERT, w
	}
	return EvaluateProposal(before, after)
}

// ApplyRecord is the logged outcome of an apply attempt — every apply (and every
// propose-only no-op) leaves a record, so the meta-loop's actions are auditable.
type ApplyRecord struct {
	Proposal Proposal
	Applied  bool
	Policy   KeepPolicy // the resulting policy (== the input policy when not applied)
	Log      string
}

// PolicyJournalWitness measures the downstream rsiloop journal under a candidate
// keep policy in a non-author witness environment: in production this is an
// isolated worktree run; in tests it is an injected fixture. The runner below
// never trusts the proposal itself to say whether it improved.
type PolicyJournalWitness func(KeepPolicy) ([]Row, error)

// ApplyRunRecord is the auditable result of the closed meta-RSI apply runner:
// the witnessed keep/revert decision, the explicit witness environment, and
// whether the human gate allowed the kept policy to take effect.
type ApplyRunRecord struct {
	Proposal   Proposal
	Decision   shipgate.Decision
	Witness    shipgate.Witness
	WitnessRef string
	Applied    bool
	Policy     KeepPolicy
	Score      *Scorecard
	BeforeRows int
	AfterRows  int
	BeforeRate float64
	AfterRate  float64
	Log        string
}

// Apply gates a proposal behind an explicit allow flag (the CLI's --apply). With
// allow=false (the DEFAULT) it is a logged no-op: propose-only. With allow=true it
// returns the adjusted policy and a record naming the change, so every applied
// retune is witnessed in the log. It never mutates cur.
func Apply(cur KeepPolicy, p Proposal, allow bool) ApplyRecord {
	if !allow {
		return ApplyRecord{
			Proposal: p,
			Applied:  false,
			Policy:   cur,
			Log:      fmt.Sprintf("propose-only (default): %s %.3g->%.3g NOT applied; pass --apply to apply", p.Knob, p.Before, p.After),
		}
	}
	next := cur
	switch p.Knob {
	case KnobGainThreshold:
		next.GainThreshold = p.After
	case KnobBreakerK:
		next.BreakerK = int(p.After)
	case KnobThrottle:
		next.Throttle = int(p.After)
	}
	return ApplyRecord{
		Proposal: p,
		Applied:  true,
		Policy:   next,
		Log:      fmt.Sprintf("APPLIED %s: %.3g->%.3g (%s)", p.Knob, p.Before, p.After, p.Rationale),
	}
}

// ApplyProposalWithWitness closes the meta-RSI apply loop without letting the
// improver grade itself. It first derives the proposed policy, asks a caller-
// supplied non-author witness environment to re-measure the downstream journal
// under that policy, and folds before/after through EvaluateProposal. The policy
// is applied only when BOTH conditions hold: the keep-bit says KEEP and allow is
// explicit. With allow=false (the default) a witnessed KEEP remains propose-only
// and auditable.
func ApplyProposalWithWitness(cur KeepPolicy, before []Row, p Proposal, allow bool, witnessRef string, measure PolicyJournalWitness) (ApplyRunRecord, error) {
	witnessRef = strings.TrimSpace(witnessRef)
	if witnessRef == "" {
		return ApplyRunRecord{}, fmt.Errorf("meta-rsi apply requires a witness environment ref")
	}
	if measure == nil {
		return ApplyRunRecord{}, fmt.Errorf("meta-rsi apply requires a policy journal witness")
	}

	proposed := Apply(cur, p, true).Policy
	after, err := measure(proposed)
	if err != nil {
		return ApplyRunRecord{}, err
	}
	decision, witness := EvaluateProposal(before, after)
	rec := ApplyRunRecord{
		Proposal:   p,
		Decision:   decision,
		Witness:    witness,
		WitnessRef: witnessRef,
		Applied:    false,
		Policy:     cur,
		Score:      metaRSIScorecard(witness, len(before), len(after)),
		BeforeRows: len(before),
		AfterRows:  len(after),
		BeforeRate: witness.Before,
		AfterRate:  witness.After,
	}
	if decision != shipgate.KEEP {
		rec.Log = fmt.Sprintf("REVERT %s %.3g->%.3g after witness %s: %s %.3g->%.3g suite=%v truth=%v",
			p.Knob, p.Before, p.After, witnessRef, witness.Metric, witness.Before, witness.After, witness.SuiteGreen, witness.TruthClean)
		return rec, nil
	}

	applied := Apply(cur, p, allow)
	rec.Applied = applied.Applied
	rec.Policy = applied.Policy
	rec.Log = fmt.Sprintf("KEEP witnessed by %s: %s %.3g->%.3g; %s",
		witnessRef, witness.Metric, witness.Before, witness.After, applied.Log)
	return rec, nil
}

func metaRSIScorecard(w shipgate.Witness, beforeRows, afterRows int) *Scorecard {
	suiteGreen := 0.0
	if w.SuiteGreen {
		suiteGreen = 1
	}
	truthClean := 0.0
	if w.TruthClean {
		truthClean = 1
	}
	kept := 0.0
	if w.Kept() {
		kept = 1
	}
	return &Scorecard{
		Name:  MetaMetricName,
		Value: w.After,
		Grade: metaRSIScoreGrade(w),
		Components: []ScoreComponent{
			{Name: "before_rate", Value: w.Before, Unit: "ratio"},
			{Name: "after_rate", Value: w.After, Unit: "ratio"},
			{Name: "rate_delta", Value: w.After - w.Before, Unit: "ratio"},
			{Name: "before_rows", Value: float64(beforeRows), Unit: "rows"},
			{Name: "after_rows", Value: float64(afterRows), Unit: "rows"},
			{Name: "suite_green", Value: suiteGreen, Unit: "bool"},
			{Name: "truth_clean", Value: truthClean, Unit: "bool"},
			{Name: "kept", Value: kept, Unit: "bool"},
		},
	}
}

func metaRSIScoreGrade(w shipgate.Witness) string {
	switch {
	case !w.TruthClean:
		return "truth-dirty"
	case !w.SuiteGreen:
		return "suite-red"
	case w.After <= w.Before:
		return "no-gain"
	case w.Kept():
		return "kept"
	default:
		return "reverted"
	}
}

// ReadJournal loads an rsiloop JSONL journal into rows for the fold. It is CORRUPTION-
// TOLERANT (a torn final line from an O_APPEND crash is skipped, never fatal) — the
// same fail-open discipline LastTrack uses — and a missing file is (nil, nil), not an
// error, so the fold degrades to "no history, no proposal" rather than crashing.
func ReadJournal(path string) ([]Row, error) {
	f, err := os.Open(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	defer f.Close()
	var rows []Row
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	for sc.Scan() {
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 {
			continue
		}
		var r Row
		if err := json.Unmarshal(line, &r); err != nil {
			continue // skip a torn / non-JSON line rather than fail the whole read
		}
		rows = append(rows, r)
	}
	return rows, nil
}
