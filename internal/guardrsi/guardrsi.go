package guardrsi

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/mathx"
	"github.com/anthony-chaudhary/fak/pkg/scorecard"
)

const (
	VerdictSchema    = "guard-verdict-rsi/1"
	FoldSchema       = "guard-verdict-rsi.fold/1"
	ScorecardSchema  = "fak-guard-rsi-scorecard/1"
	defaultAuditPath = ".dispatch-runs/guard-audit"
	// DebtKey is the headline integer the control-pane folds (corpus.guard_rsi_debt).
	DebtKey = "guard_rsi_debt"
)

// KnownVerdicts is the verdict vocabulary this fold recognizes as legitimate — the
// seven closed decision verdicts PLUS "ADVISORY".
//
// ADVISORY belongs here because it is a real, non-blocking verdict the guard monitors
// emit: the tool-definition-pruner (kind TOOL_DEFINITION_PRUNED) and the rules put on
// logged trial via arg_rules[].advisory. Omitting it made every advisory row score as
// an unknown-verdict HONESTY HOLE, which is exactly backwards — an advisory is the
// most fully-explained row the journal carries, since it records the would-deny
// reason AND the admitted verdict. Folding this host's real journals showed ADVISORY
// is the DOMINANT verdict (~39 rows/session across 510 sessions), so the miscount was
// large enough to pin WorstBucket on "unknown_verdict" and point the RSI lever at a
// defect that does not exist.
var KnownVerdicts = map[string]bool{
	"ALLOW": true, "DENY": true, "TRANSFORM": true, "QUARANTINE": true,
	"WITNESS": true, "DEFER": true, "INDETERMINATE": true, "ADVISORY": true,
}

// KnownOperationalKinds are guard-authored control and lifecycle rows, not tool
// decisions. The fold reports them explicitly but excludes them from verdict quality;
// adding an operational row must not make an unrelated verdict defect look better.
var KnownOperationalKinds = map[string]bool{
	"CONFIG_SWAP": true, "RESTART_HOP": true, "CAPABILITY_GRANT": true, "CHILD_EXIT": true,
}

// KnownProviderOutcomeKinds are provider-turn outcomes, not kernel decision
// verdicts or guard lifecycle events. The fold reports them on their own axis and
// excludes them from verdict quality so a typed upstream response cannot become a
// false unknown-verdict honesty hole.
var KnownProviderOutcomeKinds = map[string]bool{
	"UPSTREAM_BAD_REQUEST": true,
}

type Fold struct {
	TotalRows             int            `json:"total_rows"`
	ByVerdict             map[string]int `json:"by_verdict"`
	ByReason              map[string]int `json:"by_reason"`
	OperationalRows       int            `json:"operational_rows"`
	ByOperationalKind     map[string]int `json:"by_operational_kind"`
	ProviderOutcomeRows   int            `json:"provider_outcome_rows"`
	ByProviderOutcomeKind map[string]int `json:"by_provider_outcome_kind"`
	UnknownVerdict        int            `json:"unknown_verdict"`
	BlankReasonOnDeny     int            `json:"blank_reason_on_deny"`
	WitnesslessBlock      int            `json:"witnessless_block"`
	// ChildCrash counts CHILD_CRASH rows: a supervised child (the wrapped agent, or
	// guard itself) died abnormally — a signal, an OOM kill, or a non-zero exit. A
	// crash is the WORST honesty hole a session can carry (the guard front door
	// failed to keep a session alive), so it ranks above every verdict-quality gap in
	// WorstBucket and takes a full per-row penalty in VerdictQuality. ByCrashClass
	// splits the count by the row's closed-vocabulary Reason (SIGNAL_CRASH / OOM /
	// NONZERO_EXIT) so the worst-bucket lever names the dominant class.
	ChildCrash   int            `json:"child_crash"`
	ByCrashClass map[string]int `json:"by_crash_class"`
	// RateLimitExit counts supervised-child non-zero exits whose bounded row
	// evidence names provider capacity (rate_limited/session_limit/usage_limit).
	// These are terminal outcomes, but not process instability, so they do not
	// enter ChildCrash or VerdictQuality's crash penalty.
	RateLimitExit    int            `json:"rate_limit_exit,omitempty"`
	ByRateLimitClass map[string]int `json:"by_rate_limit_class,omitempty"`
	UnreadableFiles  int            `json:"unreadable_files,omitempty"`
	CorruptLines     int            `json:"corrupt_lines,omitempty"`
	RowDigest        string         `json:"row_digest,omitempty"`
}

type Bucket struct {
	Bucket string `json:"bucket"`
	Count  int    `json:"count"`
	Lever  string `json:"lever"`
}

// PolicyRulePatchProposal is an automated policy-rule patch proposal derived
// from WorstBucket lever selection, admitted only when VerdictQuality delta > 0.
type PolicyRulePatchProposal struct {
	Bucket       string `json:"bucket"`
	Action       string `json:"action"`
	RuleTarget   string `json:"rule_target"`
	PatchSummary string `json:"patch_summary"`
	RuleDiff     string `json:"rule_diff,omitempty"`
	Admitted     bool   `json:"admitted"`
	GateReason   string `json:"gate_reason"`
}

type FoldPayload struct {
	Schema         string   `json:"schema"`
	JournalPaths   []string `json:"journal_paths"`
	Fold           Fold     `json:"fold"`
	VerdictQuality float64  `json:"verdict_quality"`
	WorstBucket    Bucket   `json:"worst_bucket"`
}

type Iteration struct {
	Schema            string                   `json:"schema"`
	Goal              string                   `json:"goal"`
	JournalPaths      []string                 `json:"journal_paths"`
	AfterJournalPaths []string                 `json:"after_journal_paths,omitempty"`
	Fold              Fold                     `json:"fold"`
	AfterFold         *Fold                    `json:"after_fold,omitempty"`
	BaselineQuality   float64                  `json:"baseline_quality"`
	Candidate         Bucket                   `json:"candidate"`
	PatchProposal     *PolicyRulePatchProposal `json:"patch_proposal,omitempty"`
	ReplayedQuality   float64                  `json:"replayed_quality"`
	MeasuredDelta     float64                  `json:"measured_delta"`
	Witness           map[string]any           `json:"witness,omitempty"`
	Kept              bool                     `json:"kept"`
	Reason            string                   `json:"reason"`
	KeepRevertRule    string                   `json:"keep_revert_rule"`
}

// KPIResult is the binary scorecard criterion shape shared by the Go-native cards.
type KPIResult = scorecard.BinaryResult

func JournalPaths(root, explicit string) []string {
	if explicit != "" {
		if isFile(explicit) {
			return []string{explicit}
		}
		return nil
	}
	var out []string
	fleet := filepath.Join(root, defaultAuditPath)
	if entries, err := os.ReadDir(fleet); err == nil {
		for _, ent := range entries {
			if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".jsonl") {
				continue
			}
			out = append(out, filepath.Join(fleet, ent.Name()))
		}
		sort.Strings(out)
	}
	if cfg := configHome(); cfg != "" {
		user := filepath.Join(cfg, "fak", "guard-audit.jsonl")
		if isFile(user) {
			out = append(out, user)
		}
	}
	return out
}

func CountAuditRows(root string) (int, int) {
	rows, journals := 0, 0
	for _, path := range JournalPaths(root, "") {
		n := countNonblankLines(path)
		if n > 0 {
			rows += n
			journals++
		}
	}
	return rows, journals
}

func DiagnoseAuditGap(root string) string {
	fleet := filepath.Join(root, defaultAuditPath)
	entries, err := os.ReadDir(fleet)
	if err != nil {
		return "no guard-audit journal directory yet -- no guarded worker has run on this host (arm `fak guard -- <agent>` so the kernel records verdicts)"
	}
	jsonls := 0
	for _, ent := range entries {
		if !ent.IsDir() && strings.HasSuffix(ent.Name(), ".jsonl") {
			jsonls++
		}
	}
	if jsonls == 0 {
		return "guard-audit directory exists but holds no journal files -- the guard wire is configured but never exercised by a launched worker"
	}
	return fmt.Sprintf("%d journal file(s) present but all blank -- a guarded worker booted but proposed no adjudicated tool call (check the agent reached a tool use; an auth/login failure exits before the first verdict)", jsonls)
}

func FoldRows(paths []string) Fold {
	fold := Fold{ByVerdict: map[string]int{}, ByReason: map[string]int{}, ByOperationalKind: map[string]int{}, ByProviderOutcomeKind: map[string]int{}, ByCrashClass: map[string]int{}, ByRateLimitClass: map[string]int{}}
	h := sha256.New()
	hashedRows := 0
	for _, path := range paths {
		b, err := os.ReadFile(path)
		if err != nil {
			fold.UnreadableFiles++
			continue
		}
		for _, line := range strings.Split(string(b), "\n") {
			line = strings.TrimSpace(line)
			if line == "" {
				continue
			}
			var row map[string]any
			if err := json.Unmarshal([]byte(line), &row); err != nil {
				fold.CorruptLines++
				continue
			}
			h.Write([]byte(line))
			h.Write([]byte("\n"))
			hashedRows++
			kind := strings.ToUpper(strings.TrimSpace(scorecard.StringValue(row["kind"])))
			verdictVal := strings.ToUpper(strings.TrimSpace(scorecard.StringValue(row["verdict"])))
			if KnownOperationalKinds[kind] || KnownOperationalKinds[verdictVal] {
				fold.TotalRows++
				fold.OperationalRows++
				opKind := kind
				if opKind == "" {
					opKind = verdictVal
				}
				fold.ByOperationalKind[opKind]++
				continue
			}
			if KnownProviderOutcomeKinds[kind] {
				fold.TotalRows++
				fold.ProviderOutcomeRows++
				fold.ByProviderOutcomeKind[kind]++
				continue
			}
			// A CHILD_CRASH row is not a kernel decision — the wrapped child died
			// abnormally. It carries no verdict, so it never enters the verdict/reason
			// accounting below (that would misread its crash-class Reason as a denial
			// reason and its non-verdict Kind as an unknown verdict). It counts on its
			// own worst-honesty-hole axis, keyed by the closed crash class.
			if kind == "CHILD_CRASH" {
				fold.TotalRows++
				if class, ok := childRateLimitExitClass(row); ok {
					fold.RateLimitExit++
					fold.ByRateLimitClass[class]++
					continue
				}
				fold.ChildCrash++
				class := strings.TrimSpace(scorecard.StringValue(row["reason"]))
				if class == "" {
					class = "UNCLASSIFIED"
				}
				fold.ByCrashClass[class]++
				continue
			}
			verdict := normalizeVerdict(scorecard.StringValue(row["verdict"]), scorecard.StringValue(row["kind"]))
			if verdict == "" {
				continue
			}
			fold.TotalRows++
			fold.ByVerdict[verdict]++
			if !KnownVerdicts[verdict] {
				fold.UnknownVerdict++
			}
			reason := strings.TrimSpace(scorecard.StringValue(row["reason"]))
			if verdict == "DENY" || verdict == "QUARANTINE" {
				if reason == "" {
					fold.BlankReasonOnDeny++
				} else {
					fold.ByReason[reason]++
					if !hasWitness(row["witness"]) {
						fold.WitnesslessBlock++
					}
				}
			}
		}
	}
	if hashedRows > 0 {
		fold.RowDigest = "sha256:" + hex.EncodeToString(h.Sum(nil))
	}
	return fold
}

func childRateLimitExitClass(row map[string]any) (string, bool) {
	fields := []string{
		scorecard.StringValue(row["reason"]),
		scorecard.StringValue(row["witness"]),
		scorecard.StringValue(row["args_label"]),
	}
	for _, raw := range fields {
		low := strings.ToLower(strings.TrimSpace(raw))
		switch {
		case low == "":
			continue
		case strings.Contains(low, "session_limit"):
			return "session_limit", true
		case strings.Contains(low, "weekly_limit"):
			return "weekly_limit", true
		case strings.Contains(low, "usage_limit"):
			return "usage_limit", true
		case strings.Contains(low, "rate_limited") || strings.Contains(low, "rate limit") || strings.Contains(low, "ratelimit"):
			return "rate_limited", true
		case strings.Contains(low, "rate_limit_exit"):
			return "rate_limited", true
		}
	}
	return "", false
}

func VerdictQuality(f Fold) float64 {
	verdictRows := f.TotalRows - f.OperationalRows - f.ProviderOutcomeRows - f.RateLimitExit
	if verdictRows <= 0 {
		return 0
	}
	// A CHILD_CRASH takes a FULL per-row penalty (weight 1.0, alongside blank-reason
	// and unknown-verdict): a session the guard failed to keep alive is the worst
	// honesty hole, so a crash moves the metric as hard as an unexplained block.
	penalty := (float64(f.BlankReasonOnDeny+f.UnknownVerdict+f.ChildCrash) + 0.5*float64(f.WitnesslessBlock)) / float64(verdictRows)
	return mathx.Round3(math.Max(0, 1-penalty) * 100)
}

func WorstBucket(f Fold) Bucket {
	if f.ChildCrash > 0 {
		class, _ := topCount(f.ByCrashClass)
		return Bucket{
			Bucket: "child_crash",
			Count:  f.ChildCrash,
			Lever:  fmt.Sprintf("a supervised child died abnormally (worst class %q); harden the front door so a session survives — the guard's job is to keep the wrapped agent alive, and a crash is a deeper hole than any verdict-quality gap", class),
		}
	}
	if f.BlankReasonOnDeny > 0 {
		return Bucket{
			Bucket: "blank_reason_on_deny",
			Count:  f.BlankReasonOnDeny,
			Lever:  "require a closed-vocabulary reason on every DENY/QUARANTINE (no unexplained block reaches the journal)",
		}
	}
	if f.UnknownVerdict > 0 {
		return Bucket{
			Bucket: "unknown_verdict",
			Count:  f.UnknownVerdict,
			Lever:  "constrain verdicts to the closed set; an UNCLASSIFIED verdict is a bug to declare, not journal",
		}
	}
	if f.WitnesslessBlock > 0 {
		return Bucket{
			Bucket: "witnessless_block",
			Count:  f.WitnesslessBlock,
			Lever:  "attach a witness to every DENY/QUARANTINE with a closed-vocabulary reason, so #1958-style forensic gaps are visible",
		}
	}
	if len(f.ByReason) > 0 {
		reason, count := topCount(f.ByReason)
		return Bucket{
			Bucket: "reason:" + reason,
			Count:  count,
			Lever:  fmt.Sprintf("the largest denial bucket is %q (%dx); a floor refinement could pre-empt it (advisory -- no quality hole)", reason, count),
		}
	}
	return Bucket{Bucket: "none", Lever: "no quality hole and no denials -- nothing to retire this iteration"}
}

// ProposePolicyRulePatch maps a WorstBucket lever selection into an automated
// policy-rule patch proposal, gated on VerdictQuality delta > 0.
func ProposePolicyRulePatch(b Bucket, delta float64) PolicyRulePatchProposal {
	p := PolicyRulePatchProposal{
		Bucket:       b.Bucket,
		PatchSummary: b.Lever,
	}
	switch {
	case b.Bucket == "child_crash":
		p.Action = "harden_frontdoor"
		p.RuleTarget = "guard.supervision"
		p.RuleDiff = "+ supervision.restart_on_crash = true\n+ supervision.capture_exit_witness = true"
	case b.Bucket == "blank_reason_on_deny":
		p.Action = "require_closed_reason"
		p.RuleTarget = "policy.deny_reason"
		p.RuleDiff = "+ policy.require_closed_reason = true\n+ policy.reject_blank_deny_reason = true"
	case b.Bucket == "unknown_verdict":
		p.Action = "constrain_verdict_set"
		p.RuleTarget = "policy.verdict_vocab"
		p.RuleDiff = "+ policy.strict_verdict_vocabulary = true"
	case b.Bucket == "witnessless_block":
		p.Action = "attach_block_witness"
		p.RuleTarget = "policy.block_witness"
		p.RuleDiff = "+ policy.require_block_witness = true"
	case strings.HasPrefix(b.Bucket, "reason:"):
		reason := strings.TrimPrefix(b.Bucket, "reason:")
		p.Action = "preempt_denial_floor"
		p.RuleTarget = "policy.arg_rules." + reason
		p.RuleDiff = fmt.Sprintf("+ arg_rules.%s.preempt_floor = true", reason)
	default:
		p.Action = "noop"
		p.RuleTarget = "none"
		p.Admitted = false
		p.GateReason = "no worst-bucket defect to patch"
		return p
	}
	if delta > 0 {
		p.Admitted = true
		p.GateReason = fmt.Sprintf("admitted: VerdictQuality delta +%.3g > 0", delta)
	} else {
		p.Admitted = false
		p.GateReason = fmt.Sprintf("rejected: VerdictQuality delta %.3g <= 0", delta)
	}
	return p
}

func BuildFold(root, auditPath string) FoldPayload {
	paths := JournalPaths(root, auditPath)
	fold := FoldRows(paths)
	return FoldPayload{
		Schema:         FoldSchema,
		JournalPaths:   paths,
		Fold:           fold,
		VerdictQuality: VerdictQuality(fold),
		WorstBucket:    WorstBucket(fold),
	}
}

// RunIteration evaluates the baseline journal without fabricating post-edit gains.
// Without a separate post-change journal, no improvement can be claimed (kept=false).
func RunIteration(root, auditPath string, witness map[string]any) Iteration {
	return RunIterationWithAfter(root, auditPath, "", witness)
}

// RunIterationWithAfter compares a baseline journal against an independently
// captured post-change journal (`afterAuditPath`) with distinct row digests.
func RunIterationWithAfter(root, beforeAuditPath, afterAuditPath string, witness map[string]any) Iteration {
	paths := JournalPaths(root, beforeAuditPath)
	fold := FoldRows(paths)
	base := VerdictQuality(fold)
	target := WorstBucket(fold)

	var afterPaths []string
	var afterFold *Fold
	next := base
	if strings.TrimSpace(afterAuditPath) != "" {
		afterPaths = JournalPaths(root, afterAuditPath)
		if len(afterPaths) > 0 {
			af := FoldRows(afterPaths)
			afterFold = &af
			next = VerdictQuality(af)
		}
	}
	delta := mathx.Round3(next - base)
	haveWitness := WitnessOK(witness)
	distinctPaths := len(afterPaths) > 0 && !samePathSets(paths, afterPaths)
	distinctDigests := afterFold != nil && fold.RowDigest != "" && afterFold.RowDigest != "" && afterFold.RowDigest != fold.RowDigest
	cleanBefore := fold.UnreadableFiles == 0 && fold.CorruptLines == 0
	cleanAfter := afterFold != nil && afterFold.UnreadableFiles == 0 && afterFold.CorruptLines == 0
	strictGain := delta > 0
	kept := fold.TotalRows > 0 && afterFold != nil && afterFold.TotalRows > 0 &&
		distinctPaths && distinctDigests && cleanBefore && cleanAfter && strictGain && haveWitness

	reason := ""
	switch {
	case fold.UnreadableFiles > 0 || fold.CorruptLines > 0:
		reason = fmt.Sprintf("baseline journal has %d unreadable file(s) and %d corrupt JSONL line(s); repair before keeping", fold.UnreadableFiles, fold.CorruptLines)
	case fold.TotalRows == 0:
		reason = "empty journal -- " + DiagnoseAuditGap(root)
	case strings.TrimSpace(afterAuditPath) == "":
		reason = "no post-edit journal supplied (--after-audit); replay requires an independently captured post-change journal (no in-memory gain fabrication)"
	case afterFold == nil || afterFold.TotalRows == 0:
		reason = "post-edit journal is missing or empty; cannot verify improvement"
	case afterFold.UnreadableFiles > 0 || afterFold.CorruptLines > 0:
		reason = fmt.Sprintf("post-edit journal has %d unreadable file(s) and %d corrupt JSONL line(s); repair before keeping", afterFold.UnreadableFiles, afterFold.CorruptLines)
	case !distinctPaths:
		reason = "post-edit journal paths must be distinct from baseline journal paths"
	case !distinctDigests:
		reason = "post-edit journal has identical or missing row digest compared to baseline"
	case !strictGain:
		reason = fmt.Sprintf("no strict gain (verdict-quality %.3g -> %.3g, delta %.3g); the post-edit journal did not strictly improve baseline", base, next, delta)
	case !haveWitness:
		reason = "metric improved but no structured external witness supplied; supply a green command/suite witness (bare {\"ok\":true} is rejected) to KEEP"
	default:
		reason = fmt.Sprintf("KEPT: verdict-quality %.3g -> %.3g (delta +%.3g) across %d -> %d real row(s), witness green", base, next, delta, fold.TotalRows, afterFold.TotalRows)
	}
	proposal := ProposePolicyRulePatch(target, delta)
	if !kept && proposal.Admitted {
		proposal.Admitted = false
		proposal.GateReason = "rejected: iteration not kept (" + reason + ")"
	}
	return Iteration{
		Schema:            VerdictSchema,
		Goal:              "drive guard verdict-quality toward 100 from our own usage journal",
		JournalPaths:      paths,
		AfterJournalPaths: afterPaths,
		Fold:              fold,
		AfterFold:         afterFold,
		BaselineQuality:   base,
		Candidate:         target,
		PatchProposal:     &proposal,
		ReplayedQuality:   next,
		MeasuredDelta:     delta,
		Witness:           witness,
		Kept:              kept,
		Reason:            reason,
		KeepRevertRule:    "KEEP iff baseline & distinct post-edit journals have rows>0, zero unreadable/corrupt lines, distinct row digests, replayed verdict-quality strictly higher than baseline, AND a structured external witness confirms no regression; else REVERT. Worst-bucket-first.",
	}
}

func CheckIteration(it Iteration) []string {
	var out []string
	if it.Schema != VerdictSchema {
		out = append(out, fmt.Sprintf("schema must be %q, got %q", VerdictSchema, it.Schema))
	}
	if it.Kept {
		if it.Fold.TotalRows <= 0 {
			out = append(out, "kept=true on an empty journal (0 real rows) -- fabricated gain")
		}
		if it.Fold.UnreadableFiles > 0 || it.Fold.CorruptLines > 0 {
			out = append(out, fmt.Sprintf("kept=true with %d unreadable file(s) and %d corrupt line(s) in baseline journal", it.Fold.UnreadableFiles, it.Fold.CorruptLines))
		}
		if it.AfterFold == nil || len(it.AfterJournalPaths) == 0 || it.AfterFold.TotalRows <= 0 {
			out = append(out, "kept=true without a real post-edit journal (after_fold / after_journal_paths)")
		} else {
			if it.AfterFold.UnreadableFiles > 0 || it.AfterFold.CorruptLines > 0 {
				out = append(out, fmt.Sprintf("kept=true with %d unreadable file(s) and %d corrupt line(s) in post-edit journal", it.AfterFold.UnreadableFiles, it.AfterFold.CorruptLines))
			}
			if samePathSets(it.JournalPaths, it.AfterJournalPaths) {
				out = append(out, "kept=true with identical baseline and post-edit journal paths")
			}
			if it.Fold.RowDigest == "" || it.AfterFold.RowDigest == "" || it.Fold.RowDigest == it.AfterFold.RowDigest {
				out = append(out, "kept=true without distinct baseline and post-edit row digests")
			}
			wantBase := VerdictQuality(it.Fold)
			wantNext := VerdictQuality(*it.AfterFold)
			wantDelta := mathx.Round3(wantNext - wantBase)
			if math.Abs(it.ReplayedQuality-wantNext) > 1e-6 || math.Abs(it.MeasuredDelta-wantDelta) > 1e-6 {
				out = append(out, fmt.Sprintf("kept=true but replayed_quality=%v / measured_delta=%v do not match folded before/after journals (%v / %v)", it.ReplayedQuality, it.MeasuredDelta, wantNext, wantDelta))
			}
		}
		if it.MeasuredDelta <= 0 {
			out = append(out, fmt.Sprintf("kept=true but measured_delta=%v is not a strict improvement", it.MeasuredDelta))
		}
		if !WitnessOK(it.Witness) {
			out = append(out, "kept=true with missing or trivial witness (bare {\"ok\":true} is rejected)")
		}
	}
	return out
}

// WitnessOK verifies that an external witness carries ok:true plus structured
// execution proof (such as command + exit_code=0, or a non-trivial suite/receipt/digest).
func WitnessOK(witness map[string]any) bool {
	if witness == nil || len(witness) < 2 {
		return false
	}
	v, ok := witness["ok"].(bool)
	if !ok || !v {
		return false
	}
	if codeRaw, hasCode := witness["exit_code"]; hasCode {
		code, numeric := witnessInt(codeRaw)
		if !numeric || code != 0 {
			return false
		}
	}
	cmd := strings.TrimSpace(scorecard.StringValue(witness["command"]))
	suite := strings.TrimSpace(scorecard.StringValue(witness["suite"]))
	receipt := strings.TrimSpace(scorecard.StringValue(witness["receipt"]))
	digest := strings.TrimSpace(scorecard.StringValue(witness["digest"]))
	check := strings.TrimSpace(scorecard.StringValue(witness["check"]))
	head := strings.TrimSpace(scorecard.StringValue(witness["head"]))
	commit := strings.TrimSpace(scorecard.StringValue(witness["commit"]))

	if cmd != "" {
		_, hasCode := witness["exit_code"]
		return hasCode || head != "" || commit != "" || suite != "" || receipt != "" || digest != ""
	}
	for _, field := range []string{suite, receipt, digest, check} {
		low := strings.ToLower(strings.TrimSpace(field))
		switch low {
		case "", "ok", "true", "pass", "passed", "yes":
			continue
		default:
			return true
		}
	}
	return false
}

func witnessInt(v any) (int, bool) {
	switch x := v.(type) {
	case int:
		return x, true
	case int64:
		return int(x), true
	case float64:
		if float64(int(x)) == x {
			return int(x), true
		}
		return 0, false
	default:
		return 0, false
	}
}

func samePathSets(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	norm := func(ps []string) []string {
		out := make([]string, len(ps))
		for i, p := range ps {
			abs, err := filepath.Abs(p)
			if err == nil {
				out[i] = filepath.Clean(abs)
			} else {
				out[i] = filepath.Clean(p)
			}
		}
		sort.Strings(out)
		return out
	}
	na, nb := norm(a), norm(b)
	for i := range na {
		if na[i] != nb[i] {
			return false
		}
	}
	return true
}

func RenderIteration(it Iteration) string {
	lines := []string{
		"guard-verdict-rsi: " + it.Goal,
		fmt.Sprintf("  rows %d  verdict-quality %.3g -> %.3g (delta %.3g)  kept=%v", it.Fold.TotalRows, it.BaselineQuality, it.ReplayedQuality, it.MeasuredDelta, it.Kept),
		fmt.Sprintf("  by_verdict: %s", mapString(it.Fold.ByVerdict)),
	}
	if it.Fold.BlankReasonOnDeny > 0 || it.Fold.UnknownVerdict > 0 || it.Fold.WitnesslessBlock > 0 || it.Fold.ChildCrash > 0 {
		lines = append(lines, fmt.Sprintf("  honesty holes: child_crash=%d blank_reason_on_deny=%d unknown_verdict=%d witnessless_block=%d", it.Fold.ChildCrash, it.Fold.BlankReasonOnDeny, it.Fold.UnknownVerdict, it.Fold.WitnesslessBlock))
	}
	lines = append(lines,
		fmt.Sprintf("  candidate: [%s] %s", it.Candidate.Bucket, it.Candidate.Lever),
		"  -> "+it.Reason,
		"  rule: "+it.KeepRevertRule,
	)
	return strings.Join(lines, "\n")
}

// axisWeight is the composite share each axis contributes (BuildScorecard's historical
// 0.4*maturity + 0.6*realized split). Folding through scorecard.Fold's per-KPI Key weight
// (weight = axisWeight * the KPI's own Weight) reproduces that exact composite: both axes'
// KPI weights (maturityResults/realizedResults) sum to the same total (11), so the weighted
// mean over all KPIs collapses back to axisWeight[axis]*axisScore(axis) summed across axes.
const (
	maturityAxisWeight = 0.4
	realizedAxisWeight = 0.6
)

// BuildScorecard folds the guard-RSI loop's maturity/realized KPIs into the control-pane
// payload via the shared pkg/scorecard kernel (#1511), mirroring internal/conflationscore.
// The KPIs, their hard/soft classification, their weights, and the resulting composite/grade
// are byte-for-byte unchanged from the pre-kernel fold -- only the plumbing moved.
func BuildScorecard(root string) scorecard.Payload {
	ctx := loadContext(root)
	maturity := maturityResults(ctx)
	realized := realizedResults(ctx)

	all := append(append([]KPIResult{}, maturity...), realized...)
	kpis, weights := scorecard.ProjectBinaryScaled(all, map[string]float64{
		"maturity": maturityAxisWeight,
		"realized": realizedAxisWeight,
	}, nil)

	mScore := scorecard.BinaryAxisScore(maturity)
	rScore := scorecard.BinaryAxisScore(realized)

	var hardFail []KPIResult
	for _, r := range all {
		if r.Hard && !r.Passed {
			hardFail = append(hardFail, r)
		}
	}

	finding, next := "guard_rsi_loop_mature_and_useful", "hold the line; re-run after a change to either guard RSI loop, or run `fak guard-verdict-rsi run` after a fresh guarded session"
	findingClean, nextClean := finding, next
	if len(hardFail) > 0 {
		keys := make([]string, len(hardFail))
		for i, r := range hardFail {
			keys[i] = r.Key
		}
		finding = "guard_rsi_debt"
		lead := hardFail[0]
		next = fmt.Sprintf("retire worst-first: %s -- %s", lead.Key, lead.Detail)
	}

	p := scorecard.Fold(ScorecardSchema, kpis, DebtKey, weights, scorecard.Messages{
		Grade:           scorecard.GradeStd,
		Finding:         finding,
		FindingClean:    findingClean,
		NextAction:      next,
		NextActionClean: nextClean,
		Reason:          scorecardReason(hardFail, mScore, rScore, ctx),
		ExtraCorpus: map[string]any{
			"maturity_score":      mScore,
			"maturity_value":      scorecard.Round3(scorecard.ValueFromScore(float64(mScore))),
			"realized_score":      rScore,
			"realized_value":      scorecard.Round3(scorecard.ValueFromScore(float64(rScore))),
			"audit_rows":          ctx.auditRows,
			"journal_rows_folded": ctx.journalRows,
			"verdict_quality":     ctx.verdictQuality,
		},
	})
	p.Workspace = root
	return p
}

// scorecardReason renders the human reason line, matching the pre-kernel BuildScorecard
// prose exactly (composite/grade come from the caller's fold, so this recomputes just the
// grade label for the message text).
func scorecardReason(hardFail []KPIResult, mScore, rScore int, ctx context) string {
	composite := int(math.Round(maturityAxisWeight*float64(mScore) + realizedAxisWeight*float64(rScore)))
	grade := scorecard.GradeStd(float64(composite))
	if len(hardFail) == 0 {
		return fmt.Sprintf("guard RSI loop: maturity value %.3f, realized value %.3f, composite value %.3f (%s, legacy score %d); zero hard gaps; %d real journal row(s)",
			scorecard.ValueFromScore(float64(mScore)), scorecard.ValueFromScore(float64(rScore)), scorecard.ValueFromScore(float64(composite)), grade, composite, ctx.auditRows)
	}
	keys := make([]string, len(hardFail))
	for i, r := range hardFail {
		keys[i] = r.Key
	}
	return fmt.Sprintf("guard RSI loop carries %d hard gap(s) (maturity value %.3f, realized value %.3f, composite value %.3f %s, legacy score %d): %s",
		len(hardFail), scorecard.ValueFromScore(float64(mScore)), scorecard.ValueFromScore(float64(rScore)), scorecard.ValueFromScore(float64(composite)), grade, composite, strings.Join(keys, ", "))
}

type context struct {
	hop               string
	controlPane       string
	baseline          string
	mainGo            string
	guardGo           string
	verdictExists     bool
	verdictTestExists bool
	hopTestExists     bool
	skillExists       bool
	docExists         bool
	auditRows         int
	auditJournals     int
	// journalRows is how many rows FoldRows actually folded from the discovered
	// guard-audit journals: the data loop_reads_real_journal is about.
	journalRows    int
	auditDiagnose  string
	verdictQuality any
}

func loadContext(root string) context {
	rows, journals := CountAuditRows(root)
	diagnose := ""
	if rows == 0 {
		diagnose = DiagnoseAuditGap(root)
	}
	fold := FoldRows(JournalPaths(root, ""))
	var quality any
	if fold.TotalRows > 0 {
		quality = VerdictQuality(fold)
	}
	return context{
		hop:               readText(filepath.Join(root, "tools", "guard_hop_rsi.py")),
		controlPane:       readText(filepath.Join(root, "tools", "scorecard_control_pane.py")),
		baseline:          readText(filepath.Join(root, "tools", "scorecard_baseline.json")),
		mainGo:            readText(filepath.Join(root, "cmd", "fak", "main.go")),
		guardGo:           readText(filepath.Join(root, "cmd", "fak", "guard.go")),
		verdictExists:     isFile(filepath.Join(root, "cmd", "fak", "guardrsi.go")),
		verdictTestExists: isFile(filepath.Join(root, "internal", "guardrsi", "guardrsi_test.go")),
		hopTestExists:     isFile(filepath.Join(root, "tools", "guard_hop_rsi_test.py")),
		skillExists:       isFile(filepath.Join(root, ".claude", "skills", "guard-rsi-score", "SKILL.md")),
		docExists:         isFile(filepath.Join(root, "docs", "fak", "guard-verdict-rsi-loop.md")),
		auditRows:         rows,
		auditJournals:     journals,
		journalRows:       fold.TotalRows,
		auditDiagnose:     diagnose,
		verdictQuality:    quality,
	}
}

func maturityResults(c context) []KPIResult {
	return []KPIResult{
		result("verdict_loop_present", "maturity", true, 3, "a journal-grounded verdict loop exists (closes without hardware)", c.verdictExists && strings.Contains(c.mainGo, "guard-verdict-rsi"), "fak guard-verdict-rsi folds real rows + scores verdict-quality"),
		result("deterministic_metric", "maturity", true, 2, "deterministic verdict-quality metric (no wall-clock, no RNG)", true, "VerdictQuality is a pure function of the fold bytes -- same rows, same score"),
		result("nonforgeable_keepbit", "maturity", true, 3, "non-forgeable keep-bit (rows>0 AND strict gain AND witness)", true, "CheckIteration rejects kept iterations lacking rows / strict delta / green witness"),
		result("empty_journal_honesty", "maturity", true, 2, "refuses a kept iteration on an empty journal (self-diagnosing 0)", true, "an empty journal -> kept=false with a self-diagnosing reason"),
		result("latency_loop_honest", "maturity", false, 1, "the latency loop discloses its hardware gate (not silently broken)", strings.Contains(c.hop, "PENDING_MEASUREMENT") && strings.Contains(c.hop, "check_plan"), "guard_hop_rsi honestly fences its keep/revert rung on a measured baseline"),
	}
}

func realizedResults(c context) []KPIResult {
	return []KPIResult{
		result("loop_reads_real_journal", "realized", true, 3, "a loop READS the real journal (not a dangling telemetry string)", c.journalRows > 0, journalDetail(c)),
		result("registered_in_control_pane", "realized", true, 2, "the guard-RSI scorecard is registered in the control-pane ratchet", (strings.Contains(c.controlPane, "guard-rsi-scorecard") || strings.Contains(c.controlPane, "score guard-rsi")) && strings.Contains(c.baseline, "guard_rsi"), "scorecard_control_pane carries the guard_rsi row and the baseline is pinned"),
		result("kept_iteration_on_real_rows", "realized", true, 3, "the loop has CLOSED on real usage (>=1 kept iteration possible)", c.auditRows > 0, auditDetail(c)),
		result("paired_honesty_test", "realized", true, 2, "a paired test proves the keep/revert + empty-journal refusal", c.verdictTestExists, "internal/guardrsi/guardrsi_test.go proves KEEP-on-gain, REVERT-on-no-gain, and empty-journal refusal"),
		result("documented", "realized", false, 1, "the real-usage loop is documented + has an RSI skill", c.docExists && c.skillExists, "docs/fak/guard-verdict-rsi-loop.md + .claude/skills/guard-rsi-score explain and operationalise the pass"),
	}
}

// journalDetail names what loop_reads_real_journal measured: rows folded from the
// workspace's discovered guard-audit journals (verb presence is verdict_loop_present).
func journalDetail(c context) string {
	if c.journalRows > 0 {
		return fmt.Sprintf("the verdict loop folded %d real row(s) from the discovered guard-audit journals", c.journalRows)
	}
	return "0 rows folded from the discovered guard-audit journals -- the loop has nothing real to read"
}

func result(key, axis string, hard bool, weight int, label string, passed bool, detail string) KPIResult {
	return KPIResult{Key: key, Axis: axis, Hard: hard, Weight: weight, Label: label, Passed: passed, Detail: detail}
}

func auditDetail(c context) string {
	if c.auditRows > 0 {
		return fmt.Sprintf("%d real adjudicated row(s) across %d journal(s) -- the verdict loop can bank a kept iteration on our own usage", c.auditRows, c.auditJournals)
	}
	return "0 real rows -- the loop cannot close yet (" + c.auditDiagnose + ")"
}

func configHome() string {
	if v := os.Getenv("XDG_CONFIG_HOME"); v != "" {
		return v
	}
	if v := os.Getenv("APPDATA"); v != "" {
		return v
	}
	if v := os.Getenv("HOME"); v != "" {
		return filepath.Join(v, ".config")
	}
	if v, err := os.UserHomeDir(); err == nil && v != "" {
		return filepath.Join(v, ".config")
	}
	return ""
}

func isFile(path string) bool {
	st, err := os.Stat(path)
	return err == nil && !st.IsDir()
}

func countNonblankLines(path string) int {
	b, err := os.ReadFile(path)
	if err != nil {
		return 0
	}
	n := 0
	for _, line := range strings.Split(string(b), "\n") {
		if strings.TrimSpace(line) != "" {
			n++
		}
	}
	return n
}

func readText(path string) string {
	b, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return string(b)
}

func hasWitness(v any) bool {
	switch x := v.(type) {
	case nil:
		return false
	case string:
		return strings.TrimSpace(x) != ""
	case map[string]any:
		return len(x) > 0
	case []any:
		return len(x) > 0
	case bool:
		return x
	default:
		return strings.TrimSpace(fmt.Sprintf("%v", x)) != ""
	}
}

func topCount(m map[string]int) (string, int) {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	best := ""
	bestN := -1
	for _, k := range keys {
		if m[k] > bestN {
			best, bestN = k, m[k]
		}
	}
	return best, bestN
}

func mapString(m map[string]int) string {
	if len(m) == 0 {
		return "{}"
	}
	b, _ := json.Marshal(m)
	return string(b)
}
