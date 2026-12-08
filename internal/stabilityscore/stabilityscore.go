// Package stabilityscore is the dependency-free native Go implementation of
// tools/stability_scorecard.py, grading SENTINEL, INVARIANT, REVERT, and DRIFT
// checks into stability_debt and a 0-100 score.
package stabilityscore

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/pkg/sysproc"
)

const (
	Schema                  = "fak-stability-scorecard/1"
	ClaimsFile              = "CLAIMS.md"
	DeterminismWitnessGlob  = "proofs_witness_test.go"
	DeterminismWitnessFloor = 5
	KeepRevertLadderFile    = "internal/shipgate/shipgate.go"
	VersionFile             = "VERSION"
	AppVersionPkg           = "internal/appversion/appversion.go"
	ReleaseCadenceWF        = ".github/workflows/release-cadence.yml"
	MinRunbookFences        = 2
	EarlyWarningTool        = "tools/scorecard_control_pane.py"
	EarlyWarningMarker      = "early_warning"
	VerificationLadderDoc   = "docs/notes/verification-ladder-doctrine.md"
)

type labeledTokens struct {
	Label  string
	Tokens []string
}

type labeledPath struct {
	Label string
	Path  string
}

var (
	requiredRegressionGates = []labeledTokens{
		{"build + vet + test", []string{"go test ./...", "go build ./..."}},
		{"gofmt format ratchet", []string{"gofmt -l"}},
		{"race detector", []string{"go test -race", "-race -count"}},
		{"claims honesty ratchet", []string{"claims-lint", "claims_salience_register"}},
		{"portfolio debt ratchet", []string{"scorecard_control_pane.py --check", "scorecard_control_pane"}},
		{"main-KPI regression gate", []string{"-mode track", "rsiloop -mode"}},
		{"commit-witness (dos-review)", []string{"dos review", "dos-review"}},
		{"no-blackhole tool tests", []string{"gated_tool_tests"}},
		{"index/llms drift", []string{"check_index_sync", "index-sync"}},
		{"public-leak scan", []string{"scrub_public_copy", "leak-scan"}},
	}

	ratchetBaselines = []labeledPath{
		{"portfolio scorecard-debt baseline", "tools/scorecard_baseline.json"},
		{"RSI main-KPI regression floor", "internal/rsiloop/testdata/main-kpi-baseline.jsonl"},
		{"frozen ABI wire-contract golden", "internal/abi/testdata/abi_v0.1.golden"},
	}

	requiredInvariantTests = []labeledPath{
		{"ABI wire-contract freeze", "TestABIGoldenFreeze"},
		{"closed refusal vocabulary", "TestClosedReasonVocabulary"},
		{"verdict restrictiveness lattice", "TestFoldRankOrdering"},
		{"every package declares a tier", "TestEveryPackageDeclaresTier"},
		{"no upward (layer-violating) imports", "TestNoUpwardImports"},
		{"request path is interpreter-free", "TestRequestPathInterpreterFree"},
		{"hot path has no os/exec", "TestHotPathHasNoExec"},
	}

	requiredFailClosed = []labeledPath{
		{"malformed input denied (preflight rung 0)", "TestRung0MalformedJSONDenied"},
		{"missing required field denied (preflight rung 1)", "TestRung1MissingRequiredFieldDenied"},
		{"default policy denies danger (guard)", "TestGuardDefaultPolicyDeniesDangerAllowsBenign"},
	}

	keepRevertLadderTokens = []string{"func Evaluate", "REVERT"}
	stateSeamDirs          = []string{"internal/snapshot/", "internal/sessionimage/"}

	rollbackRunbookCandidates = []string{
		"docs/ROLLBACK.md", "docs/rollback.md", "docs/stability-rollback.md",
		"docs/runbooks/rollback.md", "ROLLBACK.md",
	}
	rollbackRunbookSections = []labeledTokens{
		{"version downgrade path", []string{"git checkout v", "git revert", "checkout the tag"}},
		{"state / snapshot restore", []string{"fak snapshot", "restore-fleet", "internal/snapshot", "sessionimage", "restorefleet"}},
		{"baseline re-pin / ratchet revert", []string{"scorecard_control_pane", "scorecard_baseline", "main-kpi-baseline"}},
		{"stable-version pin (no auto-upgrade)", []string{"fak_app_version"}},
	}
	rollbackRunbookLinkers = []string{"AGENTS.md", "CONTRIBUTING.md", "README.md"}

	requiredDriftDetectors = []labeledPath{
		{"readme freshness", "tools/readme_freshness_audit.py"},
		{"index / llms sync", "internal/hooks/gate_indexsync.go"},
		{"commit-stamp coverage", "tools/commit_stamp_doctor.py"},
		{"claims salience (no-loss)", "tools/claims_salience_register.py"},
		{"portfolio debt trend", "tools/scorecard_control_pane.py"},
	}

	confusionSignalFiles  = []string{"internal/abi", "internal/adjudicator"}
	confusionSignalTokens = []string{"indeterminate", "verdictindeterminate"}

	kpiWeights = map[string]float64{
		"regression_gates_wired":      0.14,
		"ratchet_baselines_committed": 0.08,
		"honesty_ledger_clean":        0.08,
		"invariant_tests_present":     0.12,
		"frozen_pins_present":         0.06,
		"fail_closed_witnessed":       0.06,
		"determinism_witness":         0.06,
		"keep_revert_ladder":          0.10,
		"version_pin":                 0.06,
		"release_tagging_gated":       0.06,
		"rollback_runbook":            0.06,
		"drift_detectors_wired":       0.08,
		"confusion_escalation_signal": 0.04,
	}

	claimRowTagRe = regexp.MustCompile(`\[(SHIPPED|EXPERIMENTAL|BENCHMARKED|VERIFIED|TARGET|ASPIRATIONAL|CONCEPT|SPECULATIVE|RETIRED|WIP|PARTIAL)\]`)
)

// KPIResult holds one scored stability KPI.
type KPIResult struct {
	KPI     string   `json:"kpi"`
	Group   string   `json:"group"`
	Score   int      `json:"score"`
	Detail  string   `json:"detail"`
	Defects []string `json:"defects"`
	Soft    []string `json:"soft"`
}

// BreakdownRow summarizes one KPI for worst-first sorting.
type BreakdownRow struct {
	KPI    string `json:"kpi"`
	Group  string `json:"group"`
	Score  int    `json:"score"`
	Debt   int    `json:"debt"`
	Detail string `json:"detail"`
}

// Corpus summarizes aggregate stability score and debt.
type Corpus struct {
	Score         float64            `json:"score"`
	Grade         string             `json:"grade"`
	StabilityDebt int                `json:"stability_debt"`
	SoftSignals   int                `json:"soft_signals"`
	GroupScores   map[string]float64 `json:"group_scores"`
	DebtByGroup   map[string]int     `json:"debt_by_group"`
	KPIScores     map[string]int     `json:"kpi_scores"`
	DebtByKPI     map[string]int     `json:"debt_by_kpi"`
	Breakdown     []BreakdownRow     `json:"breakdown"`
}

// Report is the machine-readable payload matching tools/stability_scorecard.py --json.
type Report struct {
	Schema     string      `json:"schema"`
	OK         bool        `json:"ok"`
	Verdict    string      `json:"verdict"`
	Finding    string      `json:"finding"`
	Reason     string      `json:"reason"`
	NextAction string      `json:"next_action"`
	Workspace  string      `json:"workspace"`
	Corpus     Corpus      `json:"corpus"`
	KPIs       []KPIResult `json:"kpis"`
}

// Score evaluates stability across the git-tracked tree at root.
func Score(ctx context.Context, root string) (Report, error) {
	absRoot, err := filepath.Abs(root)
	if err != nil {
		return Report{}, err
	}
	tracked, err := gitTrackedFiles(ctx, absRoot)
	if err != nil {
		return Report{}, err
	}
	trackedSet := make(map[string]bool, len(tracked))
	for _, p := range tracked {
		trackedSet[p] = true
	}
	present := func(rel string) bool {
		if trackedSet[rel] {
			return true
		}
		_, stErr := os.Stat(filepath.Join(absRoot, filepath.FromSlash(rel)))
		return stErr == nil
	}

	ciText := readCIText(absRoot)
	testsText := readTestsText(absRoot, tracked)

	// SENTINEL
	var gatesMissing []string
	for _, g := range requiredRegressionGates {
		if !hasAny(ciText, g.Tokens...) {
			gatesMissing = append(gatesMissing, g.Label)
		}
	}
	var baselinesMissing []string
	for _, b := range ratchetBaselines {
		if !present(b.Path) {
			baselinesMissing = append(baselinesMissing, b.Path)
		}
	}
	claimsPresent := present(ClaimsFile)
	var untagged []string
	if claimsPresent {
		untagged = untaggedClaims(safeRead(filepath.Join(absRoot, ClaimsFile)))
	}

	// INVARIANT
	var invariantsMissing []string
	for _, inv := range requiredInvariantTests {
		if !strings.Contains(testsText, inv.Path) {
			invariantsMissing = append(invariantsMissing, inv.Path)
		}
	}
	var failClosedMissing []string
	for _, fc := range requiredFailClosed {
		if !strings.Contains(testsText, fc.Path) {
			failClosedMissing = append(failClosedMissing, fc.Path)
		}
	}
	determinismCount := 0
	for _, rel := range tracked {
		if strings.HasSuffix(rel, DeterminismWitnessGlob) {
			determinismCount++
		}
	}

	// REVERT
	ladderText := ""
	if trackedSet[KeepRevertLadderFile] {
		ladderText = safeRead(filepath.Join(absRoot, filepath.FromSlash(KeepRevertLadderFile)))
	}
	ladderOK := true
	for _, tok := range keepRevertLadderTokens {
		if !strings.Contains(ladderText, tok) {
			ladderOK = false
			break
		}
	}
	ladderTested := false
	stateSeamPresent := false
	for _, rel := range tracked {
		if strings.HasPrefix(rel, "internal/shipgate/") && strings.HasSuffix(rel, "_test.go") {
			ladderTested = true
		}
		for _, dir := range stateSeamDirs {
			if strings.HasPrefix(rel, dir) {
				stateSeamPresent = true
			}
		}
	}
	versionOK := present(VersionFile)
	resolverOK := present(AppVersionPkg)
	releaseGated := present(ReleaseCadenceWF)

	runbookWhere := ""
	for _, c := range rollbackRunbookCandidates {
		if present(c) {
			runbookWhere = c
			break
		}
	}
	runbookText := ""
	if runbookWhere != "" {
		runbookText = safeRead(filepath.Join(absRoot, filepath.FromSlash(runbookWhere)))
	}
	var missingSections []string
	for _, sec := range rollbackRunbookSections {
		if !hasAny(runbookText, sec.Tokens...) {
			missingSections = append(missingSections, sec.Label)
		}
	}
	runbookLinked := false
	if runbookWhere != "" {
		base := filepath.Base(runbookWhere)
		for _, linker := range rollbackRunbookLinkers {
			if hasAny(safeRead(filepath.Join(absRoot, linker)), base) {
				runbookLinked = true
				break
			}
		}
	}
	runbookHasCommands := countFences(runbookText) >= MinRunbookFences

	// DRIFT
	var detectorsMissing []string
	for _, d := range requiredDriftDetectors {
		if !present(d.Path) {
			detectorsMissing = append(detectorsMissing, d.Path)
		}
	}
	hasTailWag := false
	for _, rel := range tracked {
		if strings.HasPrefix(rel, "tools/") && strings.HasSuffix(rel, ".py") && strings.Contains(rel, "tail_wag") {
			hasTailWag = true
			break
		}
	}
	noEarlyWarning := true
	if present(EarlyWarningTool) {
		noEarlyWarning = !strings.Contains(safeRead(filepath.Join(absRoot, filepath.FromSlash(EarlyWarningTool))), EarlyWarningMarker)
	}
	var confBuf strings.Builder
	for _, rel := range tracked {
		if strings.HasSuffix(rel, ".go") {
			for _, prefix := range confusionSignalFiles {
				if strings.HasPrefix(rel, prefix) {
					confBuf.WriteString(safeRead(filepath.Join(absRoot, filepath.FromSlash(rel))))
					confBuf.WriteByte('\n')
					break
				}
			}
		}
	}
	hasConfusion := hasAny(confBuf.String(), confusionSignalTokens...)
	doctrinePresent := present(VerificationLadderDoc)

	kpis := []KPIResult{
		kpiRegressionGatesWired(gatesMissing),
		kpiRatchetBaselinesCommitted(baselinesMissing),
		kpiHonestyLedgerClean(claimsPresent, untagged),
		kpiInvariantTestsPresent(invariantsMissing),
		kpiFrozenPinsPresent(baselinesMissing),
		kpiFailClosedWitnessed(failClosedMissing),
		kpiDeterminismWitness(determinismCount),
		kpiKeepRevertLadder(ladderOK, ladderTested, stateSeamPresent),
		kpiVersionPin(versionOK, resolverOK),
		kpiReleaseTaggingGated(releaseGated),
		kpiRollbackRunbook(runbookWhere, missingSections, runbookLinked, runbookHasCommands),
		kpiDriftDetectorsWired(detectorsMissing, !hasTailWag, noEarlyWarning),
		kpiConfusionEscalationSignal(hasConfusion, doctrinePresent),
	}

	return buildReport(absRoot, kpis), nil
}

func buildReport(workspace string, kpis []KPIResult) Report {
	byName := make(map[string]KPIResult, len(kpis))
	for _, k := range kpis {
		byName[k.KPI] = k
	}
	weightedSum := 0.0
	for name, w := range kpiWeights {
		if k, ok := byName[name]; ok {
			weightedSum += w * float64(k.Score)
		}
	}
	score := math.Round(weightedSum*10) / 10
	grade := gradeLetter(score)

	groups := []string{"sentinel", "invariant", "revert", "drift"}
	debtByGroup := map[string]int{"sentinel": 0, "invariant": 0, "revert": 0, "drift": 0}
	scoreByGroup := map[string]float64{}
	wsumByGroup := map[string]float64{}
	kpiScores := make(map[string]int, len(kpis))
	debtByKPI := make(map[string]int, len(kpis))
	breakdown := make([]BreakdownRow, 0, len(kpis))

	stabilityDebt := 0
	nSoft := 0
	for _, k := range kpis {
		d := len(k.Defects)
		stabilityDebt += d
		nSoft += len(k.Soft)
		debtByGroup[k.Group] += d
		w := kpiWeights[k.KPI]
		scoreByGroup[k.Group] += w * float64(k.Score)
		wsumByGroup[k.Group] += w
		kpiScores[k.KPI] = k.Score
		debtByKPI[k.KPI] = d
		breakdown = append(breakdown, BreakdownRow{
			KPI: k.KPI, Group: k.Group, Score: k.Score, Debt: d, Detail: k.Detail,
		})
	}
	groupScores := make(map[string]float64, len(groups))
	for _, g := range groups {
		if wsumByGroup[g] > 0 {
			groupScores[g] = math.Round((scoreByGroup[g]/wsumByGroup[g])*10) / 10
		}
	}
	sort.SliceStable(breakdown, func(i, j int) bool {
		if breakdown[i].Debt != breakdown[j].Debt {
			return breakdown[i].Debt > breakdown[j].Debt
		}
		return breakdown[i].Score < breakdown[j].Score
	})

	standing := fmt.Sprintf("sentinel %.0f · invariant %.0f · revert %.0f · drift %.0f",
		groupScores["sentinel"], groupScores["invariant"], groupScores["revert"], groupScores["drift"])
	ok := stabilityDebt == 0
	verdict, finding := "OK", "stable"
	reason := fmt.Sprintf("stable: score %.1f/100 (grade %s), zero stability-debt across %d KPIs (%s; %d advisory)",
		score, grade, len(kpis), standing, nSoft)
	nextAction := "hold the line; re-run after a change to a gate, an invariant test, a baseline, or the rollback runbook"
	if !ok {
		verdict, finding = "ACTION", "stability_debt"
		worst := breakdown[0]
		reason = fmt.Sprintf("%d unit(s) of stability-debt; score %.1f/100 (grade %s); heaviest: %s (%d defect(s)); standing %s",
			stabilityDebt, score, grade, worst.KPI, worst.Debt, standing)
		nextAction = "retire stability-debt worst-first: wire the missing regression gate, encode the missing invariant, commit the missing baseline, or write/link the rollback runbook"
	}

	return Report{
		Schema:     Schema,
		OK:         ok,
		Verdict:    verdict,
		Finding:    finding,
		Reason:     reason,
		NextAction: nextAction,
		Workspace:  workspace,
		Corpus: Corpus{
			Score:         score,
			Grade:         grade,
			StabilityDebt: stabilityDebt,
			SoftSignals:   nSoft,
			GroupScores:   groupScores,
			DebtByGroup:   debtByGroup,
			KPIScores:     kpiScores,
			DebtByKPI:     debtByKPI,
			Breakdown:     breakdown,
		},
		KPIs: kpis,
	}
}

func kpiRegressionGatesWired(missing []string) KPIResult {
	defects := make([]string, 0, len(missing))
	for _, label := range missing {
		defects = append(defects, fmt.Sprintf("no CI regression gate found for: %s", label))
	}
	covered := len(requiredRegressionGates) - len(missing)
	return KPIResult{
		KPI:     "regression_gates_wired",
		Group:   "sentinel",
		Score:   clamp100(100.0 * float64(covered) / float64(len(requiredRegressionGates))),
		Detail:  fmt.Sprintf("%d/%d HARD regression gates wired in CI", covered, len(requiredRegressionGates)),
		Defects: defects,
		Soft:    []string{},
	}
}

func kpiRatchetBaselinesCommitted(missing []string) KPIResult {
	defects := make([]string, 0, len(missing))
	for _, p := range missing {
		defects = append(defects, fmt.Sprintf("missing committed baseline %s — the ratchet has no floor to detect a regression against", p))
	}
	covered := len(ratchetBaselines) - len(missing)
	return KPIResult{
		KPI:     "ratchet_baselines_committed",
		Group:   "sentinel",
		Score:   clamp100(100.0 * float64(covered) / float64(len(ratchetBaselines))),
		Detail:  fmt.Sprintf("%d/%d ratchet baselines committed", covered, len(ratchetBaselines)),
		Defects: defects,
		Soft:    []string{},
	}
}

func kpiHonestyLedgerClean(present bool, untagged []string) KPIResult {
	defects := []string{}
	soft := []string{}
	if !present {
		defects = append(defects, fmt.Sprintf("missing %s — the honesty ledger that catches a silent over-claim", ClaimsFile))
		return KPIResult{KPI: "honesty_ledger_clean", Group: "sentinel", Score: 0, Detail: "no " + ClaimsFile, Defects: defects, Soft: soft}
	}
	limit := len(untagged)
	if limit > 8 {
		limit = 8
		soft = append(soft, fmt.Sprintf("... and %d more untagged claim line(s)", len(untagged)-8))
	}
	defects = append(defects, untagged[:limit]...)
	return KPIResult{
		KPI:     "honesty_ledger_clean",
		Group:   "sentinel",
		Score:   clamp100(float64(100 - 12*len(defects))),
		Detail:  fmt.Sprintf("%s present, %d untagged claim(s)", ClaimsFile, len(untagged)),
		Defects: defects,
		Soft:    soft,
	}
}

func kpiInvariantTestsPresent(missing []string) KPIResult {
	missingSet := toSet(missing)
	defects := []string{}
	for _, inv := range requiredInvariantTests {
		if missingSet[inv.Path] {
			defects = append(defects, fmt.Sprintf("no executable test for the invariant: %s (%s)", inv.Label, inv.Path))
		}
	}
	covered := len(requiredInvariantTests) - len(missing)
	return KPIResult{
		KPI:     "invariant_tests_present",
		Group:   "invariant",
		Score:   clamp100(100.0 * float64(covered) / float64(len(requiredInvariantTests))),
		Detail:  fmt.Sprintf("%d/%d core invariants have a named test", covered, len(requiredInvariantTests)),
		Defects: defects,
		Soft:    []string{},
	}
}

func kpiFrozenPinsPresent(missing []string) KPIResult {
	missingSet := toSet(missing)
	defects := []string{}
	for _, b := range ratchetBaselines {
		if missingSet[b.Path] {
			defects = append(defects, fmt.Sprintf("missing frozen pin %s (%s)", b.Path, b.Label))
		}
	}
	covered := len(ratchetBaselines) - len(missing)
	return KPIResult{
		KPI:     "frozen_pins_present",
		Group:   "invariant",
		Score:   clamp100(100.0 * float64(covered) / float64(len(ratchetBaselines))),
		Detail:  fmt.Sprintf("%d/%d frozen pins on disk", covered, len(ratchetBaselines)),
		Defects: defects,
		Soft:    []string{},
	}
}

func kpiFailClosedWitnessed(missing []string) KPIResult {
	missingSet := toSet(missing)
	defects := []string{}
	for _, fc := range requiredFailClosed {
		if missingSet[fc.Path] {
			defects = append(defects, fmt.Sprintf("no fail-closed test for: %s (%s)", fc.Label, fc.Path))
		}
	}
	covered := len(requiredFailClosed) - len(missing)
	return KPIResult{
		KPI:     "fail_closed_witnessed",
		Group:   "invariant",
		Score:   clamp100(100.0 * float64(covered) / float64(len(requiredFailClosed))),
		Detail:  fmt.Sprintf("%d/%d fail-closed behaviours witnessed", covered, len(requiredFailClosed)),
		Defects: defects,
		Soft:    []string{},
	}
}

func kpiDeterminismWitness(count int) KPIResult {
	defects, soft := []string{}, []string{}
	score := 100
	if count == 0 {
		defects = append(defects, fmt.Sprintf("no determinism / metamorphic witness anywhere (no %s)", DeterminismWitnessGlob))
		score = 0
	} else if count < DeterminismWitnessFloor {
		soft = append(soft, fmt.Sprintf("only %d determinism witness file(s) (<%d)", count, DeterminismWitnessFloor))
		score = clamp100(float64(60 + 8*count))
	}
	return KPIResult{
		KPI:     "determinism_witness",
		Group:   "invariant",
		Score:   score,
		Detail:  fmt.Sprintf("%d proofs_witness determinism witness file(s)", count),
		Defects: defects,
		Soft:    soft,
	}
}

func kpiKeepRevertLadder(ladderOK, ladderTested, stateSeamPresent bool) KPIResult {
	defects, soft := []string{}, []string{}
	if !ladderOK {
		defects = append(defects, fmt.Sprintf("no committed keep/revert ladder (%s: Evaluate + REVERT)", KeepRevertLadderFile))
	}
	if !ladderTested {
		defects = append(defects, "the keep/revert ladder has no committed witness test (internal/shipgate/*_test.go)")
	}
	if len(defects) == 0 && !stateSeamPresent {
		soft = append(soft, "no portable state/session capture+restore seam on this tree")
	}
	n := len(defects)
	detail := "committed keep/revert ladder exists + tested"
	if n > 0 {
		detail = fmt.Sprintf("%d gap(s) in the committed revert path", n)
	}
	return KPIResult{KPI: "keep_revert_ladder", Group: "revert", Score: clamp100(float64(100 - 50*n)), Detail: detail, Defects: defects, Soft: soft}
}

func kpiVersionPin(versionOK, resolverOK bool) KPIResult {
	defects := []string{}
	if !versionOK {
		defects = append(defects, fmt.Sprintf("missing %s", VersionFile))
	}
	if !resolverOK {
		defects = append(defects, fmt.Sprintf("missing %s", AppVersionPkg))
	}
	return KPIResult{
		KPI: "version_pin", Group: "revert",
		Score:   clamp100(float64(100 - 50*len(defects))),
		Detail:  fmt.Sprintf("%s=%v, resolver=%v", VersionFile, versionOK, resolverOK),
		Defects: defects, Soft: []string{},
	}
}

func kpiReleaseTaggingGated(releaseGated bool) KPIResult {
	defects := []string{}
	score := 100
	detail := fmt.Sprintf("%s present", ReleaseCadenceWF)
	if !releaseGated {
		defects = append(defects, fmt.Sprintf("missing %s", ReleaseCadenceWF))
		score = 0
		detail = fmt.Sprintf("no %s", ReleaseCadenceWF)
	}
	return KPIResult{KPI: "release_tagging_gated", Group: "revert", Score: score, Detail: detail, Defects: defects, Soft: []string{}}
}

func kpiRollbackRunbook(where string, missingSections []string, linked, hasCommands bool) KPIResult {
	defects := []string{}
	if where == "" {
		defects = append(defects, "no rollback runbook found")
		return KPIResult{KPI: "rollback_runbook", Group: "revert", Score: 0, Detail: "no rollback runbook", Defects: defects, Soft: []string{}}
	}
	for _, sec := range missingSections {
		defects = append(defects, fmt.Sprintf("rollback runbook %s missing section: %s", where, sec))
	}
	if !linked {
		defects = append(defects, fmt.Sprintf("rollback runbook %s is not linked from AGENTS.md/CONTRIBUTING.md/README.md", where))
	}
	if !hasCommands {
		defects = append(defects, fmt.Sprintf("rollback runbook %s has fewer than %d fenced command blocks", where, MinRunbookFences))
	}
	return KPIResult{
		KPI: "rollback_runbook", Group: "revert",
		Score:   clamp100(float64(100 - 20*len(defects))),
		Detail:  fmt.Sprintf("%s (%d gap(s))", where, len(defects)),
		Defects: defects, Soft: []string{},
	}
}

func kpiDriftDetectorsWired(missing []string, noTailWag, noEarlyWarning bool) KPIResult {
	defects, soft := []string{}, []string{}
	for _, p := range missing {
		defects = append(defects, fmt.Sprintf("missing drift detector: %s", p))
	}
	if noTailWag {
		soft = append(soft, "no deterministic tail_wag finder tool")
	}
	if noEarlyWarning {
		soft = append(soft, "portfolio control pane missing early_warning lens")
	}
	covered := len(requiredDriftDetectors) - len(missing)
	return KPIResult{
		KPI: "drift_detectors_wired", Group: "drift",
		Score:   clamp100(100.0 * float64(covered) / float64(len(requiredDriftDetectors))),
		Detail:  fmt.Sprintf("%d/%d drift detectors present", covered, len(requiredDriftDetectors)),
		Defects: defects, Soft: soft,
	}
}

func kpiConfusionEscalationSignal(hasSignal, doctrinePresent bool) KPIResult {
	soft := []string{}
	score := 50
	detail := "no explicit INDETERMINATE / escalate disposition"
	if hasSignal {
		score = 100
		detail = "an INDETERMINATE / escalate disposition exists in the adjudication core"
	} else {
		note := "no INDETERMINATE verdict in adjudication core"
		if doctrinePresent {
			note += " -- tracked in " + VerificationLadderDoc
		}
		soft = append(soft, note)
	}
	return KPIResult{KPI: "confusion_escalation_signal", Group: "drift", Score: score, Detail: detail, Defects: []string{}, Soft: soft}
}

func untaggedClaims(claimsText string) []string {
	var out []string
	for idx, line := range strings.Split(claimsText, "\n") {
		trim := strings.TrimSpace(line)
		if !strings.HasPrefix(trim, "|") || strings.HasPrefix(trim, "|---") || strings.HasPrefix(trim, "| ---") {
			continue
		}
		lower := strings.ToLower(trim)
		if strings.Contains(lower, "| claim") || strings.Contains(lower, "| status") {
			continue
		}
		if !claimRowTagRe.MatchString(trim) {
			out = append(out, fmt.Sprintf("%s:%d untagged claim row", ClaimsFile, idx+1))
		}
	}
	return out
}

func gitTrackedFiles(ctx context.Context, root string) ([]string, error) {
	cmd := exec.CommandContext(ctx, "git", "ls-files", "-z")
	sysproc.ConfigureBackground(cmd)
	cmd.Dir = root
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("stabilityscore: git ls-files: %w", err)
	}
	var files []string
	for _, b := range bytes.Split(out, []byte{0}) {
		if len(b) > 0 {
			files = append(files, string(b))
		}
	}
	sort.Strings(files)
	return files, nil
}

func readCIText(root string) string {
	var buf strings.Builder
	wfDir := filepath.Join(root, ".github", "workflows")
	if entries, err := os.ReadDir(wfDir); err == nil {
		for _, e := range entries {
			if !e.IsDir() && (strings.HasSuffix(e.Name(), ".yml") || strings.HasSuffix(e.Name(), ".yaml")) {
				buf.WriteString(safeRead(filepath.Join(wfDir, e.Name())))
				buf.WriteByte('\n')
			}
		}
	}
	buf.WriteString(safeRead(filepath.Join(root, "Makefile")))
	buf.WriteByte('\n')
	buf.WriteString(safeRead(filepath.Join(root, "scripts", "ci.ps1")))
	return buf.String()
}

func readTestsText(root string, tracked []string) string {
	var buf strings.Builder
	for _, rel := range tracked {
		if strings.HasSuffix(rel, "_test.go") {
			buf.WriteString(safeRead(filepath.Join(root, filepath.FromSlash(rel))))
			buf.WriteByte('\n')
		}
	}
	return buf.String()
}

func safeRead(path string) string {
	b, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return string(b)
}

func hasAny(haystack string, needles ...string) bool {
	lower := strings.ToLower(haystack)
	for _, n := range needles {
		if strings.Contains(lower, strings.ToLower(n)) {
			return true
		}
	}
	return false
}

func countFences(s string) int {
	n := 0
	for _, line := range strings.Split(s, "\n") {
		if strings.HasPrefix(strings.TrimSpace(line), "```") {
			n++
		}
	}
	return n / 2
}

func clamp100(v float64) int {
	if v < 0 {
		return 0
	}
	if v > 100 {
		return 100
	}
	return int(math.Round(v))
}

func gradeLetter(score float64) string {
	switch {
	case score >= 90:
		return "A"
	case score >= 80:
		return "B"
	case score >= 70:
		return "C"
	case score >= 60:
		return "D"
	default:
		return "F"
	}
}

func toSet(items []string) map[string]bool {
	m := make(map[string]bool, len(items))
	for _, s := range items {
		m[s] = true
	}
	return m
}
